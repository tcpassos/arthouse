"""The people of a picture as points in space, for the mannequin of `edit_pose`.

ComfyUI's own nodes do the reading: SAM 3.1 tells the people apart, SAM 3D Body (Meta)
works out the body of each, fingers included, and `BuildPoseFile` writes the bodies as 3D
files. Each joint is a named node of those files, so only their JSON head is read, never
the geometry (7 and 17 MB of it): no 3D library is needed.

Measured on an RTX 3070 (24 December 2026): 2.7 s a picture once loaded, up to 7.5 GB of
VRAM. Of 13 pictures (8 drawings, 5 photo-like) every pose came right or nearly; against
six known poses the limbs were off by 7 degrees (median), 17 at the 90th percentile. A
box around each person instead of SAM 3's tracking gave the same body twice in a hug.
What the picture does not show (legs below the frame) is made up.
"""
from __future__ import annotations

import io
import json
import math
import struct
from typing import Any

from PIL import Image

from arthouse.render import areas

Point = list[float]
Person = dict[str, Any]

BODY_FOLDER = "detection"
BODY_FILE = "sam_3d_body_dinov3_int8_convrot.safetensors"
NODES = ("LoadImage", "CheckpointLoaderSimple", "CLIPTextEncode", "SAM3_VideoTrack",
         "SAM3DBody_Loader", "SAM3DBody_Predict", "BuildPoseFile", "SaveGLB",
         "SAM3_TrackToMask", "MaskToImage", "PreviewImage")
#: How many people are looked for, and how many are kept (the page poses up to two).
PEOPLE_FOUND, PEOPLE_KEPT = 4, 2
#: A second person smaller than this share of the first is in the background.
BACKGROUND = 0.6
#: As much of a file as its JSON head may take: 40 kB a person in one, 50 in the other.
HEAD_BYTES = 1024 * 1024
#: Where the graph saves its files, in ComfyUI's output folder.
SAVED_AS = "arthouse/pose"

_FINGERS = [f"{finger}{joint}" for finger in ("thumb", "index", "middle", "ring", "pinky")
            for joint in range(1, 5)]
_PARTS = ("Ear", "Shoulder", "Elbow", "Wrist", "Hip", "Knee", "Ankle")
_NEEDED = ("shoulder_l", "shoulder_r", "hip_l", "hip_r")
#: The bone of the body model at the ball of each foot, which the named joints lack, and
#: the farthest from the ankle one can be, in metres.
_TOES = {"l": "bone_008", "r": "bone_024"}
_FOOT = 0.3
#: A point nearer the camera than this (z, in metres) is beside or behind it.
_NEAREST = -0.01


class PoseReadError(ValueError):
    """The pose of a picture cannot be read. The message says what to do."""


def readiness(info: dict[str, Any]) -> tuple[dict[str, str], list[str]]:
    """From ComfyUI's /object_info: the file names to send, and what it lacks. It can
    read a pose when nothing is lacking."""
    lacking = [f"node {name}" for name in NODES if name not in info]
    files = {}
    for key, node, field, file in (
            ("people", "CheckpointLoaderSimple", "ckpt_name", areas.SAM3_FILE),
            ("body", "SAM3DBody_Loader", "model_file", BODY_FILE)):
        chosen = areas.pick(areas.options(info, node, field), file)
        if chosen is not None:
            files[key] = chosen
        elif node in info:
            lacking.append(f"file {file}")
    return files, lacking


def graph(image_name: str, files: dict[str, str]) -> dict:
    """The ComfyUI graph that reads the people of the uploaded image into two 3D files:
    their named joints (`joints`) and the bones of the body model (`bones`). `seen` is
    where SAM 3 found people, white on black: with nobody there, SAM 3D Body takes the
    whole picture for a person and makes one up."""
    def node(kind: str, **inputs: Any) -> dict[str, Any]:
        return {"class_type": kind, "inputs": inputs}

    def built(style: str, **more: Any) -> dict[str, Any]:
        return node("BuildPoseFile", pose_data=["6", 0], sam3d_body_model=["5", 0], fps=24.0,
                    camera_translation="absolute", track_index=-1, format="glb",
                    **{"format.mesh_style": style, "format.bone_smooth_window": 0,
                       **{f"format.mesh_style.{name}": value for name, value in more.items()}})

    return {
        "1": node("LoadImage", image=image_name),
        "2": node("CheckpointLoaderSimple", ckpt_name=files["people"]),
        "3": node("CLIPTextEncode", clip=["2", 1], text=f"person:{PEOPLE_FOUND}"),
        "4": node("SAM3_VideoTrack", images=["1", 0], model=["2", 0], conditioning=["3", 0],
                  detection_threshold=0.5, max_objects=PEOPLE_FOUND, detect_interval=1),
        "5": node("SAM3DBody_Loader", model_file=files["body"]),
        # fov 0 is the node's own guess: a focal length of the picture's diagonal, which is
        # also what the page takes when it is told none.
        "6": node("SAM3DBody_Predict", sam3d_body_model=["5", 0], image=["1", 0],
                  track_data=["4", 0], run_hand_refinement=True, fov=0.0,
                  batch_size=PEOPLE_FOUND),
        "7": built("openpose", marker_radius_m=0.01, stick_radius_m=0.008, include_hands=True,
                   hand_marker_radius_m=0.005, hand_stick_radius_m=0.003,
                   face_style="disabled", face_marker_radius_m=0.0),
        "8": built("bones_only", bone_vis="octahedrons",
                   **{"bone_vis.bone_vis_radius_m": 0.02,
                      "bone_vis.bone_vis_color": "white"}),
        "joints": node("SaveGLB", mesh=["7", 0], filename_prefix=f"{SAVED_AS}-joints"),
        "bones": node("SaveGLB", mesh=["8", 0], filename_prefix=f"{SAVED_AS}-bones"),
        "9": node("SAM3_TrackToMask", track_data=["4", 0], object_indices=""),
        "10": node("MaskToImage", mask=["9", 0]),
        "seen": node("PreviewImage", images=["10", 0]),
    }


def saved_files(entry: dict[str, Any]) -> dict[str, dict[str, str]]:
    """The files of `graph` in its /history entry (`joints`, `bones` and `seen`), as
    `/view` takes them."""
    found = {}
    for name in ("joints", "bones", "seen"):
        output = (entry.get("outputs") or {}).get(name) or {}
        file = next((item for items in output.values() if isinstance(items, list)
                     for item in items if isinstance(item, dict) and item.get("filename")), None)
        if file is None:
            raise PoseReadError("ComfyUI gave no pose for this picture")
        found[name] = {"filename": file["filename"], "subfolder": file.get("subfolder", ""),
                       "type": file.get("type", "output")}
    return found


def anybody(seen: bytes) -> bool:
    """Whether SAM 3 found a person, from the picture `seen`."""
    try:
        with Image.open(io.BytesIO(seen)) as img:
            return img.convert("L").getextrema()[1] > 127
    except (OSError, SyntaxError, ValueError) as exc:
        raise PoseReadError(f"ComfyUI gave a picture arthouse cannot read ({exc})") from exc


def places(head: bytes) -> dict[str, dict[str, Point]]:
    """Where every named node of a GLB file is, by the top node it hangs from (one for
    each person). `head` is the start of the file: its JSON comes first."""
    try:
        magic, _, _, length, kind = struct.unpack_from("<4sIII4s", head)
        if magic != b"glTF" or kind != b"JSON" or len(head) < 20 + length:
            raise ValueError("not the head of a GLB file")
        scene = json.loads(head[20:20 + length])
        nodes = scene["nodes"]
        found: dict[str, dict[str, Point]] = {}
        # (node, the turn and the place of what it hangs from, its person)
        ahead = [(index, _AS_IT_IS, [0.0, 0.0, 0.0], None)
                 for index in scene["scenes"][0]["nodes"]]
        if len(nodes) > 10_000:
            raise ValueError("too many nodes")
        for _ in nodes:  # each node hangs from one other: never more steps than nodes
            if not ahead:
                break
            index, frame, origin, person = ahead.pop()
            node = nodes[index]
            at = [o + sum(axis[k] * v for axis, v in
                          zip(frame, node.get("translation") or (0.0, 0.0, 0.0), strict=True))
                  for k, o in enumerate(origin)]
            turned = _turned(frame, node.get("rotation"), node.get("scale"))
            name = str(node.get("name") or index)
            person = person or name
            found.setdefault(person, {})[name] = at
            ahead += [(child, turned, at, person) for child in node.get("children") or []]
    except (struct.error, ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
        raise PoseReadError(f"ComfyUI gave a pose file arthouse cannot read ({exc})") from exc
    return found


#: A frame is where its three axes point, in the space of the whole file.
_AS_IT_IS = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]


def _turned(frame: list[Point], rotation: Any, scale: Any) -> list[Point]:
    """`frame` turned by a quaternion (x, y, z, w) and scaled, both in its own space."""
    x, y, z, w = rotation or (0.0, 0.0, 0.0, 1.0)
    size = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / size, y / size, z / size, w / size
    axes = ((1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w)),
            (2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w)),
            (2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y)))
    return [[much * sum(frame[k][j] * axis[k] for k in range(3)) for j in range(3)]
            for axis, much in zip(axes, scale or (1.0, 1.0, 1.0), strict=True)]


def people(joints: bytes, bones: bytes) -> list[Person]:
    """The people of the two files, as `mcp_pose.pose_config` takes them: the largest in
    the picture first, without the ones in the background."""
    named, inner = places(joints), places(bones)
    found = [person for track, points in named.items()
             if (person := _person(points, inner.get(track, {}))) is not None]
    found.sort(key=_height, reverse=True)
    return [person for person in found[:PEOPLE_KEPT]
            if _height(person) >= BACKGROUND * _height(found[0])]


def _person(points: dict[str, Point], bones: dict[str, Point]) -> Person | None:
    """One person's points by the names mcp-pose gives them, without those the camera has
    beside or behind it (a hand held out past it). None without a trunk."""
    points, bones = [{name: at for name, at in some.items()
                      if all(map(math.isfinite, at)) and at[2] < _NEAREST}
                     for some in (points, bones)]
    person: Person = {}
    if "openpose_Nose" in points:
        person["nose"] = points["openpose_Nose"]
    for side in "lr":
        big = side.upper()
        for part in _PARTS:
            if (at := points.get(f"openpose_{big}{part}")) is not None:
                person[f"{part.lower()}_{side}"] = at
        hand = [points.get(f"openpose_{big}_{name}") for name in ("wrist", *_FINGERS)]
        if None not in hand:
            person[f"hand_{side}"] = hand
        ankle, toes = person.get(f"ankle_{side}"), bones.get(_TOES[side])
        if ankle and toes and math.dist(ankle, toes) < _FOOT:
            person[f"toes_{side}"] = toes
    return person if all(name in person for name in _NEEDED) else None


def _height(person: Person) -> float:
    """How large a person is in the picture: the longer side of what their joints span."""
    seen = [(at[0] / -at[2], at[1] / -at[2]) for name, at in person.items()
            if not name.startswith("hand")]
    return max(max(axis) - min(axis) for axis in zip(*seen, strict=True))
