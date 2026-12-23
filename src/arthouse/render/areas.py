"""Finding a part of an image by its name, for `inpaint` with `area`.

A word such as "eye" or "hand" becomes a mask without the user painting one. Two kinds
of detector do it, both run inside ComfyUI:

- SAM 3.1 (ComfyUI's own `SAM3_Detect`), which finds any thing named in English. Measured
  on Anima pictures (15 December 2026, RTX 3070): "eye" found 20 of 20 eyes in seven
  pictures, "hand" 18 of 18 hands, "face" 8 of 10 faces (it missed faces in groups).
  A plain word gives only its best match: `:N` after it asks for up to N.
- YOLO detectors run by the Impact Pack and its Subpack: a face detector, which found 10 of 10 faces, and an anime NSFW detector, the
  only one fit for nudity (SAM 3 marked faces and noses as nipples in dressed pictures).

Every match is repainted: a word cannot choose one of them. arthouse counts the separate
regions found (`regions`; parts that touch count as one) so the caller can say so.
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from typing import Any

from PIL import Image

#: SAM 3.1 as Comfy-Org repackages it: one checkpoint that `CheckpointLoaderSimple`
#: opens as a model and its text encoder.
SAM3_FOLDER = "checkpoints"
SAM3_FILE = "sam3.1_multiplex_fp16.safetensors"
SAM3_URL = ("https://huggingface.co/Comfy-Org/sam3.1/resolve/main/checkpoints/"
            "sam3.1_multiplex_fp16.safetensors")
SAM3_NODES = ("CheckpointLoaderSimple", "CLIPTextEncode", "SAM3_Detect", "MaskToImage",
              "PreviewImage", "LoadImage")
#: Up to this many matches of the word (SAM 3 keeps the best ones above the threshold):
#: enough for the eyes and hands of a group.
SAM3_MATCHES = 16
SAM3_THRESHOLD = 0.5

#: The YOLO files as the Subpack names them in `UltralyticsDetectorProvider`.
FACE_MODEL = "face_yolov9c.pt"
NSFW_MODEL = "ntd11_anime_nsfw_segm_v5-variant1.pt"
FACE_NODES = ("UltralyticsDetectorProvider", "BboxDetectorCombined_v2", "MaskToImage",
              "PreviewImage", "LoadImage")
NSFW_NODES = ("UltralyticsDetectorProvider", "SegmDetectorSEGS", "SegsToCombinedMask",
              "MaskToImage", "PreviewImage", "LoadImage")
#: Measured at 0.35 (no false face in seven pictures).
FACE_THRESHOLD = 0.35
#: One false find at 0.53 in six dressed pictures; the two true ones scored 0.86 and 0.90.
NSFW_THRESHOLD = 0.6

#: Words for nudity, and the labels of the NSFW detector they stand for. The detector's
#: own labels are nipples, pussy, anus, penis, testicles, cross-section and x-ray.
NSFW_LABELS: dict[str, tuple[str, ...]] = {
    "nipple": ("nipples",), "nipples": ("nipples",),
    "pussy": ("pussy",), "vagina": ("pussy",), "vulva": ("pussy",),
    "penis": ("penis",), "anus": ("anus",), "testicles": ("testicles",),
    "genitals": ("pussy", "penis", "testicles"),
}
FACE_WORDS = {"face", "faces"}
#: Plurals SAM 3 finds better in the singular ("eyes" gave one box for a pair, or
#: three for two eyes; "eye" gave each eye once). Other words go as they are.
SINGULAR = {"eyes": "eye", "hands": "hand", "ears": "ear", "feet": "foot", "legs": "leg",
            "arms": "arm", "fingers": "finger", "faces": "face"}

_WORDS = re.compile(r"^[a-z][a-z \-]{0,38}[a-z]$|^[a-z]$")

#: Find nothing smaller than this share of the picture: a speck is noise, not a part.
MIN_REGION_SHARE = 0.00002
#: How many regions of a painted area are told one by one.
MAX_PLACES = 6
#: Work on a copy this large on its long side to find separate regions.
REGION_SIDE = 320


class AreaError(ValueError):
    """The area cannot be found here, or was not found. The message says what to do."""


@dataclass(frozen=True)
class Route:
    """Which detector looks for a word, and what it is asked."""
    detector: str  # "sam3" | "face" | "nsfw"
    word: str  # the word as the caller wrote it, cleaned
    query: str  # what the detector is given: a SAM 3 prompt, or NSFW labels
    labels: tuple[str, ...] = ()


@dataclass
class Found:
    """What a detector found: the mask (white is the area) and where it is."""
    mask: Image.Image
    boxes: list[list[int]] = field(default_factory=list)  # [x, y, w, h], image pixels
    percent: float = 0.0  # share of the picture inside the mask, before it is softened


def clean(text: str) -> str:
    """The area as one to five plain English words, lower case."""
    word = " ".join((text or "").lower().split())
    if not word or not _WORDS.match(word) or len(word.split()) > 5:
        raise AreaError("`area` names the part in plain English words, such as \"eye\", "
                        "\"hand\" or \"hair\": letters, spaces and hyphens only")
    return word


def route(text: str, ready: dict[str, str]) -> Route:
    """The detector for `text`, given which ones are ready (`readiness`). A face goes
    to the face detector when there is one; nudity only ever to the NSFW detector."""
    word = clean(text)
    if word in NSFW_LABELS:
        if "nsfw" not in ready:
            raise AreaError(f"finding '{word}' needs the NSFW detector, and it is not "
                            "installed here. `check_environment` (`areas`, `to_install`) "
                            "says how to add the detectors: offer that to the person. For "
                            "now call `mark_area` and ask them to paint it")
        return Route("nsfw", word, ",".join(NSFW_LABELS[word]), NSFW_LABELS[word])
    if word in FACE_WORDS and "face" in ready:
        return Route("face", word, "face")
    if "sam3" not in ready:
        raise AreaError("finding an area by its name needs SAM 3, and it is not ready on "
                        "this ComfyUI. `check_environment` (`areas`, `to_install`) says how "
                        "to add the detectors: offer that to the person. For now call "
                        "`mark_area` and ask them to paint the area")
    *before, last = word.split()
    query = " ".join([*before, SINGULAR.get(last, last)])
    return Route("sam3", word, f"{query}:{SAM3_MATCHES}")


def _options(info: dict[str, Any], node: str, name: str) -> list[str]:
    """The values a combo input of a node offers, in either of the forms ComfyUI uses."""
    spec = (((info.get(node) or {}).get("input") or {}).get("required") or {}).get(name)
    if not isinstance(spec, (list, tuple)) or not spec:
        return []
    first = spec[0]
    if isinstance(first, list):
        return [str(v) for v in first]
    if len(spec) > 1 and isinstance(spec[1], dict):
        return [str(v) for v in spec[1].get("options") or []]
    return []


def _pick(options: list[str], file: str, prefix: str = "") -> str | None:
    """The option that is `file` (under `prefix`, in any subfolder), as ComfyUI spells it."""
    for option in options:
        rest = option[len(prefix):] if option.startswith(prefix) else None
        if rest is not None and rest.replace("\\", "/").rsplit("/", 1)[-1] == file:
            return option
    return None


def readiness(info: dict[str, Any]) -> tuple[dict[str, str], dict[str, list[str]]]:
    """From ComfyUI's /object_info: {detector: the file name to send} for each one that
    can run, and {detector: what it lacks} for each one that cannot."""
    ready: dict[str, str] = {}
    lacking: dict[str, list[str]] = {}

    def check(name: str, nodes: tuple[str, ...], node: str, field_name: str,
              file: str, prefix: str = "") -> None:
        absent = [n for n in nodes if n not in info]
        chosen = _pick(_options(info, node, field_name), file, prefix) if node in info else None
        if absent or chosen is None:
            # Without the loader node the files cannot be seen: say only what is known.
            lacking[name] = [f"node {n}" for n in absent] + (
                [f"file {file}"] if chosen is None and node in info else [])
        else:
            ready[name] = chosen

    check("sam3", SAM3_NODES, "CheckpointLoaderSimple", "ckpt_name", SAM3_FILE)
    check("face", FACE_NODES, "UltralyticsDetectorProvider", "model_name", FACE_MODEL, "bbox/")
    check("nsfw", NSFW_NODES, "UltralyticsDetectorProvider", "model_name", NSFW_MODEL, "segm/")
    return ready, lacking


def graph(found_by: Route, image_name: str, ready: dict[str, str]) -> dict:
    """The ComfyUI graph that turns the uploaded image into a black and white mask of
    what `found_by` looks for, shown as a temporary preview. Nothing found gives a
    black mask, not an error."""
    load = {"class_type": "LoadImage", "inputs": {"image": image_name}}
    tail = {"8": {"class_type": "MaskToImage", "inputs": {"mask": ["5", 0]}},
            "9": {"class_type": "PreviewImage", "inputs": {"images": ["8", 0]}}}
    if found_by.detector == "sam3":
        return {
            "1": load,
            "2": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ready["sam3"]}},
            "3": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 1],
                                                             "text": found_by.query}},
            "5": {"class_type": "SAM3_Detect", "inputs": {
                "model": ["2", 0], "image": ["1", 0], "conditioning": ["3", 0],
                "threshold": SAM3_THRESHOLD, "refine_iterations": 2,
                "individual_masks": False}},
            **tail}
    provider = {"class_type": "UltralyticsDetectorProvider",
                "inputs": {"model_name": ready[found_by.detector]}}
    if found_by.detector == "face":
        return {
            "1": load, "2": provider,
            "5": {"class_type": "BboxDetectorCombined_v2", "inputs": {
                "bbox_detector": ["2", 0], "image": ["1", 0],
                "threshold": FACE_THRESHOLD, "dilation": 0}},
            **tail}
    return {
        "1": load, "2": provider,
        "4": {"class_type": "SegmDetectorSEGS", "inputs": {
            "segm_detector": ["2", 1], "image": ["1", 0], "threshold": NSFW_THRESHOLD,
            "dilation": 0, "crop_factor": 1.0, "drop_size": 10,
            "labels": found_by.query}},
        "5": {"class_type": "SegsToCombinedMask", "inputs": {"segs": ["4", 0]}},
        **tail}


def read_mask(data: bytes, size: tuple[int, int]) -> Found:
    """The mask ComfyUI sent back, at the picture's size, with its regions."""
    with Image.open(io.BytesIO(data)) as img:
        mask = img.convert("L")
    if mask.size != size:
        mask = mask.resize(size, Image.Resampling.NEAREST)
    mask = mask.point(lambda v: 255 if v >= 128 else 0)
    painted = mask.histogram()[255]
    return Found(mask=mask, boxes=regions(mask),
                 percent=round(100 * painted / (size[0] * size[1]), 2))


def regions(mask: Image.Image) -> list[list[int]]:
    """The separate white parts of `mask`, as [x, y, w, h] boxes, largest first.
    Specks below MIN_REGION_SHARE of the picture are left out. Parts are counted on a
    small copy, where any trace of white counts and diagonal neighbours join, so a thin
    part (a frame, a strand) stays one region; parts that touch are one region."""
    scale = min(1.0, REGION_SIDE / max(mask.size))
    small = mask if scale == 1.0 else mask.resize(
        (max(1, round(mask.width * scale)), max(1, round(mask.height * scale))),
        Image.Resampling.BOX)
    w, h = small.size
    pixels = small.load()
    seen = bytearray(w * h)
    smallest = max(1, round(MIN_REGION_SHARE * w * h))
    boxes: list[tuple[int, list[int]]] = []
    for start in range(w * h):
        if seen[start] or not pixels[start % w, start // w]:
            continue
        seen[start] = 1
        stack, count = [start], 0
        x0, y0, x1, y1 = w, h, 0, 0
        while stack:
            at = stack.pop()
            x, y = at % w, at // w
            count += 1
            x0, y0, x1, y1 = min(x0, x), min(y0, y), max(x1, x), max(y1, y)
            for nx, ny in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1),
                           (x - 1, y - 1), (x + 1, y - 1), (x - 1, y + 1), (x + 1, y + 1)):
                if 0 <= nx < w and 0 <= ny < h:
                    n = ny * w + nx
                    if not seen[n] and pixels[nx, ny]:
                        seen[n] = 1
                        stack.append(n)
        if count >= smallest:
            boxes.append((count, [round(x0 / scale), round(y0 / scale),
                                  round((x1 - x0 + 1) / scale), round((y1 - y0 + 1) / scale)]))
    boxes.sort(key=lambda item: -item[0])
    return [box for _, box in boxes]


def place(box: list[int], size: tuple[int, int]) -> str:
    """Where a region is, in words for a prompt: "upper right of the image"."""
    x, y, w, h = box
    if w >= 0.8 * size[0] and h >= 0.8 * size[1]:
        return "most of the image"
    across = ("left", "", "right")[min(2, int(3 * (x + w / 2) / size[0]))]
    down = ("upper", "", "lower")[min(2, int(3 * (y + h / 2) / size[1]))]
    if w >= 0.8 * size[0]:
        return f"{down or 'middle'} part of the image, across its whole width"
    if h >= 0.8 * size[1]:
        return f"{across or 'middle'} side of the image, over its whole height"
    if not across and not down:
        return "center of the image"
    if not across:
        return f"{down} middle of the image"
    return f"{down} {across} of the image" if down else f"{across} side of the image"


def painted(mask: Image.Image) -> dict[str, Any]:
    """Where the area the user painted is: its regions, largest first, as `edit` tells
    of one found by name, and the place of each in words."""
    mask = mask.convert("L").point(lambda v: 255 if v >= 128 else 0)
    boxes = regions(mask)
    return {"where": [place(box, mask.size) for box in boxes[:MAX_PLACES]],
            "regions": len(boxes), "boxes": boxes[:MAX_PLACES],
            "marked_percent": round(100 * mask.histogram()[255] / (mask.width * mask.height), 2)}
