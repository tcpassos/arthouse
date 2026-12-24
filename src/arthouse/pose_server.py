"""`edit_pose`: a mannequin in the chat, for the user to set the pose of a picture.

The page is mcp-pose, an MCP App. It opens on a person standing, on a pose saved before, or
on the people of a picture (`arthouse.render.pose_reader`), and hands the pose back with
`save_pose`, which only the page sees. What is kept is in `arthouse.poses`; making a picture
in the pose is the work of `render` (`control`) and `edit` (`instruct` with `pose`).

Imported at the end of `server`.
"""
from __future__ import annotations

import asyncio
import json
import math
import secrets
from pathlib import Path
from typing import Any

import mcp_pose
from mcp.server.mcpserver import Context, Image
from mcp.types import CallToolResult, TextContent

from arthouse import canvas, jobs, modelpkg, poses
from arthouse import server as srv
from arthouse.modelpkg import ModelPackage, PackageError
from arthouse.poses import PoseRefused, Record
from arthouse.render import generate as gen_mod
from arthouse.render import pose_reader
from arthouse.render.client import (
    ComfyClient,
    ComfyError,
    ComfyExecutionFailed,
    ComfyLost,
    ComfyRejected,
    ComfyTimeout,
)
from arthouse.render.generate import Generation, RenderInputError

mcp = srv.mcp

PAGE_URI = "ui://arthouse/pose"
SHAPES_URI = "ui://arthouse/pose-shapes"
POSE_URI = "arthouse://pose/{pose_id}"
#: The add-on with what reads a picture (models/addons/poses.json).
ADDON = "poses"
#: The sides of a pose made for a picture: its guides are resized to the picture after.
SIDE_MIN, SIDE_MAX = 64, 1536
#: How far apart two proportions may be and still be the same shape.
SAME_SHAPE = 0.01

_PAGE_ONLY = {"ui": {"visibility": ["app"]}}


@mcp.resource(PAGE_URI, name="pose", title="Pose editor",
              description="A page where the user poses a mannequin for a picture.",
              mime_type=mcp_pose.RESOURCE_MIME)
def pose_page() -> str:
    return mcp_pose.page()


@mcp.resource(SHAPES_URI, name="pose-shapes", title="Body shapes", mime_type="text/plain",
              description="For the pose editor, not for the assistant: the mannequin's bodies.")
def pose_shapes() -> str:
    return mcp_pose.shapes()


@mcp.resource(POSE_URI, name="saved-pose", title="Saved pose", mime_type="application/json",
              description="For the pose editor, not for the assistant: the pose as it was saved.")
def saved_pose(pose_id: str, ctx: Context | None = None) -> str:
    """The pose saved last, else the one the page starts from, else nothing."""
    srv.page_ran(ctx, srv.POSES)
    record = poses.load(srv.settings().data_dir, pose_id)
    pose = (record.pose or record.start) if record is not None else None
    return json.dumps(pose) if pose else ""


# --- opening the page ---------------------------------------------------------------------

@mcp.tool(meta={"ui": {"resourceUri": PAGE_URI}, "ui/resourceUri": PAGE_URI},
          structured_output=False)
@srv._reports_progress
async def edit_pose(generation_id: str | None = None, size: str | None = None,
                    package: str | None = None, ctx: Context | None = None) -> CallToolResult:
    """Show a 3D mannequin in the chat for the user to pose, body, hands and camera. Call it
    when the user wants to change the pose of someone in a picture ("change her pose", "raise
    his arm") or to choose an exact pose for a new one. Then wait: the page says in the
    chat when the pose is saved.

    Args:
        generation_id: A picture: the mannequin starts in the pose of the person in it, and
            the pose is for changing that picture. Or a `pose_id` from before, to go on
            with that pose. Omit for a person standing.
        size: For a new picture: the size name it will be rendered at (see get_guide). With
            a `pose_id`, to frame that pose again for another size. Not with a picture.
        package: The model that will make the picture, when get_guide listed more than one.

    Returns a `pose_id`, for `edit` (`pose`) or `render` (`control`) once it is saved.
    """
    if ctx is not None and not srv._offers_pages(ctx):
        return srv._error_result(
            "this chat does not show pages, so the user cannot pose the mannequin here",
            next="Say so, and offer to change the picture by a description of the pose, or to "
                 "follow the pose of a picture they like (`render` with `control`).")
    try:
        record, told = await _opened(generation_id, size, package)
        config = _config(record)
    except (srv.PackageChoice, PackageError, PoseRefused, RenderInputError, ComfyError,
            canvas.MaskError, ValueError, OSError) as exc:
        return srv._error_result(str(exc))
    text, meta = mcp_pose.tool_result(
        config, status="waiting", pose_id=record.id,
        next="The mannequin is on screen. Ask the user to set the pose and to press the button "
             "that uses it; the page then says so in the chat. When it does, call "
             "`get_generation` with this pose_id: it shows the pose and says how to make the "
             "picture. " + told + srv._unless_seen(
                 ctx, srv.POSES, "offer to change the picture by a description of the pose."))
    return CallToolResult(content=[TextContent(type="text", text=text)], meta=meta)


def _config(record: Record) -> dict[str, Any]:
    # Behind the mannequin the page shows the picture it came from, when it has its shape.
    source = gen_mod.load_generation(srv.settings().generations_dir, record.source_id) \
        if record.source_id is not None else None
    behind = source is not None and same_shape(source, record.sizes[0])
    return mcp_pose.pose_config(
        save_tool="save_pose", save_arguments={"pose_id": record.id}, sizes=record.sizes,
        points=record.points, pose_resource=POSE_URI.format(pose_id=record.id),
        shapes_resource=SHAPES_URI,
        image_tool="pose_image" if behind else None,
        image_arguments={"pose_id": record.id} if behind else None)


async def _opened(generation_id: str | None, size: str | None,
                  package: str | None) -> tuple[Record, str]:
    """The record the page opens on, and what the assistant should know of it."""
    data_dir = srv.settings().data_dir
    if generation_id is None:
        pkg, _ = await srv.active_package(package=package)
        _check_follows(pkg)
        record = Record(id=gen_mod.new_generation_id(), model=pkg.name, sizes=_sizes(pkg, size))
        poses.keep(data_dir, record)
        return record, ""
    earlier = poses.load(data_dir, generation_id)
    if earlier is not None:
        return await _reopened(earlier, size, package), ""
    if size is not None:
        raise RenderInputError("a pose taken from a picture is for that picture's own size: "
                               "leave `size` out")
    return await _from_picture(srv._done_generation(generation_id, editable=True), package)


def _sizes(pkg: ModelPackage, first: str | None) -> list[tuple[int, int]]:
    """The sizes of picture the model makes, the one named `first` ahead of the others."""
    sizes = pkg.operation(gen_mod.OPERATION).sizes
    if first is not None and first not in sizes:
        raise RenderInputError(f"unknown size '{first}'. Allowed: {', '.join(sizes)}")
    chosen = [sizes[first]] if first is not None else []
    return list(dict.fromkeys(tuple(size) for size in [*chosen, *sizes.values()]))


def _check_follows(pkg: ModelPackage) -> None:
    if not any(control.guide for control in pkg.controls.values()):
        raise PackageError(f"model '{pkg.name}' cannot follow a pose made on the mannequin")


async def _reopened(earlier: Record, size: str | None, package: str | None) -> Record:
    """An earlier pose to go on with: itself, or a copy when a picture was made with it or
    it is to have another size."""
    data_dir = srv.settings().data_dir
    pose = earlier.pose or earlier.start
    changes: dict[str, Any] = {}
    if size is not None:
        pkg, _ = await srv.active_package(package=package or earlier.model or None)
        _check_follows(pkg)
        wanted = _sizes(pkg, size)[0]
        if pose is None and earlier.points is not None:
            raise PoseRefused("the user has not saved this pose yet: it can take another size "
                              "once they have")
        # It leaves the picture it came from: it is for a new one, of this size.
        changes = {"model": pkg.name, "sizes": [wanted], "source_id": None, "points": None,
                   "found": 0, "changes": False}
        pose = poses.resized(pose, wanted) if pose is not None else None
    elif poses.is_free(earlier, srv._edit_failed):
        return earlier
    record = earlier.model_copy(update={
        **changes, "id": gen_mod.new_generation_id(), "start": pose, "pose": None,
        "used_by": []})
    poses.keep(data_dir, record)
    return record


# --- a picture's pose ---------------------------------------------------------------------

async def _from_picture(source: Generation, package: str | None) -> tuple[Record, str]:
    """The pose of the people in `source`: the one opened with them before, while no
    picture was made with it, else a new one."""
    client = srv._client()
    data_dir = srv.settings().data_dir
    own = package or (source.model if source.model in srv.image_packages() else None)
    pkg, _ = await srv.active_package(
        source.params if own == source.model else None, package=own)
    why_not = _cannot_change(pkg, source, source.params if own == source.model else {})
    if why_not is None:
        # What would refuse the change is said before the user makes the pose, not after.
        await srv.check_instruct(client, pkg, source, posed=True)
    else:
        _check_follows(pkg)
    people = await _people(client, source)
    kept = poses.kept_read(data_dir, source) or {}
    record = poses.load(data_dir, kept["pose_id"]) if kept.get("pose_id") else None
    changes = why_not is None and len(people) <= pkg.instruct().pose.people
    if record is None or not poses.is_free(record, srv._edit_failed) \
            or (record.model, record.changes) != (pkg.name, changes):
        # A pose for this picture is of its size; one for a new picture, of a size the
        # model makes.
        sizes = [_size_for(source)] if changes else _nearest_first(pkg, source)
        record = Record(id=gen_mod.new_generation_id(), model=pkg.name, source_id=source.id,
                        found=len(people), changes=changes, sizes=sizes,
                        points={"people": people, "focal": _focal(source, sizes[0])})
        poses.keep(data_dir, record)
        poses.keep_read(data_dir, source, people, record.id)
    if why_not is not None:
        return record, (f"This picture itself cannot be given the pose ({why_not}): the pose "
                        "serves for a new picture, with `render`. Say so now. ")
    if not changes:
        return record, ("There are two people in this picture, and only a picture of one can be "
                        "changed: with both, the pose serves for a new picture. Say so now. ")
    return record, ""


def _size_for(source: Generation) -> tuple[int, int]:
    """The picture's own size, smaller when a side is longer than the page needs."""
    scale = min(1.0, SIDE_MAX / max(source.width, source.height))
    return (max(SIDE_MIN, round(source.width * scale)),
            max(SIDE_MIN, round(source.height * scale)))


def _nearest_first(pkg: ModelPackage, source: Generation) -> list[tuple[int, int]]:
    """The sizes the model makes, the ones with a shape like the picture's ahead."""
    ratio = source.width / source.height
    return sorted(_sizes(pkg, None), key=lambda size: abs(size[0] / size[1] - ratio))


def _focal(source: Generation, size: tuple[int, int]) -> float:
    """The focal length the people were read with (the picture's diagonal), in pixels of a
    picture of another size that shows as much from top to bottom."""
    return math.hypot(source.width, source.height) * size[1] / source.height


def _cannot_change(pkg: ModelPackage, source: Generation, params: dict[str, Any]) -> str | None:
    """Why the model cannot give a person of `source` a pose, or None when it can."""
    told = pkg.instruct()
    if told is None or told.pose is None:
        return f"{pkg.title or pkg.name} has no such change"
    on_file = srv.file_controls(pkg, srv.model_file(pkg, params))
    if on_file is not None and modelpkg.INSTRUCT_POSE not in on_file:
        return "the model file it was made with does not follow a pose there"
    return None


#: One reading of a picture at a time: a chat program may call a tool twice.
_reading: dict[str, asyncio.Lock] = {}


async def _people(client: ComfyClient, source: Generation) -> list[dict[str, Any]]:
    """The people of the picture, as `mcp_pose.pose_config` takes them, read once."""
    data_dir = srv.settings().data_dir
    async with _reading.setdefault(source.id, asyncio.Lock()):
        try:
            kept = poses.kept_read(data_dir, source)
            if kept is None:
                people = await _read(client, source)
                poses.keep_read(data_dir, source, people)
                return people
            return kept["people"]
        finally:
            _reading.pop(source.id, None)


async def _read(client: ComfyClient, source: Generation) -> list[dict[str, Any]]:
    files, lacking = pose_reader.readiness(await srv._object_info(client))
    if lacking:
        await srv._ask_comfyui_folders()  # decides whether it can be installed here
        raise PoseRefused(f"reading the pose of a picture is not ready here: it lacks "
                          f"{', '.join(lacking)}. {remedy(lacking)} Meanwhile `edit_pose` "
                          "without a picture opens the mannequin standing.")
    data = await asyncio.to_thread(Path(source.images[0]).read_bytes)
    name = await client.upload_image(
        f"arthouse-pose-{source.id}-{secrets.token_hex(3)}.png", data)
    prompt_id = await client.submit(pose_reader.graph(name, files))
    wait = srv.settings().render_wait
    try:
        entry = await client.wait(prompt_id, timeout=wait, detect_lost=True)
    except ComfyTimeout:
        await client.cancel(prompt_id)
        raise PoseRefused(f"ComfyUI is busy and did not read the pose within {wait:.0f} s: try "
                          "again when it is free") from None
    except (ComfyExecutionFailed, ComfyLost, ComfyRejected) as exc:
        raise PoseRefused(f"reading the pose failed in ComfyUI ({exc}). Without a picture, "
                          "`edit_pose` opens the mannequin standing") from None
    saved = pose_reader.saved_files(entry)
    people = []
    if pose_reader.anybody(await client.download(saved["seen"])):
        people = pose_reader.people(*[
            await client.download_start(saved[name], pose_reader.HEAD_BYTES)
            for name in ("joints", "bones")])
    if not people:
        raise PoseRefused("nobody was found in this picture. Without a picture, `edit_pose` "
                          "opens the mannequin standing")
    return people


@mcp.tool(meta=_PAGE_ONLY, structured_output=False)
def pose_image(pose_id: str, ctx: Context | None = None) -> list[Any] | CallToolResult:
    """For the pose editor, not for the assistant: the picture the pose came from."""
    srv.page_ran(ctx, srv.POSES)
    try:
        record = poses.load(srv.settings().data_dir, pose_id)
        if record is None or record.source_id is None:
            raise PoseRefused("this pose came from no picture")
        data, _, _ = canvas.canvas_jpeg(srv._done_generation(record.source_id).images[0])
    except (PoseRefused, canvas.MaskError, OSError) as exc:
        return srv._error_result(str(exc))
    return [Image(data=data, format="jpeg")]


# --- the pose comes back ------------------------------------------------------------------

@mcp.tool(meta=_PAGE_ONLY, structured_output=False)
def save_pose(pose_id: str, pose: dict[str, Any], guides: dict[str, Any],
              ctx: Context | None = None) -> str:
    """For the pose editor, not for the assistant: store the pose and the pictures of it, as
    mcp-pose sends them."""
    srv.page_ran(ctx, srv.POSES)
    cfg = srv.settings()
    try:
        record = poses.load(cfg.data_dir, pose_id)
        if record is None:
            raise PoseRefused("this page has expired: ask for the pose editor again")
        poses.save(cfg.data_dir, cfg.images_dir, cfg.generations_dir, record, pose, guides,
                   _size_name(record.model, pose.get("size")), srv._edit_failed)
    except (PoseRefused, OSError) as exc:
        return json.dumps({"error": str(exc)})
    return json.dumps({"pose_id": record.id})


def _size_name(model: str, size: Any) -> str:
    """What the model calls a size, or the size itself."""
    pkg = srv.image_packages().get(model)
    known = pkg.operation(gen_mod.OPERATION).sizes if pkg is not None else {}
    given = size if isinstance(size, list) and len(size) == 2 else [0, 0]
    return next((name for name, own in known.items() if list(own) == given),
                f"{given[0]}x{given[1]}")


# --- using it -----------------------------------------------------------------------------

def same_shape(pose: Generation, size: tuple[int, int]) -> bool:
    ratio = pose.width / pose.height
    return abs(size[0] / size[1] / ratio - 1) <= SAME_SHAPE


def _record(pose: Generation) -> Record:
    record = poses.load(srv.settings().data_dir, pose.id)
    if record is None or record.pose is None:
        raise RenderInputError(f"the pose '{pose.id}' is no longer kept: open a new one with "
                               "`edit_pose`")
    return record


def check_people(pose: Generation, most: int) -> None:
    """Raise when the pose has more people than what follows it can take."""
    if (people := _record(pose).people) > most:
        raise RenderInputError(
            f"this pose has {people} people, and this model follows a pose of {most}: ask the "
            "user to take one out (`edit_pose` with this pose), or use a model whose guide says "
            "two")


def for_change(pkg: ModelPackage, source: Generation, params: dict[str, Any],
               pose_id: str) -> Path:
    """The guide `edit` gives the model for the person of `source` to take the pose."""
    pose = srv._done_generation(pose_id)
    if pose.operation != gen_mod.POSE:
        raise RenderInputError(f"'{pose_id}' is not a pose: `pose` takes the `pose_id` "
                               "`edit_pose` gave")
    why_not = _cannot_change(pkg, source, params)
    if why_not is not None:
        raise RenderInputError(f"this picture cannot be given a pose ({why_not}): make a new "
                               "one, with `render` and the pose in `control`")
    piece = pkg.instruct().pose
    check_people(pose, piece.people)
    record = _record(pose)
    if record.source_id == source.id and record.found > piece.people:
        raise RenderInputError(
            f"there are {record.found} people in this picture, and only a picture of "
            f"{piece.people} can be given a pose: make a new one, with `render` and the pose in "
            "`control`")
    if not same_shape(pose, (source.width, source.height)):
        raise RenderInputError(
            f"the pose was made for a picture of {pose.width}x{pose.height} and this one is "
            f"{source.width}x{source.height}: open the editor on this picture, "
            f"edit_pose(generation_id=\"{source.id}\")")
    return poses.guide_path(srv.settings().images_dir, pose.id, piece.guide)


def about(pose: Generation) -> dict[str, Any]:
    """What `get_generation` says of a pose, with the way to make a picture in it."""
    try:
        record = _record(pose)
    except RenderInputError as exc:
        return {"next": str(exc)}
    new = ("For a new picture call `render` with `control: {\"generation_id\": "
           f"\"{pose.id}\"}}`, no `kind`, and a full prompt that says what they do as well.")
    change = ""
    source = gen_mod.load_generation(srv.settings().generations_dir, record.source_id) \
        if record.changes else None
    if source is not None and record.people == 1:
        change = (
            f"To give this pose to the person in {source.id}, call `edit` with that "
            "generation_id, operation \"instruct\", this id as `pose` and an `instruction`: "
            "one English sentence saying the pose you see here, naming what is different "
            "from the picture"
            + (f", with `package` \"{record.model}\"" if record.model != source.model else "")
            + (", and a full `prompt` for the picture as it will be"
               if record.model != source.model or not source.prompt else "") + ". ")
    return {"people": record.people,
            "next": "This is the mannequin as the user posed it, not a picture to show. "
                    + change + new}


# --- what is installed --------------------------------------------------------------------

def report(info: dict[str, Any]) -> dict[str, Any]:
    """`check_environment`'s `poses`: whether the pose of a picture can be read here."""
    _, lacking = pose_reader.readiness(info)
    if not lacking:
        return {"from_a_picture": "ready"}
    return {"from_a_picture": {"missing": lacking}, "to_install": remedy(lacking),
            "note": "Only for `edit_pose` with a picture; without one it opens the mannequin "
                    "standing."}


def remedy(lacking: list[str]) -> str:
    """How to add what reading a pose lacks."""
    if any(item.startswith("node ") for item in lacking):
        return ("The nodes come with ComfyUI itself: this one is older and has to be updated "
                "first.")
    if any(job.get("status") == "running" for job in jobs.reports()):
        return ("An install is running now: wait for it to end, then `check_environment` says "
                "whether it brought this.")
    if (why := srv._install_unavailable()) is None:
        return (f'Offer the person install_package(package="{ADDON}"): its first answer lists '
                "the size and the license to tell them.")
    addon = srv._addons().get(ADDON, {})
    files = "; ".join(f"{m['category']}/{m['url'].rsplit('/', 1)[-1]} from {m['url']}"
                      for m in addon.get("models", []))
    return f"arthouse cannot install it here: {why} The files: {files}. {addon.get('license', '')}"
