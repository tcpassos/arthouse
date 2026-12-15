"""A scene: blocks on a track, each a finished video or a clip to generate.

The scene editor page and the chat build a scene together. A block is either a video
that is already made (cut by `cut_in` and `cut_out`) or a block to generate, with a
prompt, a length and, optionally, the image it starts at (`start`) and the image it
ends at (`end`). Blocks touch; the seam between a block and the one before is either
`joined` (one continuous shot) or a cut.

How a block to generate starts and ends follows from the blocks around it:

- It starts at its own `start` image; otherwise, joined to the block before, it
  continues that block; otherwise it starts from the prompt alone.
- It ends at its own `end` image; otherwise, joined to the block after and that block
  starts at an image (its `start`, or the first frame of a video), it ends there;
  otherwise it ends free.
- A joined seam has one frame: when the block after starts at an image, the block
  before has no `end` of its own (`normalize` cuts the seam when both are set).

Each block is one generation (a "unit"; a model that takes several images in one
pass may later make a whole shot as one unit). What a block was made from is its
signature; every take keeps the signature it was made with, so a block whose inputs
changed is "stale", and going back to the earlier inputs finds the earlier take.

This module is pure: it knows nothing of ComfyUI. `server` runs the takes, `montage`
joins them.
"""
from __future__ import annotations

import hashlib
import json
import re
import secrets
import threading
import time
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from arthouse.modelpkg import ModelPackage, Timeline

#: Folder of the data directory where scenes are kept, one JSON file each.
FOLDER = "scenes"
MAX_BLOCKS = 40
PROMPT_MAX = 2000
_ID = re.compile(r"^scene-[0-9a-z-]{4,40}$")
_lock = threading.RLock()


class SceneError(ValueError):
    """A scene that cannot be read, or a change that cannot be made to one."""


class Outdated(SceneError):
    """The change was made on an older version of the scene than the one kept."""


class Block(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,40}$")
    kind: Literal["video", "gen"]
    #: Joined to the block before (one continuous shot), or cut. The first block's is ignored.
    joined: bool = True
    # A finished video: the generation and the part of it used, in seconds.
    media: str | None = None
    cut_in: float = 0.0
    cut_out: float | None = None
    # A block to generate.
    start: str | None = None
    end: str | None = None
    prompt: str = Field(default="", max_length=PROMPT_MAX)
    seconds: float = 5.0


class Take(BaseModel):
    model_config = ConfigDict(extra="forbid")
    #: The generation the workflow made, and the block's own clip cut from it.
    generation_id: str
    clip: str
    #: The clip as a generation of its own, so the next block can continue it.
    clip_id: str
    sig: str
    seed: int = 0
    frames: int = 0
    created_at: float = Field(default_factory=time.time)


class Scene(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    version: int = 1
    model: str
    title: str = ""
    style: str = Field(default="", max_length=PROMPT_MAX)
    size: int | float | None = None
    blocks: list[Block] = Field(default_factory=list)
    #: Every take of a block, oldest first, and the one chosen (an index), by block id.
    takes: dict[str, list[Take]] = Field(default_factory=dict)
    picks: dict[str, int] = Field(default_factory=dict)
    #: Blocks waiting to be generated, in order, and the one being generated with the
    #: generation it is (kept so a restart can collect it).
    queue: list[str] = Field(default_factory=list)
    running: dict[str, str] = Field(default_factory=dict)
    #: What the running block was sent with (its signature), by block id.
    running_sig: dict[str, str] = Field(default_factory=dict)
    #: Why a block's last run failed, by block id.
    errors: dict[str, str] = Field(default_factory=dict)
    stopping: bool = False
    #: The joined video, and what it was joined from.
    result_id: str | None = None
    result_key: str | None = None
    joining: bool = False
    join_error: str | None = None
    #: The version the assistant last read, and the last version the page wrote.
    agent_seen: int = 0
    user_version: int = 0
    created_at: float = Field(default_factory=time.time)


# --- keeping scenes ------------------------------------------------------------------

def new_id() -> str:
    return f"scene-{time.strftime('%Y%m%d-%H%M%S').lower()}-{secrets.token_hex(2)}"


def safe_id(scene_id: str) -> str:
    if not isinstance(scene_id, str) or not _ID.match(scene_id):
        raise SceneError(f"no scene '{scene_id}'")
    return scene_id


def _path(data_dir: Path, scene_id: str) -> Path:
    return data_dir / FOLDER / f"{safe_id(scene_id)}.json"


def load(data_dir: Path, scene_id: str) -> Scene:
    path = _path(data_dir, scene_id)
    try:
        return Scene.model_validate_json(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise SceneError(f"no scene '{scene_id}'") from None
    except (ValidationError, ValueError, OSError) as exc:
        raise SceneError(f"scene '{scene_id}' could not be read: {exc}") from None


def save(data_dir: Path, scene: Scene) -> None:
    path = _path(data_dir, scene.id)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(scene.model_dump_json(indent=1), encoding="utf-8")
    tmp.replace(path)


def lock() -> threading.RLock:
    """Held while a scene is read, changed and written back."""
    return _lock


# --- what a block is made of -----------------------------------------------------------

def length(block: Block, media_seconds: float | None = None) -> float:
    if block.kind == "video":
        end = block.cut_out if block.cut_out is not None else (media_seconds or 0.0)
        return max(0.0, end - block.cut_in)
    return block.seconds


def joined_before(blocks: list[Block], i: int) -> bool:
    return i > 0 and blocks[i].joined


def normalize(blocks: list[Block], tl: Timeline) -> list[str]:
    """Make the blocks follow the rules; return what was changed, in words."""
    said = []
    if blocks:
        blocks[0].joined = True
    for i, b in enumerate(blocks):
        if b.kind == "gen":
            whole = float(min(max(round(b.seconds), 1), tl.max_seconds))
            if whole != b.seconds:
                said.append(f"block {i + 1}: seconds are whole numbers from 1 to "
                            f"{tl.max_seconds:g}; it is {whole:g}")
            b.seconds = whole
            if b.end and not tl.end_frame:
                b.end = None
                said.append(f"block {i + 1}: this model takes no end image; it was left out")
            nxt = blocks[i + 1] if i + 1 < len(blocks) else None
            if b.end and nxt is not None and nxt.joined and _starts_at_image(nxt):
                nxt.joined = False
                said.append(f"block {i + 1} ends at its own image, so the seam to block "
                            f"{i + 2} was cut")
        else:
            b.start = b.end = None
            b.cut_in = max(0.0, b.cut_in)
            if b.cut_out is not None and b.cut_out <= b.cut_in:
                raise SceneError(f"block {i + 1}: cut_out must come after cut_in")
    return said


def _starts_at_image(block: Block) -> bool:
    return block.kind == "video" or bool(block.start)


def _sig(*parts: Any) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]


def plans(scene: Scene, pkg: ModelPackage, media_seconds: dict[str, float] | None = None
          ) -> list[dict[str, Any]]:
    """For each block: how it is made, its limits, its signature and its state.

    A plan has `op` (the workflow name within the package, None for a video block),
    `start` ("image", "continue", "text"), `end` ("own", "next_image", "next_video",
    "free"), `min_seconds`, `max_seconds`, `seconds` (what it lasts in the scene),
    `trim_before` (frames the block before loses where this one blends over it), `sig`,
    `state` and `warnings`. A block that cannot be made has `problem`."""
    tl = pkg.timeline
    if tl is None:
        raise SceneError(f"{pkg.name} makes no scenes")
    media_seconds = media_seconds or {}
    blocks = scene.blocks
    out: list[dict[str, Any]] = []
    for i, b in enumerate(blocks):
        if b.kind == "video":
            secs = length(b, media_seconds.get(b.media or ""))
            sig = _sig("video", b.media, b.cut_in, b.cut_out)
            out.append({"op": None, "seconds": round(secs, 3), "sig": sig, "state": "ready",
                        "trim_before": 0, "warnings": []})
            continue
        prev = blocks[i - 1] if joined_before(blocks, i) else None
        nxt = blocks[i + 1] if i + 1 < len(blocks) and blocks[i + 1].joined else None
        warnings: list[str] = []
        problem = None
        start = "image" if b.start else ("continue" if prev is not None and tl.ops.continue_
                                         else "text")
        if b.end and tl.end_frame:
            end, end_ref = "own", b.end
        elif nxt is not None and tl.end_frame and nxt.kind == "gen" and nxt.start:
            end, end_ref = "next_image", nxt.start
        elif nxt is not None and tl.end_frame and nxt.kind == "video":
            end, end_ref = "next_video", f"{nxt.media}@{nxt.cut_in}"
        else:
            end, end_ref = "free", None
        start_ref: Any = b.start
        trim_before = 0
        if start == "continue":
            prev_plan = out[i - 1]
            start_ref = ("after", prev_plan["sig"], _chosen_ref(scene, blocks[i - 1], prev_plan))
        if start == "image" and end == "free":
            op = tl.ops.image
        elif start == "image" and end == "own" and b.end == b.start and tl.ops.loop:
            op = tl.ops.loop
        elif start == "image":
            op = tl.ops.image_end
        elif start == "continue" and end == "free":
            op = tl.ops.continue_
            trim_before = tl.blend_frames
        elif start == "continue":
            # No operation continues a clip and ends at an image: the clip's last frame
            # becomes the start image, and the movement is not carried over.
            op = tl.ops.image_end
            warnings.append("continues from the last frame only: the movement is not "
                            "carried over, because it also ends at an image")
        elif tl.ops.text:
            op = tl.ops.text
            if end != "free":
                warnings.append("starts from the prompt, so its end image is not used")
                end, end_ref = "free", None
        else:
            op = None
            problem = "needs a start image: this model does not start from a prompt alone"
        if start == "continue" and prev is not None and prev.kind == "video" and end == "free" \
                and tl.carries == "last_frame":
            warnings.append("continues from the last frame only")
        op_spec = pkg.workflows().get(op) if op else None
        seconds_spec = None
        if op_spec is not None:
            seconds_spec = op_spec.params.get("seconds") or op_spec.params.get("add_seconds")
        lo = float(seconds_spec.min) if seconds_spec and seconds_spec.min is not None else 1.0
        hi = float(seconds_spec.max) if seconds_spec and seconds_spec.max is not None else tl.max_seconds
        secs = min(max(b.seconds, lo), hi)
        if secs != b.seconds:
            warnings.append(f"{op} takes {lo:g} to {hi:g} seconds; it will make {secs:g}")
        # A clip of n seconds has n*fps+1 frames; a continuation shows those less
        # the ones it blends over the clip before.
        real = (secs * tl.fps + 1 - trim_before) / tl.fps if trim_before else secs
        if op == tl.ops.loop and op is not None:
            real = secs  # the repeated last frame is already left out
        sig = _sig(scene.model, scene.size, scene.style, op, b.prompt.strip(), secs,
                   start, start_ref, end, end_ref)
        out.append({"op": op, "start": start, "end": end, "end_ref": end_ref,
                    "min_seconds": lo, "max_seconds": hi, "seconds": round(real, 3),
                    "trim_before": trim_before, "sig": sig, "warnings": warnings,
                    **({"problem": problem} if problem else {})})
    for i, b in enumerate(blocks):
        out[i]["state"] = state(scene, b, out[i])
    return out


def _chosen_ref(scene: Scene, block: Block, plan: dict[str, Any]) -> Any:
    if block.kind == "video":
        return plan["sig"]
    take = current_take(scene, block.id, plan["sig"])
    return take.generation_id if take else None


def current_take(scene: Scene, block_id: str, sig: str) -> Take | None:
    """The chosen take when it was made from what the block is now; otherwise the
    newest take that was. None when no take matches."""
    takes = scene.takes.get(block_id) or []
    pick = scene.picks.get(block_id)
    if pick is not None and 0 <= pick < len(takes) and takes[pick].sig == sig:
        return takes[pick]
    for take in reversed(takes):
        if take.sig == sig:
            return take
    return None


def state(scene: Scene, block: Block, plan: dict[str, Any]) -> str:
    """ready | running | queued | failed | stale | none | invalid."""
    if block.kind == "video":
        return "ready"
    if block.id in scene.running:
        return "running"
    if block.id in scene.queue:
        return "queued"
    if plan.get("problem"):
        return "invalid"
    if current_take(scene, block.id, plan["sig"]) is not None:
        return "ready"
    if block.id in scene.errors:
        return "failed"
    return "stale" if scene.takes.get(block.id) else "none"


def to_render(scene: Scene, plan_list: list[dict[str, Any]]) -> list[str]:
    """The blocks that have no take made from what they are now, in order."""
    return [b.id for b, p in zip(scene.blocks, plan_list)
            if b.kind == "gen" and p["state"] in ("none", "stale", "failed")]


def result_key(scene: Scene, plan_list: list[dict[str, Any]]) -> str:
    """What the joined video is made of: every block's signature and chosen take."""
    parts = []
    for b, p in zip(scene.blocks, plan_list):
        take = current_take(scene, b.id, p["sig"]) if b.kind == "gen" else None
        parts.append((p["sig"], take.generation_id if take else None, b.joined))
    return _sig(parts)


# --- changing a scene ------------------------------------------------------------------

def _with_defaults(raw: list[Any]) -> list[Any]:
    """The blocks with an `id` and a `kind` where the caller left them out: an assistant
    laying out new blocks need not invent ids, and a block is a clip to generate unless
    it holds a finished video."""
    taken = {item.get("id") for item in raw
             if isinstance(item, dict) and isinstance(item.get("id"), str)}
    out: list[Any] = []
    for item in raw:
        if isinstance(item, dict) and (item.get("id") is None or item.get("kind") is None):
            item = dict(item)
            if item.get("id") is None:
                # Random, so a new block never takes up the clips of one taken off before.
                new = f"b{secrets.token_hex(3)}"
                while new in taken:
                    new = f"b{secrets.token_hex(3)}"
                item["id"] = new
                taken.add(new)
            if item.get("kind") is None:
                item["kind"] = "video" if item.get("media") else "gen"
        out.append(item)
    return out


def blocks_from(raw: Any) -> list[Block]:
    if not isinstance(raw, list):
        raise SceneError("`blocks` is a list of blocks")
    if len(raw) > MAX_BLOCKS:
        raise SceneError(f"a scene takes up to {MAX_BLOCKS} blocks")
    raw = _with_defaults(raw)
    try:
        blocks = [Block.model_validate(item) for item in raw]
    except ValidationError as exc:
        raise SceneError(f"a block is not right: {exc.errors()[0].get('msg')} at "
                         f"{'.'.join(str(x) for x in exc.errors()[0].get('loc', ()))}") from None
    ids = [b.id for b in blocks]
    if len(set(ids)) != len(ids):
        raise SceneError("two blocks have the same id")
    return blocks


def replace_blocks(scene: Scene, blocks: list[Block], pkg: ModelPackage, *,
                   version: int | None, by_user: bool) -> list[str]:
    """Put `blocks` in place of the scene's. Takes stay with their block ids."""
    if version is not None and version != scene.version:
        raise Outdated(f"the scene changed (version {scene.version}, not {version}): "
                       "read it again")
    for b in blocks:
        if scene.running.get(b.id) and b.kind != "gen":
            raise SceneError(f"block {b.id} is being generated: it cannot become a video")
    said = normalize(blocks, pkg.timeline)  # type: ignore[arg-type]
    if [b.model_dump() for b in blocks] == [b.model_dump() for b in scene.blocks]:
        return said  # nothing changed: the version stays
    scene.blocks = blocks
    keep = {b.id for b in blocks}
    scene.queue = [bid for bid in scene.queue if bid in keep]
    scene.errors = {k: v for k, v in scene.errors.items() if k in keep}
    bump(scene, by_user=by_user)
    return said


def bump(scene: Scene, *, by_user: bool) -> None:
    scene.version += 1
    if by_user:
        scene.user_version = scene.version
