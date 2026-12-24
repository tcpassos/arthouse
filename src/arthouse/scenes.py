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
from typing import Any, Literal, NamedTuple

from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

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


#: The most characters of a block's line of speech.
SPEECH_MAX = 300


class Speech(BaseModel):
    """What a character says in a block: the words, in their own language."""
    model_config = ConfigDict(extra="forbid")
    #: An element's id; the line is said in the voice kept there.
    who: str = Field(pattern=r"^[A-Za-z0-9_-]{1,80}$")
    text: str = Field(max_length=SPEECH_MAX)

    @field_validator("text", mode="before")
    @classmethod
    def _plain(cls, value: Any) -> Any:
        # < and > are the prompt's own marks (<d>).
        return " ".join(re.sub(r"[<>]", " ", value).split()) if isinstance(value, str) else value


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
    #: The seed it is made with (None: a new one each time), its pace when not the
    #: scene's (an operation's `motion` value), and how closely it ends on its end
    #: image (an operation's `end` value: exact, or similar).
    seed: int | None = Field(default=None, ge=0, le=2**32 - 1)
    motion: str | None = None
    end_match: Literal["exact", "similar"] = "exact"
    #: What the block's start picture shows, when it is still to be made from the
    #: elements (arthouse.elements mentions, e.g. "@Mira opens the door"): a pending keyframe.
    start_plan: str | None = Field(default=None, max_length=PROMPT_MAX)
    #: The start pictures made from the plan, oldest first (the one in use is `start`).
    keyframes: list[Keyframe] = Field(default_factory=list)
    #: Who is in the block, as the editor shows it: element ids, each with the
    #: variant (look) it wears or None. They go in the start picture with the text.
    who: list[Who] = Field(default_factory=list)
    #: "elements": the block starts on a picture made from its own text (`prompt`),
    #: `who` and the scene's style, as the editor's "Generate image" asks (no
    #: start_plan). Read as "cast" too, its name before.
    picture: Literal["elements"] | None = None
    #: The line someone in the block (`who`) says. Its audio is made in their voice
    #: (Scene.lines) and the clip around it.
    speech: Speech | None = None

    @field_validator("speech", mode="after")
    @classmethod
    def _no_words(cls, value: Speech | None) -> Speech | None:
        return value if value is not None and re.search(r"[^\W_]", value.text) else None

    @field_validator("picture", mode="before")
    @classmethod
    def _old_picture(cls, value: Any) -> Any:
        return old_picture(value)


class Who(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,80}$")
    variant: str | None = Field(default=None, max_length=80)
    #: A place that goes in by its words alone ("free framing"): its picture is not
    #: followed, so the block's text can move the camera. Read on places only.
    words: bool = False


class Keyframe(BaseModel):
    model_config = ConfigDict(extra="forbid")
    #: The picture made, the text it was made from, the image package, and each element
    #: entry used: {"id", "variant", "hash"} (arthouse.elements.used_hash).
    generation_id: str
    text: str = ""
    package: str | None = None
    used: list[dict[str, Any]] = Field(default_factory=list)
    #: Why the place went in by its words though it has a picture, when the user did
    #: not choose so: "shape", "control", "model" or "pair" (arthouse.elements_server).
    place_words: str | None = None
    created_at: float = Field(default_factory=time.time)


Block.model_rebuild()


def with_words(prompt: str, words: str, before: str | None = None) -> str:
    """The prompt with `words` at the end of its description: before the field `before`
    (Timeline.words_before) when the prompt has it, else at the end."""
    at = prompt.find(before) if before else -1
    text, fields = (prompt, "") if at < 0 else (prompt[:at], "\n\n" + prompt[at:])
    text = text.rstrip().rstrip(".")
    return (f"{text}. {words}" if text else words) + fields


def picture_text(block: Block) -> str:
    """What the block's start picture shows: its start_plan (written by the
    assistant), else its own text when the editor asked for a picture from it."""
    if block.start_plan and block.start_plan.strip():
        return block.start_plan.strip()
    if block.picture == "elements":
        return block.prompt.strip()
    return ""


def wants_picture(block: Block) -> bool:
    """Whether the block starts on a picture still to be made from the elements (when it
    has no `start`), text or not."""
    return bool(block.start_plan and block.start_plan.strip()) or block.picture == "elements"


class Line(BaseModel):
    """The audio of a line of speech, and what it was made from (`line_key`)."""
    model_config = ConfigDict(extra="forbid")
    generation_id: str
    key: str
    seconds: float


class Speaker(NamedTuple):
    """Who may say a line: their name, and what their voice is (elements.voice_mark;
    None when they have none)."""
    name: str
    voice: str | None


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
    #: The workflow that made it, and the frames of its start it blended over the clip
    #: before (None: as the scene's plan says).
    workflow: str | None = None
    blend: int | None = None
    #: Where the clip starts in what the workflow made (a continuation returns the
    #: video it continued and the new part), in frames: the joined video reads the
    #: workflow's own file from there, so its sound is encoded once.
    first_frame: int = 0
    created_at: float = Field(default_factory=time.time)


class Scene(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    version: int = 1
    model: str
    title: str = ""
    style: str = Field(default="", max_length=PROMPT_MAX)
    size: int | float | None = None
    #: The pace of the blocks that set none, and the LoRAs every block is made with
    #: (as run_workflow takes them: {name, strength, low?}).
    motion: str | None = None
    loras: list[dict[str, Any]] = Field(default_factory=list)
    #: The elements the scene uses (arthouse.elements ids), the image package its
    #: keyframes are made with, and its shape ("16:9", "9:16", "1:1"). Scenes written
    #: before the elements had this name keep them as `cast`.
    elements: list[str] = Field(default_factory=list,
                                validation_alias=AliasChoices("elements", "cast"))

    @model_validator(mode="before")
    @classmethod
    def _one_name(cls, value: Any) -> Any:
        # A file with both names (edited by hand): the new one is kept.
        if isinstance(value, dict) and "cast" in value and "elements" in value:
            value = {k: v for k, v in value.items() if k != "cast"}
        return value
    image_model: str | None = None
    #: The image model file of its pictures, when the user chose one (else
    #: elements_server.scene_file finds it from its characters each time).
    image_file: str | None = None
    aspect: str | None = None
    blocks: list[Block] = Field(default_factory=list)
    #: Every take of a block, oldest first, and the one chosen (an index), by block id.
    takes: dict[str, list[Take]] = Field(default_factory=dict)
    picks: dict[str, int] = Field(default_factory=dict)
    #: The audios of a block's lines, oldest first, by block id. The one in use is the
    #: newest made from what the block says now (`current_line`).
    lines: dict[str, list[Line]] = Field(default_factory=dict)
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
    #: What the join that failed was made from: it is not tried again by itself.
    join_error_key: str | None = None
    #: The video the editor last started improving (arthouse.finishing), so it can
    #: still be shown and stopped after the scene changes.
    final_source: str | None = None
    #: The quality the person chose for the scene's video in the editor
    #: ({"sharper", "smoother"}, see arthouse.finishing), and whether the video is
    #: improved so by itself once the blocks are generated and joined (set by Generate).
    quality: dict[str, bool] = Field(default_factory=dict)
    improve_after: bool = False
    #: The finished video the chat was last told about (by the editor, see
    #: scene_server.view's `tell`), and whether a run started since (generate, join or
    #: improve) whose video the chat is still to be told about.
    told: str | None = None
    tell_armed: bool = False
    #: The version the assistant last read, and the last version the page wrote.
    agent_seen: int = 0
    user_version: int = 0
    #: Which showing of the editor is the live one: it goes up each time a tool shows
    #: the editor again (show_scene), and an editor shown before stops being editable.
    page_epoch: int = 0
    created_at: float = Field(default_factory=time.time)

    @model_validator(mode="before")
    @classmethod
    def _older(cls, data: Any) -> Any:
        """A scene saved up to 0.22 carries an `approval`, which nothing reads now."""
        if isinstance(data, dict) and "approval" in data:
            data = {k: v for k, v in data.items() if k != "approval"}
        return data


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


def recent(data_dir: Path, limit: int = 3) -> list[Scene]:
    """The scenes changed last, newest first; one that cannot be read is skipped."""
    folder = data_dir / FOLDER
    if not folder.is_dir():
        return []
    def changed(path: Path) -> float:
        try:
            return path.stat().st_mtime
        except OSError:  # removed meanwhile
            return 0.0
    paths = sorted(folder.glob("*.json"), key=changed, reverse=True)
    found: list[Scene] = []
    for path in paths:
        try:
            found.append(Scene.model_validate_json(path.read_text(encoding="utf-8")))
        except (ValidationError, ValueError, OSError):
            continue
        if len(found) >= limit:
            break
    return found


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
            if i > 0 and b.joined and not b.start and wants_picture(b):
                b.joined = False
                said.append(f"block {i + 1} starts from a new picture, so the seam before "
                            "it was cut")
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
            b.start = b.end = b.start_plan = b.picture = b.speech = None
            b.keyframes = []
            b.who = []
            b.seed = b.motion = None
            b.end_match = "exact"
            b.cut_in = max(0.0, b.cut_in)
            if b.cut_out is not None and b.cut_out <= b.cut_in:
                raise SceneError(f"block {i + 1}: cut_out must come after cut_in")
    return said


def _starts_at_image(block: Block) -> bool:
    return block.kind == "video" or bool(block.start) or wants_picture(block)


def _sig(*parts: Any) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]


#: How many of a block's lines are kept, one per text and voice.
LINES_KEPT = 3


def line_key(speech: Speech, voice: str) -> str:
    """What a line's audio is made from."""
    return _sig("line", speech.who, voice, speech.text)


def current_line(scene: Scene, block_id: str, key: str) -> Line | None:
    """The newest audio made from what the block says now."""
    return next((x for x in reversed(scene.lines.get(block_id) or []) if x.key == key), None)


def keep_line(scene: Scene, block_id: str, line: Line) -> None:
    """Put a new audio in use for the block. Of the ones it had, the last few made from
    something else stay: going back to an earlier text finds its audio, and its clip."""
    others = [x for x in scene.lines.get(block_id) or [] if x.key != line.key]
    scene.lines[block_id] = [*others[-(LINES_KEPT - 1):], line]


def line_param(op_spec: Any) -> tuple[str, Any] | None:
    """The input an operation takes a line of speech in: (name, its spec)."""
    return next(((name, spec) for name, spec in (op_spec.params if op_spec else {}).items()
                 if spec.type == "audio" and spec.quoted_in), None)


def _speech_plan(scene: Scene, b: Block, op_spec: Any, tl: Timeline,
                 voices: dict[str, Speaker]) -> tuple[dict[str, Any] | None, str | None]:
    """The line of a block that has one: what its audio is made from (`key`) and the one
    in use (`line`), or why it cannot be said."""
    assert b.speech is not None
    speaker = voices.get(b.speech.who)
    if not tl.speech:
        return None, "this model takes no line of speech"
    if line_param(op_spec) is None:
        return None, "this kind of block takes no line of speech"
    if speaker is None:
        return None, "who says its line is no longer in the elements"
    if speaker.voice is None:
        return None, f"{speaker.name} has no voice yet: give them one in the elements"
    if all(w.id != b.speech.who for w in b.who):
        return None, f"{speaker.name} says its line and is not in the block (`who`)"
    if "<d>" in b.prompt:
        return None, "its text has a line in <d> and it has a `speech` too: keep one"
    key = line_key(b.speech, speaker.voice)
    return {"key": key, "line": current_line(scene, b.id, key)}, None


def plans(scene: Scene, pkg: ModelPackage, media_seconds: dict[str, float] | None = None,
          voices: dict[str, Speaker] | None = None) -> list[dict[str, Any]]:
    """For each block: how it is made, its limits, its signature and its state.

    A plan has `op` (the workflow name within the package, None for a video block),
    `start` ("image", "continue", "text"), `end` ("own", "next_image", "next_video",
    "free"), `min_seconds`, `max_seconds`, `seconds` (what it lasts in the scene),
    `trim_before` (frames the block before loses where this one blends over it), `sig`,
    `state` and `warnings`. A block that cannot be made has `problem`. One with a line of
    speech has `speech`: the `param` it goes in, its `key` and its audio (`line`, None while
    it is still to be made). `voices`: who may say one, by element id."""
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
        # A start picture still to make from the elements: planned as if it were there, and
        # not generated until it is (state "needs_keyframe").
        pending = wants_picture(b) and start != "image"
        if pending and start == "continue":
            pending = False
            warnings.append("continues the block before, so its start picture is not made: "
                            "cut the seam to start it from a new picture")
        if pending:
            start = "image"
        if b.end and tl.end_frame:
            end, end_ref = "own", b.end
        elif nxt is not None and tl.end_frame and nxt.kind == "gen" and nxt.start:
            end, end_ref = "next_image", nxt.start
        elif nxt is not None and tl.end_frame and nxt.kind == "video":
            end, end_ref = "next_video", f"{nxt.media}@{nxt.cut_in}"
        else:
            end, end_ref = "free", None
        start_ref: Any = ("plan", picture_text(b)) if pending else b.start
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
        if op in tl.op_max_seconds:
            hi = min(hi, tl.op_max_seconds[op])
        speech = None
        if b.speech is not None and op_spec is not None:
            speech, wrong = _speech_plan(scene, b, op_spec, tl, voices or {})
            problem = problem or wrong
            if speech is not None:
                name, spec = line_param(op_spec)  # type: ignore[misc]
                speech["param"] = name
                if speech["line"] is not None and spec.within is not None:
                    # The clip holds the whole line.
                    needs = speech["needs"] = spec.within.needs(speech["line"].seconds)
                    if needs > hi:
                        problem = problem or (
                            f"its line lasts {speech['line'].seconds:g} s, and one clip holds "
                            f"up to {hi:g} s: split it in two blocks")
                    lo = min(max(lo, float(needs)), hi)
        secs = min(max(b.seconds, lo), hi)
        if secs != b.seconds and not (speech and speech["line"] and b.seconds < lo):
            warnings.append(f"{op} takes {lo:g} to {hi:g} seconds; it will make {secs:g}")
        # A clip of n seconds has n*fps+1 frames; a continuation shows those less
        # the ones it blends over the clip before.
        real = (secs * tl.fps + 1 - trim_before) / tl.fps if trim_before else secs
        if op == tl.ops.loop and op is not None:
            real = secs  # the repeated last frame is already left out
        params = _params(scene, b, op_spec, end, warnings)
        sig = _sig(scene.model, scene.size, scene.style, op, b.prompt.strip(), secs,
                   start, start_ref, end, end_ref)
        signed = {k: v for k, v in params.items() if k != "seed"}
        if signed:
            # Only a block made with any of these values signs them, so the takes of a
            # scene from before they existed stay current. The seed is not signed: a
            # take is matched to it by the seed it was made with (current_take).
            sig = _sig(sig, signed)
        if b.speech is not None:
            # Signed only by a block that says something, as above.
            line = speech["line"] if speech else None
            sig = _sig(sig, "speech", speech["key"] if speech else b.speech.model_dump(),
                       line.generation_id if line else None)
        pace_spec = op_spec.params.get("motion") if op_spec is not None else None
        pace = (str(params.get("motion") or pace_spec.default)
                if pace_spec is not None and (params.get("motion") or pace_spec.default)
                else None)
        out.append({"op": op, "start": start, "end": end, "end_ref": end_ref, "params": params,
                    "pace": pace,
                    "min_seconds": lo, "max_seconds": hi, "seconds": round(real, 3),
                    "trim_before": trim_before, "sig": sig, "warnings": warnings,
                    **({"needs_keyframe": True} if pending else {}),
                    **({"needs_text": True} if pending and not picture_text(b) else {}),
                    **({"speech": speech} if speech else {}),
                    **({"problem": problem} if problem else {})})
    for i, b in enumerate(blocks):
        out[i]["state"] = state(scene, b, out[i])
    return out


def motions(pkg: ModelPackage) -> list[str]:
    """The paces the scene's operations take (their `motion` values), in order."""
    tl = pkg.timeline
    found: list[str] = []
    if tl is None:
        return found
    for name in (tl.ops.image, tl.ops.image_end, tl.ops.loop, tl.ops.continue_, tl.ops.text):
        spec = pkg.workflows()[name].params.get("motion") if name in pkg.workflows() else None
        for value in (spec.allowed or []) if spec else []:
            if str(value) not in found:
                found.append(str(value))
    return found


def runnable_motions(pkg: ModelPackage) -> list[str]:
    """The paces the scene's operations can run as the package is now: a checkpoint
    chosen with use_file that has the speed LoRA merged in has no natural pace."""
    from arthouse.render import workflow as workflow_mod
    tl = pkg.timeline
    ops = [n for n in (tl.ops.image, tl.ops.image_end, tl.ops.loop, tl.ops.continue_,
                       tl.ops.text) if n and n in pkg.workflows()] if tl else []
    return [m for m in motions(pkg)
            if any(workflow_mod.runs_with(pkg, n, "motion", m) for n in ops)]


def _params(scene: Scene, b: Block, op_spec: Any, end: str,
            warnings: list[str]) -> dict[str, Any]:
    """What a block is sent with besides prompt, length, size and images: its pace,
    how it ends, its seed and the scene's LoRAs, where its operation takes them."""
    out: dict[str, Any] = {}
    takes = op_spec.params if op_spec is not None else {}
    motion = b.motion or scene.motion
    if motion:
        spec = takes.get("motion")
        if spec is not None and motion in [str(v) for v in spec.allowed or []]:
            if motion != str(spec.default):
                out["motion"] = motion
        elif spec is None and op_spec is not None and b.motion:
            warnings.append(f"this kind of block has no pace to choose: it runs at its own, "
                            f"not {motion}")
    if b.end_match != "exact" and end in ("next_image", "next_video"):
        warnings.append("ends exactly where the next block starts: a near end would jump "
                        "at the seam")
    elif b.end_match != "exact" and end == "own":
        if "end" in takes:
            out["end"] = b.end_match
        else:
            warnings.append("this kind of block ends exactly on its end image")
    if b.seed is not None and op_spec is not None and "seed" in op_spec.slots:
        out["seed"] = b.seed
    if scene.loras:
        out["loras"] = scene.loras
    return out


def _chosen_ref(scene: Scene, block: Block, plan: dict[str, Any]) -> Any:
    if block.kind == "video":
        return plan["sig"]
    take = current_take(scene, block.id, plan["sig"])
    return take.generation_id if take else None


def fits(scene: Scene, block_id: str, take: Take, sig: str) -> bool:
    """Whether a take was made from what the block is now: its signature, and its seed
    when the block keeps one."""
    if take.sig != sig:
        return False
    block = next((b for b in scene.blocks if b.id == block_id), None)
    return block is None or block.seed is None or take.seed == block.seed


def current_take(scene: Scene, block_id: str, sig: str) -> Take | None:
    """The chosen take when it was made from what the block is now; otherwise the
    newest take that was. None when no take matches."""
    takes = scene.takes.get(block_id) or []
    pick = scene.picks.get(block_id)
    if pick is not None and 0 <= pick < len(takes) and fits(scene, block_id, takes[pick], sig):
        return takes[pick]
    for take in reversed(takes):
        if fits(scene, block_id, take, sig):
            return take
    return None


def state(scene: Scene, block: Block, plan: dict[str, Any]) -> str:
    """ready | running | queued | failed | stale | none | invalid | needs_keyframe."""
    if block.kind == "video":
        return "ready"
    if block.id in scene.running:
        return "running"
    if block.id in scene.queue:
        return "queued"
    if plan.get("needs_keyframe"):
        return "needs_keyframe"
    if plan.get("problem"):
        return "invalid"
    if current_take(scene, block.id, plan["sig"]) is not None:
        return "ready"
    if block.id in scene.errors:
        return "failed"
    return "stale" if scene.takes.get(block.id) else "none"


def to_render(scene: Scene, plan_list: list[dict[str, Any]], *,
              pictures: bool = False) -> list[str]:
    """The blocks that have no take made from what they are now, in order; with
    `pictures`, also those whose start picture is still to make (from their text)."""
    return [b.id for b, p in zip(scene.blocks, plan_list)
            if b.kind == "gen" and (p["state"] in ("none", "stale", "failed") or (
                pictures and p["state"] == "needs_keyframe" and not p.get("needs_text")))]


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


def old_picture(value: Any) -> Any:
    """`Block.picture` as written before the elements had their name."""
    return "elements" if value == "cast" else value


#: Kept from the block as it was, whatever a caller sends: what the server made.
_SERVER_FIELDS = ("keyframes",)


def merged(scene: Scene, raw: Any) -> Any:
    """`raw` blocks with what each left out taken from the scene's block of the same id
    and kind: the editor and the assistant send the fields they know, and a field one
    of them does not show (a block's start_plan, its seed) is not lost. A field sent as
    null is cleared."""
    if not isinstance(raw, list):
        return raw
    old = {b.id: b for b in scene.blocks}
    out: list[Any] = []
    for item in raw:
        if isinstance(item, dict) and "picture" in item:
            # A page opened before the rename still says "cast".
            item = {**item, "picture": old_picture(item["picture"])}
        if isinstance(item, dict) and isinstance(item.get("id"), str) and item["id"] in old:
            before = old[item["id"]]
            kind = item.get("kind") or ("video" if item.get("media") else
                                        "gen" if "prompt" in item or "start" in item
                                        else before.kind)
            if kind == before.kind:
                kept = before.model_dump(exclude={"id"})
                sent = {k: v for k, v in item.items() if k not in _SERVER_FIELDS}
                # Another start picture (or none) put in by hand: the plan of the one
                # made from the elements no longer says what the block starts at.
                # Choosing another of the block's own pictures keeps what it is made from.
                own = {k.generation_id for k in before.keyframes}
                emptied = "start" in sent and sent["start"] is None and before.start in own
                # A caller that changes what the picture is made from means it; one that
                # sends the same plan (or none) with an empty start read the block
                # before its picture came.
                told = ("start_plan" in sent and sent["start_plan"] != before.start_plan) or \
                    ("picture" in sent and sent["picture"] != before.picture)
                if "start" in sent and sent["start"] != before.start and sent["start"] not in own \
                        and (told or not emptied or sent.get("joined")):
                    if "start_plan" not in sent:
                        kept["start_plan"] = None
                    if "picture" not in sent:
                        kept["picture"] = None
                item = {**kept, "kind": kind, **sent}
                # A picture the server made stays while the block still asks for one
                # and is still cut. To take it away, clear start_plan (or picture) too.
                if emptied and not told and not item.get("joined") and (
                            item.get("picture") == "elements"
                            or (item.get("start_plan") or "").strip()):
                    item["start"] = before.start
            else:
                item = {k: v for k, v in item.items() if k not in _SERVER_FIELDS}
        elif isinstance(item, dict):
            item = {k: v for k, v in item.items() if k not in _SERVER_FIELDS}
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
