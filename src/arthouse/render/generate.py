"""One generation, end to end: fill the slots, submit, wait, download, save.

A generation is split in two steps so a slow render never has to fit inside one
tool call: `start` submits and returns immediately-resumable state; `finish` waits
up to a budget and can be called again. State is a JSON sidecar per generation, so
a generation survives a server restart and can be re-rendered later from its inputs.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import random
import secrets
import time
from pathlib import Path
from collections.abc import Awaitable, Callable, Sequence
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from arthouse import files
from arthouse.modelpkg import ModelPackage, PackageError
from arthouse.render import library, pnginfo, runinfo, slots, technique
from arthouse.render.client import (
    ComfyClient,
    ComfyExecutionFailed,
    ComfyLost,
    ComfyTimeout,
    images_of,
)

OPERATION = "generate"
#: The `operation` of a pose the user made on a mannequin (`edit_pose`, `arthouse.poses`).
POSE = "pose"
logger = logging.getLogger(__name__)


class RenderInputError(ValueError):
    """The caller asked for something the active model package does not allow."""


class Generation(BaseModel):
    id: str
    model: str
    operation: str = OPERATION
    status: str  # "running" | "done" | "failed"
    prompt_id: str
    prompt: str
    negative_prompt: str | None = None
    #: The model-agnostic scene sheet this prompt was written from, kept so a later
    #: "same scene, different angle" can start from intent rather than from tags.
    scene: str | None = None
    seed: int
    size: str
    width: int
    height: int
    params: dict[str, Any] = Field(default_factory=dict)
    images: list[str] = Field(default_factory=list)  # absolute paths
    #: Steps, cfg, sampler and scheduler the workflow ran with, read from its graph.
    sampler: dict[str, Any] | None = None
    #: What the graph sent to ComfyUI ran with: its model files, LoRAs and samplers (see
    #: `runinfo.read_run`). None for a generation ComfyUI did not make, and for one made
    #: before it was recorded.
    run: dict[str, Any] | None = None
    #: How it was made, as Civitai names it (see `technique`). None when nothing says so:
    #: a file ComfyUI did not make, and one made before it was recorded.
    technique: str | None = None
    #: Text written into the image's `parameters` chunk: the settings, and the Civitai
    #: resources the render used. None when the render's sampler is not known.
    parameters: str | None = None
    #: For a video: what it was made with, its own run and the videos it was made from
    #: together (see `videotag`). None when nothing of that is known.
    made_with: dict[str, Any] | None = None
    #: The files ComfyUI saved, as /history named them ({filename, subfolder, type}),
    #: one for each of `images`.
    outputs: list[dict[str, str]] = Field(default_factory=list)
    #: For an operation on an earlier image: that image's generation, how much of it
    #: the sampler redid, and (inpaint) a copy of the mask that was used.
    source_id: str | None = None
    strength: float | None = None
    mask: str | None = None
    #: For `expand`: the sides that grew.
    sides: list[str] | None = None
    #: For `instruct`: what the image was told to change. `prompt` stays a description.
    instruction: str | None = None
    #: For `instruct`: the earlier image's params that the package's instruct params
    #: replaced for this run (a cfg made for the edit file). A later change of this
    #: image takes them back.
    replaced_params: dict[str, Any] | None = None
    #: For `instruct`: the pose (its generation) the person was given.
    pose: str | None = None
    #: For `inpaint` with `area`: the part that was found instead of painted, which
    #: detector found it, and how many separate regions it found.
    area: dict[str, Any] | None = None
    #: The earlier image this one was made to follow: {kind, generation_id, strength}.
    #: A list of two when it followed two at once.
    control: dict[str, Any] | list[dict[str, Any]] | None = None
    #: The versions of one prompt made in one call (`count`), this one among them, in order.
    versions: list[str] | None = None
    #: The elements a `render` put in from its prompt's @Name mentions (as mentioned).
    elements: list[str] | None = None
    #: The prompt as the model read it, when arthouse wrote part of it (the names and the
    #: pictures of the elements): `prompt` then stays as the caller wrote it, to send again.
    prompt_sent: str | None = None
    #: The elements' pictures a workflow followed, in order: [{name, id, file,
    #: from_generation}].
    references: list[dict[str, Any]] | None = None
    #: The LoRAs each of those elements has for this model: [{name, kind, loras}], so that
    #: a recipe taken from the image leaves a character's with the character.
    brought: list[dict[str, Any]] | None = None
    #: For a workflow run by `run_workflow`: its name within the package, the ComfyUI
    #: that took it (a later `connect` must not move the wait elsewhere), when it
    #: finished, and what the caller was told along the way.
    workflow: str | None = None
    comfyui_url: str | None = None
    finished_at: float | None = None
    #: Seconds ComfyUI worked on it, by its own record: not the wait in the queue, nor
    #: the time until someone collected it. None when it did not say.
    run_seconds: float | None = None
    notes: list[str] = Field(default_factory=list)
    #: For a video: its length and frame rate, and the contact sheet made from it (the
    #: picture a caller is shown in place of the video). `images` holds the video file.
    duration_seconds: float | None = None
    fps: float | None = None
    sheet: str | None = None
    #: For an audio of someone speaking: the words it says.
    transcript: str | None = None
    error: str | None = None
    created_at: float = Field(default_factory=time.time)


#: The files a workflow makes, by extension, with the type each is served as. What is
#: neither a video nor an audio is an image.
VIDEO_TYPES = {".mp4": "video/mp4", ".webm": "video/webm"}
#: What ComfyUI's own nodes save an audio as.
AUDIO_TYPES = {".flac": "audio/flac", ".mp3": "audio/mpeg", ".opus": "audio/ogg"}


def kind_of_file(name: str) -> str:
    """"image", "video" or "audio", by the file's extension."""
    suffix = Path(name).suffix.lower()
    return "video" if suffix in VIDEO_TYPES else "audio" if suffix in AUDIO_TYPES else "image"


def kind_of(gen: Generation) -> str:
    """"image", "video" or "audio": what the file of a finished generation is."""
    return kind_of_file(gen.images[0]) if gen.images else "image"


def read_prompt(gen: Generation) -> str:
    """The prompt the model read: what was sent, where it is not the caller's."""
    return (gen.prompt if gen.prompt_sent is None else gen.prompt_sent).strip()


def random_seed() -> int:
    """A fresh seed in the classic 32-bit range: below every common seed widget's max
    (some cap far under 2**63) and still ~4.3 billion values."""
    return random.randint(0, 2**32 - 1)


def new_generation_id() -> str:
    """Sortable by creation time, unique enough for one machine."""
    return f"{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(2)}"


def build_graph(pkg: ModelPackage, *, prompt: str, negative_prompt: str | None = None,
                seed: int, size: str | None = None,
                params: dict[str, Any] | None = None,
                swap: dict[str, str] | None = None) -> tuple[dict, dict[str, Any]]:
    """A ready-to-submit copy of the package's `generate` workflow with every slot filled.

    Returns (graph, resolved) where `resolved` records what was actually used: the size
    name, width/height and the full param set including defaults. `swap` names, by
    LoRA, the file the graph loads in its place (a renumbered copy, see
    `arthouse.lora_layout`); `resolved` keeps the names the caller gave."""
    op = pkg.operation(OPERATION)
    if not prompt or not prompt.strip():
        raise RenderInputError("prompt is empty")
    if negative_prompt and not pkg.negative:
        raise RenderInputError(f"model '{pkg.name}' does not take a negative prompt")

    size_name = size or next(iter(op.sizes))
    if size_name not in op.sizes:
        raise RenderInputError(f"unknown size '{size_name}'. Allowed: {', '.join(op.sizes)}")
    width, height = op.sizes[size_name]

    stacks = {entry.param: entry for entry in pkg.library.values() if entry.insert is not None}
    given = params or {}
    unknown = sorted(set(given) - set(op.params) - set(stacks))
    if unknown:
        allowed = ", ".join(sorted(set(op.params) | set(stacks))) or "none"
        raise RenderInputError(f"unknown param(s): {', '.join(unknown)}. Allowed: {allowed}")
    resolved_params: dict[str, Any] = {}
    for name, spec in op.params.items():
        try:
            resolved_params[name] = spec.coerce(given[name]) if name in given else spec.default
        except ValueError as exc:
            raise RenderInputError(f"param '{name}': {exc}") from None
    resolved_stacks: dict[str, list[dict[str, Any]]] = {}
    for name, entry in stacks.items():
        try:
            resolved_stacks[name] = library.parse_stack(
                given.get(name), strength_default=entry.strength_default)
        except ValueError as exc:
            raise RenderInputError(f"param '{name}': {exc}") from None

    graph = pkg.graph(OPERATION)
    values: dict[str, Any] = {"positive": prompt, "seed": int(seed), "width": width, "height": height}
    if pkg.negative:
        values["negative"] = negative_prompt or ""
    try:
        for name, value in values.items():
            slots.apply(graph, slots.resolve(graph, name, op.slots[name]), value)
        found = {}
        for name, value in resolved_params.items():
            where = slots.resolve(graph, f"params.{name}", op.params[name].slot)
            slots.apply(graph, where, value)
            found[name] = (where, value)
        for name, items in resolved_stacks.items():
            library.apply_stack(graph, stacks[name].insert,
                                [{**item, "name": (swap or {}).get(item["name"], item["name"])}
                                 for item in items])
        library.apply_loaders(graph, found, [e for e in pkg.library.values() if e.loaders])
    except slots.SlotError as exc:  # unreachable for a loaded package; kept as a guard
        raise PackageError(str(exc)) from None
    return graph, {"size": size_name, "width": width, "height": height,
                   "params": {**resolved_params, **resolved_stacks}}


def _sidecar(generations_dir: Path, generation_id: str) -> Path:
    return generations_dir / f"{generation_id}.json"


def save_generation(generations_dir: Path, gen: Generation) -> None:
    files.write_text(_sidecar(generations_dir, gen.id), gen.model_dump_json(indent=2))


def forget_generation(generations_dir: Path, generation_id: str) -> None:
    _sidecar(generations_dir, generation_id).unlink(missing_ok=True)


def list_generations(generations_dir: Path, *, query: str | None = None,
                     limit: int = 20) -> tuple[list[dict[str, Any]], int]:
    """Recent generations, newest first, without the prompt body.

    `query` matches the id, scene, status, model, size and param values. The prompt
    is searched so a caller can find an image, and is not returned. Returns
    (page, total_matches).
    """
    if not generations_dir.is_dir():
        return [], 0
    words = [word.casefold() for word in (query or "").split() if word]
    found: list[Generation] = []
    for path in generations_dir.glob("*.json"):
        try:
            gen = load_generation(generations_dir, path.stem)
        except (OSError, json.JSONDecodeError, ValidationError):
            continue
        if gen is None:
            continue
        if words and not all(word in _searchable(gen) for word in words):
            continue
        found.append(gen)
    found.sort(key=lambda gen: (gen.created_at, gen.id), reverse=True)
    page = [
        {
            "generation_id": gen.id,
            "operation": gen.operation,
            "status": gen.status,
            "created_at": gen.created_at,
            "seed": gen.seed,
            "model": gen.model,
            "size": gen.size,
            "width": gen.width,
            "height": gen.height,
            "params": gen.params,
            "scene": _first_line(gen.scene),
            **({"duration_seconds": gen.duration_seconds}
               if gen.duration_seconds is not None else {}),
            **({"fps": gen.fps} if gen.fps is not None else {}),
            f"{kind_of(gen)}_path": gen.images[0] if gen.images else None,
        }
        for gen in found[:limit]
    ]
    return page, len(found)


def _searchable(gen: Generation) -> str:
    parts = [gen.id, gen.status, gen.model, gen.size, gen.scene or "", gen.prompt,
             gen.negative_prompt or ""]
    parts.extend(str(value) for value in gen.params.values())
    return "\n".join(parts).casefold()


def _first_line(text: str | None) -> str | None:
    for line in (text or "").splitlines():
        stripped = line.strip()
        if stripped:
            return stripped[:160]
    return None


def load_generation(generations_dir: Path, generation_id: str) -> Generation | None:
    # The id is caller-supplied: accept only the shape we generate, never a path.
    if not generation_id or any(c in generation_id for c in "/\\.:"):
        return None
    path = _sidecar(generations_dir, generation_id)
    if not path.is_file():
        return None
    try:
        text = files.read_text(path)
    except FileNotFoundError:  # taken out since
        return None
    return Generation.model_validate(json.loads(text))


async def start(client: ComfyClient, pkg: ModelPackage, generations_dir: Path, *, prompt: str,
                negative_prompt: str | None = None, seed: int | None = None,
                size: str | None = None, params: dict[str, Any] | None = None,
                scene: str | None = None, operation: str = OPERATION,
                edit: Callable[[dict], None] | None = None,
                record: dict[str, Any] | None = None,
                swap: dict[str, str] | None = None) -> Generation:
    """Submit a generation to ComfyUI and persist it as "running".

    `edit` changes the filled graph before it is sent, for an operation built on the
    `generate` workflow (see `render.edit`); `record` then holds what the generation
    stores in place of the workflow's own values: `size`, `width`, `height`,
    `source_id`, `strength`, `control`, and a `technique` other than the operation's
    own. `swap` is passed to `build_graph`."""
    used_seed = random_seed() if seed is None else int(seed)
    graph, resolved = build_graph(pkg, prompt=prompt, negative_prompt=negative_prompt,
                                  seed=used_seed, size=size, params=params, swap=swap)
    if edit is not None:
        edit(graph)
    record = dict(record or {})
    made_by = record.pop("technique") if "technique" in record else technique.of_image(
        pkg, operation, record.get("control"))
    resolved = {**resolved, **{key: record.pop(key) for key in ("size", "width", "height")
                               if key in record}}
    # The UI workflow describes the graph as the package ships it, not an edited one.
    ui_workflow = pkg.ui_workflows.get(OPERATION) if edit is None else None
    prompt_id = await client.submit(
        graph, extra_pnginfo={"workflow": ui_workflow} if ui_workflow else None)
    gen = Generation(
        id=new_generation_id(), model=pkg.name, operation=operation, status="running",
        prompt_id=prompt_id,
        prompt=prompt, negative_prompt=(negative_prompt or "") if pkg.negative else None,
        scene=(scene or "").strip() or None,
        seed=used_seed, size=resolved["size"], width=resolved["width"],
        height=resolved["height"], params=resolved["params"],
        sampler=pnginfo.sampler_of(graph), run=runinfo.read_run(graph, swap),
        technique=made_by, comfyui_url=client.base_url, **record)
    save_generation(generations_dir, gen)
    return gen


async def start_graph(client: ComfyClient, generations_dir: Path, graph: dict, *,
                      source: Generation, operation: str, **record: Any) -> Generation:
    """Submit a graph that works on `source` without the image model (a cut-out) and
    persist it as "running". The new generation is the same picture: it keeps the
    source's model, prompt, seed and size, and no params or sampler of its own, unless
    `record` says otherwise (an upscale: a new size, and the source's params)."""
    prompt_id = await client.submit(graph)
    fields = {"size": source.size, "width": source.width, "height": source.height,
              "prompt": source.prompt, "negative_prompt": source.negative_prompt, **record}
    gen = Generation(
        id=new_generation_id(), model=source.model, operation=operation, status="running",
        prompt_id=prompt_id, scene=source.scene, seed=source.seed, source_id=source.id,
        run=runinfo.read_run(graph), comfyui_url=client.base_url, **fields)
    save_generation(generations_dir, gen)
    return gen


#: Tries to replace a file that another program holds open (Windows refuses it then).
REPLACE_TRIES = 3


def rewrite_output(output_dirs: Sequence[Path], ref: dict, data: bytes, *,
                   original: bytes | None = None) -> bool:
    """Put `data` in place of the file ComfyUI saved for `ref`, in one step.

    Only a file ComfyUI reported as an output, inside one of `output_dirs`, and only
    when the file there is that image: the same PNG as `data` apart from its
    `parameters` text, or, with `original` (a video as ComfyUI gave it), the very same
    bytes. A folder that only looks like ComfyUI's (Docker, WSL, another
    ComfyUI) holds another file or none, and is left alone. A failure is logged and the
    file stays as it was. True when the file was rewritten."""
    if ref.get("type", "output") != "output" or not ref.get("filename"):
        return False
    for output_dir in output_dirs:
        try:
            root = output_dir.resolve()
            target = (root / (ref.get("subfolder") or "") / ref["filename"]).resolve()
            if not target.is_relative_to(root) or not target.is_file():
                continue
            current = target.read_bytes()
        except OSError:
            continue
        same = pnginfo.same_image(current, data) if original is None else current == original
        if not same:
            continue
        return current == data or _replace(target, data)
    return False


def _replace(target: Path, data: bytes) -> bool:
    """Write `data` in place of `target` in one step, trying again for a moment while
    another program holds the file. A failure is logged; False then."""
    part = target.with_name(f".{target.name}.{secrets.token_hex(4)}.part")
    try:
        part.write_bytes(data)
        return replace_file(part, target)
    except OSError as exc:
        logger.warning("could not add the metadata to %s: %s", target.name, exc)
    finally:
        part.unlink(missing_ok=True)
    return False


def replace_file(part: Path, target: Path) -> bool:
    """Move `part` over `target`, trying again for a moment while another program holds
    it. A failure is logged; False then."""
    for attempt in range(REPLACE_TRIES):
        try:
            os.replace(part, target)
            return True
        except OSError as exc:
            if not isinstance(exc, PermissionError) or attempt == REPLACE_TRIES - 1:
                logger.warning("could not replace %s: %s", target.name, exc)
                return False
            time.sleep(0.2)
    return False


def retag(gen: Generation, text: str, output_dirs: Sequence[Path] = ()) -> bool:
    """Write `text` as the `parameters` of a finished generation's images: arthouse's
    copies, and ComfyUI's files in `output_dirs` that are still the same images. For a
    text that could only be made after the render was saved (a file Civitai was still
    being asked about). Blocking: run it off the event loop. Saves nothing: the caller
    stores `gen` with the new text. True when every copy of arthouse's that is a PNG
    has the text."""
    complete = True
    for index, path in enumerate(gen.images):
        target = Path(path)
        try:
            data = target.read_bytes()
        except OSError:
            complete = False
            continue
        tagged = pnginfo.embed(data, text)
        if tagged is data or tagged == data:
            continue     # not a PNG, or already has it
        if index < len(gen.outputs):
            rewrite_output(output_dirs, gen.outputs[index], tagged)
        complete = _replace(target, tagged) and complete
    return complete


_NO_IMAGE = (
    "ComfyUI finished but reported no image. Either it reused a cached result (same prompt, "
    "seed and params as the previous run — change one of them), or the workflow's output node "
    "does not report its images to /history (use a SaveImage node as the output).")


async def finish(client: ComfyClient, gen: Generation, generations_dir: Path, images_dir: Path,
                 *, timeout: float, poll: float = 1.0,
                 pkg: ModelPackage | None = None,
                 civitai_version: pnginfo.VersionLookup | None = None,
                 settle: Callable[[Generation], Awaitable[None]] | None = None,
                 output_dirs: Sequence[Path] = (),
                 after: Callable[[Generation], None] | None = None) -> Generation:
    """Wait up to `timeout` seconds for a running generation and collect its images.

    Returns the generation unchanged (still "running") if the budget runs out — call again
    to keep waiting. A finished or failed generation is returned as-is, and one ComfyUI
    no longer knows is marked as failed.

    With `pkg` and `civitai_version` (which Civitai model version a (folder, file) is),
    the PNG files get a `parameters` text naming the resources the render used: the copy
    saved here, and ComfyUI's own file when it is found in one of `output_dirs`. `settle`
    is awaited once the images exist, before that text is made: a last chance for
    lookups still running to finish. `after` is called once the finished generation is
    saved."""
    if gen.status != "running":
        return gen
    try:
        # An older record does not say which ComfyUI it was sent to: this one may never
        # have known it.
        entry = await client.wait(gen.prompt_id, timeout=timeout, poll=poll,
                                  detect_lost=bool(gen.comfyui_url))
    except ComfyTimeout:
        return gen
    except (ComfyExecutionFailed, ComfyLost) as exc:
        gen.status, gen.error = "failed", str(exc)
        save_generation(generations_dir, gen)
        return gen

    refs = images_of(entry)
    if not refs:
        gen.status, gen.error = "failed", _NO_IMAGE
        save_generation(generations_dir, gen)
        return gen

    if pkg is not None and civitai_version is not None:
        if settle is not None:
            await settle(gen)
        gen.parameters = pnginfo.parameters_text(
            pkg, gen.sampler, prompt=gen.prompt, negative_prompt=gen.negative_prompt,
            seed=gen.seed, width=gen.width, height=gen.height, params=gen.params,
            lookup=civitai_version, technique=gen.technique)
    images_dir.mkdir(parents=True, exist_ok=True)
    for index, ref in enumerate(refs):
        data = await client.download(ref)
        gen.outputs.append({key: ref[key] for key in ("filename", "subfolder", "type")
                            if key in ref})
        if gen.parameters:
            tagged = pnginfo.embed(data, gen.parameters)
            if tagged is not data and output_dirs:
                await asyncio.to_thread(rewrite_output, output_dirs, ref, tagged)
            data = tagged
        suffix = Path(ref["filename"]).suffix.lower() or ".png"
        name = f"{gen.id}{suffix}" if index == 0 else f"{gen.id}_{index}{suffix}"
        target = images_dir / name
        target.write_bytes(data)
        gen.images.append(str(target))
    gen.status = "done"
    save_generation(generations_dir, gen)
    if after is not None:
        try:
            after(gen)
        except Exception:     # the render is saved: what comes after must not undo that
            logger.exception("after %s finished", gen.id)
    return gen
