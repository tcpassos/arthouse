"""The `parameters` text of a video, so Civitai links it to the resources it used.

Civitai reads the same text from a video as from an image (see `pnginfo`): a tag of the
file, `parameters`, beside the `prompt` tag where ComfyUI's SaveVideo writes its graph.
In an mp4 the tag has to be a QuickTime metadata key (ffmpeg's `use_metadata_tags`), as
ComfyUI's are. It is added by copying the streams to a new file: nothing is encoded.

A video is often made from other videos: a clip is continued, cut, joined into a scene,
made larger. So a generation keeps what its video was made with (`Generation.made_with`)
as data, and a video made from others adds theirs together:

    {"prompts": [...], "negative_prompt", "sampler": {steps, sampler_name, ...}, "seed",
     "files": [{"kind", "folder", "name", "strength"?}], "resources": [Civitai's own],
     "technique"?, "engine"?}

Files are kept by name, not by Civitai version: a version learned after a clip was made
is in the scene joined from it later. `resources` holds what an uploaded video's own
text already said. `engine` is what ran it: Civitai knows it from the graph, which a
video that was cut or joined no longer has, and takes the technique only with it.
"""
from __future__ import annotations

import json
import math
import re
import secrets
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from arthouse.render import pnginfo, technique
from arthouse.render.generate import Generation, read_prompt, replace_file

#: What `text` is written into.
SUFFIXES = (".mp4", ".webm")
#: The longest text taken from an uploaded video.
MAX_TEXT = 64 * 1024
#: Tags the container writes for itself.
_OWN_TAGS = {"major_brand", "minor_version", "compatible_brands", "encoder"}

#: The `engine` of what arthouse makes, as Civitai names it.
ENGINE = "ComfyUI"

Made = dict[str, Any]


# --- the file --------------------------------------------------------------------------

def read(path: Path) -> str | None:
    """The `parameters` text of a video; None when it has none or cannot be read."""
    import av

    try:
        with av.open(str(path)) as container:
            tags = {key.lower(): value for key, value in container.metadata.items()}
    except (av.FFmpegError, OSError, UnicodeDecodeError):
        return None
    return tags.get(pnginfo.KEYWORD)


def embed(path: Path, text: str) -> bool:
    """Write `text` into the video at `path`, replacing an earlier one and keeping its
    other tags. The streams are copied as they are. False, with the file as it was, when
    it is not a video this can be written into."""
    import av

    if path.suffix.lower() not in SUFFIXES:
        return False
    part = path.with_name(f".{path.stem}.{secrets.token_hex(4)}.part{path.suffix}")
    options = {"movflags": "use_metadata_tags+faststart"} if path.suffix.lower() == ".mp4" else {}
    try:
        with av.open(str(path)) as source, av.open(str(part), "w", options=options) as out:
            for key, value in source.metadata.items():
                if key.lower() not in _OWN_TAGS | {pnginfo.KEYWORD}:
                    out.metadata[key] = value
            out.metadata[pnginfo.KEYWORD] = text
            streams = {stream.index: out.add_stream_from_template(stream)
                       for stream in source.streams if stream.type in ("video", "audio")}
            if not streams:
                return False
            for packet in source.demux([source.streams[index] for index in streams]):
                if packet.dts is None:  # the empty packet that ends a stream
                    continue
                packet.stream = streams[packet.stream.index]
                out.mux(packet)
        return replace_file(part, path)
    except (av.FFmpegError, OSError, ValueError):
        return False
    finally:
        part.unlink(missing_ok=True)


# --- what a video was made with ----------------------------------------------------------

_FOLDERS = {"model": "diffusion_models", "lora": "loras"}


def _has_settings(made: Made) -> bool:
    return {"steps", "sampler_name"} <= (made.get("sampler") or {}).keys()


def own(gen: Generation) -> Made | None:
    """What `gen`'s own run made its video with. None for a run that read no prompt: it
    worked on a video another run made (an upscale, added frames), and its model is not
    the one the video was made with."""
    if not gen.run or not read_prompt(gen):
        return None
    samplers = gen.run.get("samplers") or []
    sampler = next((s for s in samplers if s.get("steps") and s.get("sampler_name")), {})
    seed = next((s["seed"] for s in samplers if "seed" in s), gen.seed)
    return {"prompts": [read_prompt(gen)],
            "negative_prompt": (gen.negative_prompt or "").strip() or None,
            "sampler": {key: sampler[key] for key in ("steps", "sampler_name", "scheduler", "cfg")
                        if key in sampler},
            "seed": seed, "engine": ENGINE,
            **({"technique": gen.technique} if gen.technique else {}),
            # A run recorded before 23/12/2026 does not say the folder.
            "files": [{"folder": _FOLDERS[entry["kind"]], **entry}
                      for entry in gen.run.get("files") or [] if entry.get("kind") in _FOLDERS]}


def merge(parts: Iterable[Made | None]) -> Made | None:
    """What a video made of `parts` was made with: every prompt, file and resource once,
    in order, the settings of the first part that has them, and the technique of the
    first that has one. None when nothing is known of any part."""
    known = [part for part in parts if part]
    if not known:
        return None
    first = next((part for part in known if _has_settings(part)), known[0])
    made: Made = {"prompts": [], "files": [], "resources": [],
                  **{key: first.get(key) for key in ("negative_prompt", "sampler", "seed")}}
    if first.get("model"):
        made["model"] = first["model"]
    for key in ("technique", "engine"):
        if value := next((part[key] for part in known if part.get(key)), None):
            made[key] = value
    for part in known:
        made["prompts"] += [p for p in part.get("prompts") or [] if p not in made["prompts"]]
        for key, same in (("files", ("folder", "name")), ("resources", ("modelVersionId",))):
            have = {tuple(entry.get(k) for k in same) for entry in made[key]}
            made[key] += [entry for entry in part.get(key) or []
                          if tuple(entry.get(k) for k in same) not in have]
    return made


def _one_line(prompt: str) -> str:
    """A prompt with nothing the format reads as its own: one line, and no words that
    start the negative prompt or the settings."""
    line = " ".join(prompt.split())
    line = re.sub(r"negative prompt:", "negative prompt", line, flags=re.IGNORECASE)
    return re.sub(r"^steps:", "steps", line, flags=re.IGNORECASE)


def text(made: Made | None, *, width: int, height: int,
         lookup: pnginfo.VersionLookup) -> str | None:
    """The `parameters` text of a video. None when its steps are not known: Civitai takes
    a text for one of these only when it has them."""
    if not made or not _has_settings(made):
        return None
    sampler = made["sampler"]
    resources: list[dict[str, Any]] = []
    for entry in made.get("files") or []:
        version = lookup(entry["folder"], entry["name"])
        if version is None:
            continue
        found: dict[str, Any] = {"type": "lora" if entry["kind"] == "lora" else "checkpoint"}
        if entry["kind"] == "lora" and "strength" in entry:
            found["weight"] = entry["strength"]
        resources.append({**found, "modelVersionId": version})
    have = {entry["modelVersionId"] for entry in resources}
    resources += [entry for entry in made.get("resources") or []
                  if entry["modelVersionId"] not in have]
    model = made.get("model") or next(
        (pnginfo.file_title(entry["name"]) for entry in made.get("files") or []
         if entry["kind"] == "model"), None)
    return pnginfo.compose(
        "\n".join(_one_line(prompt) for prompt in made.get("prompts") or []),
        _one_line(made.get("negative_prompt") or ""), sampler, seed=made.get("seed"),
        width=width, height=height, model=model, resources=resources,
        technique=made.get("technique"), engine=made.get("engine"))


# --- an uploaded video's own text --------------------------------------------------------

_FIELDS: dict[str, tuple[str, Callable[[str], Any]]] = {
    "Steps": ("steps", int), "Sampler": ("sampler_name", str),
    "Schedule type": ("scheduler", str), "CFG scale": ("cfg", float)}
#: The most digits a seed has (64 bits).
_SEED_DIGITS = 20
_RESOURCES = "Civitai resources: "


def _finite(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def parse(parameters: str | None) -> Made | None:
    """What an uploaded video says it was made with, from its `parameters` text (one
    arthouse wrote, or another tool's in the same format). None when it is not one."""
    if not parameters or len(parameters) > MAX_TEXT:
        return None
    lines = parameters.splitlines()
    at = next((n for n, line in enumerate(lines) if line.startswith("Steps: ")), None)
    if at is None:
        return None
    details, resources = lines[at], []
    if _RESOURCES in details:
        details, _, rest = details.partition(_RESOURCES)
        try:
            listed, _ = json.JSONDecoder().raw_decode(rest)
        except (ValueError, RecursionError):  # anyone's file: it may say anything
            listed = None
        for entry in listed if isinstance(listed, list) else []:
            if not isinstance(entry, dict) or type(entry.get("modelVersionId")) is not int:
                continue
            resources.append({
                **({"type": entry["type"]} if isinstance(entry.get("type"), str) else {}),
                **({"weight": entry["weight"]} if _finite(entry.get("weight")) else {}),
                "modelVersionId": entry["modelVersionId"]})
    fields = dict(re.findall(r"(?:^|, )([A-Za-z][\w ]*): ([^,]*)", details))
    sampler: dict[str, Any] = {}
    for name, (key, kind) in _FIELDS.items():
        try:
            value = kind(fields[name].strip())
        except (KeyError, ValueError):
            continue
        if isinstance(value, str) or _finite(value):
            sampler[key] = value
    prompt, _, negative = "\n".join(lines[:at]).partition("Negative prompt:")
    seed = fields.get("Seed", "").strip()
    ours = fields.get("engine", "").strip() == ENGINE
    made_by = fields.get("workflow", "").strip().strip('"')
    return {"prompts": [line.strip() for line in prompt.splitlines() if line.strip()],
            "negative_prompt": negative.strip() or None, "sampler": sampler,
            "seed": int(seed) if seed.isdecimal() and len(seed) <= _SEED_DIGITS else None, "files": [], "resources": resources,
            **({"model": fields["Model"].strip()} if fields.get("Model", "").strip() else {}),
            **({"engine": ENGINE} if ours else {}),
            **({"technique": made_by} if ours and made_by in technique.ALL else {})}
