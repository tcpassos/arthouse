"""The `parameters` text of an image, so Civitai links it to the resources it used.

ComfyUI writes the graph into every PNG it saves, and Civitai reads the prompt and the
settings from it. What the graph cannot say is which Civitai model a file is: it only
has file names. Civitai takes that from a `parameters` text chunk in the format of
Automatic1111, ending in `Civitai resources: [{"type", "weight", "modelVersionId"}]`.
An image with that chunk and no `workflow` chunk still opens in ComfyUI from its graph.

It also takes the technique from there: the `workflow` of that text, a name of its own
(see `technique`), when the text or the graph beside it says which engine ran.

The text is written whenever the render's sampler is known, and only into PNG files:
the settings and the model's file name always, `Civitai resources` when at least one file
of the render has a known Civitai version. The pixels are not touched.
"""
from __future__ import annotations

import json
import struct
import zlib
from collections.abc import Callable
from pathlib import PurePath
from typing import Any

from arthouse.modelpkg import ModelPackage

KEYWORD = "parameters"
_PNG = b"\x89PNG\r\n\x1a\n"
#: (folder, file name) -> Civitai model version id, or None when it is not known.
VersionLookup = Callable[[str, str], "int | None"]


_SAMPLER_INPUTS = ("steps", "cfg", "sampler_name", "scheduler")


def sampler_of(graph: dict) -> dict[str, Any] | None:
    """Settings of the node that samples: the one with steps, cfg and a sampler name."""
    for node in graph.values():
        inputs = node.get("inputs") if isinstance(node, dict) else None
        if isinstance(inputs, dict) and {"steps", "cfg", "sampler_name"} <= inputs.keys():
            return {key: inputs[key] for key in _SAMPLER_INPUTS
                    if isinstance(inputs.get(key), (str, int, float))}
    return None


def files(pkg: ModelPackage, params: dict[str, Any]) -> list[tuple[str, dict[str, Any], bool]]:
    """The library files a render used: (folder, {"name", "strength"?}, is a LoRA)."""
    used: list[tuple[str, dict[str, Any], bool]] = []
    for entry in pkg.library.values():
        value = params.get(entry.param)
        if entry.insert is None:
            items = [{"name": value}] if isinstance(value, str) and value else []
        else:
            items = [item for item in value if isinstance(item, dict) and item.get("name")] \
                if isinstance(value, list) else []
        used += [(entry.folder, item, entry.insert is not None) for item in items]
    return used


def resources(pkg: ModelPackage, params: dict[str, Any], lookup: VersionLookup) -> list[dict]:
    """The files of this render that are a known Civitai model version."""
    found: list[dict] = []
    for folder, item, is_lora in files(pkg, params):
        version = lookup(folder, item["name"])
        if version is None:
            continue
        resource: dict[str, Any] = {"type": "lora" if is_lora else "checkpoint"}
        if "strength" in item:
            resource["weight"] = item["strength"]
        resource["modelVersionId"] = version
        found.append(resource)
    return found


def model_name(pkg: ModelPackage, params: dict[str, Any]) -> str | None:
    """The render's model as Automatic1111 names it: its file name without the folder or
    the extension. None when the render names no model file. A comma or a line break,
    which would end the field, becomes a space."""
    for _, item, is_lora in files(pkg, params):
        if not is_lora:
            return file_title(item["name"])
    return None


def file_title(name: str) -> str | None:
    """A model file's name as a `Model` field takes it (see `model_name`)."""
    stem = PurePath(name.replace("\\", "/")).stem
    return " ".join(stem.replace(",", " ").split()) or None


def parameters_text(pkg: ModelPackage, sampler: dict[str, Any] | None, *, prompt: str,
                    negative_prompt: str | None, seed: int, width: int, height: int,
                    params: dict[str, Any], lookup: VersionLookup,
                    technique: str | None = None) -> str | None:
    """The `parameters` text for one render, or None when its sampler is not known."""
    if not sampler or not {"steps", "cfg", "sampler_name"} <= sampler.keys():
        return None
    return compose(prompt, negative_prompt, sampler, seed=seed, width=width, height=height,
                   model=model_name(pkg, params), resources=resources(pkg, params, lookup),
                   technique=technique)


def compose(prompt: str, negative_prompt: str | None, sampler: dict[str, Any], *,
            seed: int | None, width: int, height: int, model: str | None,
            resources: list[dict], technique: str | None = None,
            engine: str | None = None) -> str:
    """The text itself, for an image or a video. `sampler` has steps and a sampler name;
    its scheduler and cfg, `seed` and `technique` are left out when they are not known.
    `engine` is for a file that may have lost its graph, which says it otherwise."""
    details = [f"Steps: {sampler['steps']}", f"Sampler: {sampler['sampler_name']}"]
    if sampler.get("scheduler"):
        details.append(f"Schedule type: {sampler['scheduler']}")
    if sampler.get("cfg") is not None:
        details.append(f"CFG scale: {sampler['cfg']}")
    if seed is not None:
        details.append(f"Seed: {seed}")
    details.append(f"Size: {width}x{height}")
    if model:
        details.append(f"Model: {model}")
    # Civitai reads these two names in lower case only.
    if engine:
        details.append(f"engine: {engine}")
    if technique:
        # Without quotes, a colon in a value starts another field.
        details.append(f'workflow: "{technique}"' if ":" in technique else f"workflow: {technique}")
    if resources:
        details.append("Civitai resources: " + json.dumps(resources, separators=(",", ":")))
    lines = [prompt.strip()]
    if negative_prompt and negative_prompt.strip():
        lines.append(f"Negative prompt: {negative_prompt.strip()}")
    lines.append(", ".join(details))
    return "\n".join(lines)


def _chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


def _text_chunk(keyword: str, text: str) -> bytes:
    key = keyword.encode("latin-1")
    try:
        return _chunk(b"tEXt", key + b"\x00" + text.encode("latin-1"))
    except UnicodeEncodeError:
        # iTXt: keyword, no compression, no language, no translated keyword, UTF-8 text.
        return _chunk(b"iTXt", key + b"\x00\x00\x00\x00\x00" + text.encode("utf-8"))


def embed(data: bytes, text: str, keyword: str = KEYWORD) -> bytes:
    """`data` with a text chunk `keyword` holding `text`, replacing one of that name.

    Bytes that are not a well-formed PNG are returned as they came.
    """
    return _rebuild(data, keyword, text)


def strip(data: bytes, keyword: str = KEYWORD) -> bytes:
    """`data` without its text chunk `keyword`. Bytes that are not a well-formed PNG
    are returned as they came."""
    return _rebuild(data, keyword, None)


def same_image(a: bytes, b: bytes, keyword: str = KEYWORD) -> bool:
    """True when `a` and `b` are the same PNG file apart from their `keyword` text:
    how a file on the disk is proven to be the one ComfyUI reported, before it is
    rewritten."""
    return a.startswith(_PNG) and strip(a, keyword) == strip(b, keyword)


def _rebuild(data: bytes, keyword: str, text: str | None) -> bytes:
    if not data.startswith(_PNG):
        return data
    out, pos, placed = [_PNG], len(_PNG), False
    try:
        while pos < len(data):
            length, kind = struct.unpack(">I4s", data[pos:pos + 8])
            end = pos + 12 + length
            if end > len(data):
                return data
            chunk = data[pos:end]
            pos = end
            if kind in (b"tEXt", b"iTXt") and chunk[8:8 + length].split(b"\x00", 1)[0] == \
                    keyword.encode("latin-1"):
                continue
            out.append(chunk)
            if kind == b"IHDR" and not placed:
                if text is not None:
                    out.append(_text_chunk(keyword, text))
                placed = True
    except struct.error:
        return data
    return b"".join(out) if placed else data
