"""LoRAs on a model with more blocks than the one they were made for.

A model can be made larger by putting new blocks between the old ones (Anima-2.9B put
12 between the 28 of Anima). A LoRA of the smaller model still loads on the larger one,
without a warning, and changes the wrong blocks. A package says where the old blocks
went (`LibraryEntry.block_maps`); arthouse then renders with a copy of the LoRA whose
blocks are renumbered, kept in a folder of its own beside the LoRAs, and never touches
the user's file. A LoRA made for the larger model cannot be used on the smaller one.

Only the file headers are read to tell which is which: no weights are loaded.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import time
from pathlib import Path
from typing import Any, Literal

from arthouse import weights

#: The folder, inside a LoRA folder, that holds the renumbered copies. ComfyUI lists
#: it like any other subfolder (its own loader has to find the copy); arthouse leaves
#: it out of what it shows.
REMAP_DIR = ".arthouse-remap"

Fit = Literal["same", "remap", "larger", "unknown"]


def is_copy(name: str) -> bool:
    """Whether a name ComfyUI lists is one of arthouse's renumbered copies."""
    return name.replace("\\", "/").split("/", 1)[0] == REMAP_DIR


def fit(model_blocks: int | None, lora_last: int | None, maps: list[Any]) -> tuple[Fit, Any]:
    """How a LoRA whose highest block is `lora_last` fits a model of `model_blocks`
    blocks, by the package's maps: "remap" (made for a smaller model a map leads
    from), "larger" (made for a larger model a map leads to), "same", or "unknown".
    Returns the map with the verdict."""
    if model_blocks is None or lora_last is None:
        return "unknown", None
    for bm in maps:
        if model_blocks == bm.target and lora_last < bm.source:
            return "remap", bm
        if model_blocks == bm.source and bm.source <= lora_last < bm.target:
            return "larger", bm
    if lora_last < model_blocks:
        return "same", None
    return "unknown", None


def layout_of(lora_last: int | None, maps: list[Any]) -> int | None:
    """The block count of the model a LoRA was made for, when a map tells: the `from`
    of a map it fits under, else the `to` of one it reaches past the `from` of."""
    if lora_last is None:
        return None
    for bm in maps:
        if lora_last < bm.source:
            return bm.source
        if lora_last < bm.target:
            return bm.target
    return None


def _map_key(bm: Any) -> str:
    text = json.dumps([bm.source, bm.target, bm.map])
    return hashlib.sha256(text.encode()).hexdigest()[:8]


def copy_name(name: str, src: Path, bm: Any) -> str:
    """Where, under the LoRA folder, the renumbered copy of the LoRA `name` goes. The
    size and time of the original and the map are in the name: a changed original
    gets a new copy, and a copy is never written over (a file ComfyUI has open cannot
    be replaced on Windows)."""
    stat = src.stat()
    parts = name.replace("\\", "/").split("/")
    stem = Path(parts[-1]).stem
    tag = f"{stat.st_size}-{stat.st_mtime_ns}-{_map_key(bm)}"
    return "/".join([REMAP_DIR, str(bm.target), *parts[:-1], f"{stem}.{tag}.safetensors"])


def ensure_copy(place: Path, name: str, src: Path, bm: Any) -> str:
    """The renumbered copy of `src` (the LoRA `name`) under `place`, the LoRA folder,
    written if it is not there yet. Older copies of the same LoRA are removed.
    Returns its name under `place`, with forward slashes."""
    rel = copy_name(name, src, bm)
    dst = place / rel
    if not dst.is_file():
        dst.parent.mkdir(parents=True, exist_ok=True)
        part = dst.with_name(f"{dst.name}.{secrets.token_hex(4)}.part")
        try:
            weights.write_renumbered(src, part, bm.map,
                                     note={"arthouse_renumbered_from": name.replace("\\", "/")})
            try:
                os.replace(part, dst)
            except PermissionError:  # another render put it there first (Windows)
                if not dst.is_file():
                    raise
        finally:
            part.unlink(missing_ok=True)
    stem = Path(rel).name.rsplit(".", 2)[0]
    mine = re.compile(re.escape(stem) + r"\.\d+-\d+-[0-9a-f]{8}\.safetensors")
    for old in dst.parent.iterdir():
        if old != dst and mine.fullmatch(old.name) and _idle(old):
            try:
                old.unlink()
            except OSError:  # in use: left for next time
                pass
    return rel


#: How long an old copy is kept after the original changed: a render already queued in
#: ComfyUI may still load it.
KEEP_OLD_SECONDS = 600


def _idle(path: Path) -> bool:
    try:
        return time.time() - path.stat().st_mtime > KEEP_OLD_SECONDS
    except OSError:
        return False
