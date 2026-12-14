"""What a model file holds, read from its header alone: tensor names and shapes.

Two formats: safetensors (a JSON header) and GGUF (a binary one). Neither holds code;
both are read with limits on every count and length before anything is allocated, and
nothing read from a header is ever shown to the chat.

The shapes answer two questions without loading a byte of weights: whether a model
file is the same kind of model as the package's own (`install.check_same_family`), and
whether a LoRA was trained for that model (`lora_fits`): a LoRA names the layers it
changes, and the model must have those layers, with the same input size.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import BinaryIO

GGUF_MAGIC = b"GGUF"
SAFETENSORS_MAX_HEADER = 100 << 20
#: Limits on a GGUF header: more than this is not a model file we take.
GGUF_MAX_TENSORS = 1 << 16
GGUF_MAX_KV = 1 << 16
GGUF_MAX_STRING = 1 << 20
GGUF_MAX_ARRAY = 1 << 24
GGUF_MAX_DIMS = 8


class HeaderError(ValueError):
    """The file is not one of the formats, or its header breaks a limit."""


def kind_of(head: bytes) -> str | None:
    """"gguf" or "safetensors" from a file's first bytes, None for anything else."""
    if head[:4] == GGUF_MAGIC:
        return "gguf"
    if len(head) >= 9:
        (length,) = struct.unpack("<Q", head[:8])
        if 2 <= length <= SAFETENSORS_MAX_HEADER and head[8:9] == b"{":
            return "safetensors"
    return None


def _read(f: BinaryIO, n: int) -> bytes:
    data = f.read(n)
    if len(data) != n:
        raise HeaderError("the header ends early")
    return data


def _u32(f: BinaryIO) -> int:
    return struct.unpack("<I", _read(f, 4))[0]


def _u64(f: BinaryIO) -> int:
    return struct.unpack("<Q", _read(f, 8))[0]


def _string(f: BinaryIO) -> str:
    length = _u64(f)
    if length > GGUF_MAX_STRING:
        raise HeaderError("a text in the header is too long")
    return _read(f, length).decode("utf-8", "replace")


_SCALAR = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def _skip_value(f: BinaryIO, kind: int, depth: int = 0) -> None:
    if kind in _SCALAR:
        _read(f, _SCALAR[kind])
    elif kind == 8:
        _string(f)
    elif kind == 9 and depth == 0:
        inner, count = _u32(f), _u64(f)
        if count > GGUF_MAX_ARRAY:
            raise HeaderError("an array in the header is too long")
        if inner in _SCALAR:
            _read(f, _SCALAR[inner] * count)
        else:
            for _ in range(count):
                _skip_value(f, inner, depth + 1)
    else:
        raise HeaderError("the header has a value of an unknown type")


def gguf_shapes(f: BinaryIO) -> dict[str, tuple[int, ...]]:
    """{tensor name: shape} of a GGUF file, read from the start of `f`. The shape is
    given outermost first, as safetensors and PyTorch give it (GGUF stores it the
    other way round)."""
    if _read(f, 4) != GGUF_MAGIC:
        raise HeaderError("not a GGUF file")
    version = _u32(f)
    if version not in (2, 3):
        raise HeaderError(f"GGUF version {version} is not one this reads")
    tensors, kvs = _u64(f), _u64(f)
    if tensors > GGUF_MAX_TENSORS or kvs > GGUF_MAX_KV:
        raise HeaderError("the header names too many things")
    for _ in range(kvs):
        _string(f)
        _skip_value(f, _u32(f))
    shapes: dict[str, tuple[int, ...]] = {}
    for _ in range(tensors):
        name = _string(f)
        dims = _u32(f)
        if dims > GGUF_MAX_DIMS:
            raise HeaderError("a tensor has too many dimensions")
        shape = tuple(_u64(f) for _ in range(dims))
        _u32(f)  # type
        _u64(f)  # offset
        shapes[name] = tuple(reversed(shape))
    return shapes


def safetensors_header(f: BinaryIO, size: int | None = None) -> dict:
    """The JSON header of a safetensors file, read from the start of `f`."""
    (length,) = struct.unpack("<Q", _read(f, 8))
    if length < 2 or length > SAFETENSORS_MAX_HEADER or (size is not None and 8 + length > size):
        raise HeaderError("not a safetensors file")
    try:
        header = json.loads(_read(f, length).decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise HeaderError("not a safetensors file") from None
    if not isinstance(header, dict):
        raise HeaderError("not a safetensors file")
    return header


def shapes_of_header(header: dict) -> dict[str, tuple[int, ...]]:
    """{tensor name: shape}; a tensor whose shape is not a list of numbers is left out."""
    found: dict[str, tuple[int, ...]] = {}
    for key, value in header.items():
        shape = value.get("shape") if isinstance(value, dict) and key != "__metadata__" else None
        if isinstance(shape, list) and all(isinstance(n, int) and not isinstance(n, bool)
                                           for n in shape):
            found[key] = tuple(shape)
    return found


def shapes(path: Path) -> dict[str, tuple[int, ...]]:
    """{tensor name: shape} of a model file on the disk, by its first bytes."""
    with open(path, "rb") as f:
        kind = kind_of(f.read(16))
        f.seek(0)
        if kind == "gguf":
            return gguf_shapes(f)
        if kind == "safetensors":
            return shapes_of_header(safetensors_header(f, path.stat().st_size))
    raise HeaderError("neither a safetensors nor a GGUF file")


#: Prefixes a model's tensors are saved under (see install._PREFIXES).
MODEL_PREFIXES = ("model.diffusion_model.", "diffusion_model.", "net.", "model.")
#: How a LoRA names the layer one of its tensors changes, and what it ends in.
LORA_PREFIXES = ("base_model.model.", "lora_unet_", "lora_transformer_", "lycoris_",
                 "diffusion_model.",
                 "model.diffusion_model.", "transformer.", "unet.", "net.")
LORA_SUFFIXES = (".lora_A.weight", ".lora_B.weight", ".lora_down.weight", ".lora_up.weight",
                 ".lora_mid.weight", ".lora_A.default.weight", ".lora_B.default.weight",
                 ".alpha", ".dora_scale", ".diff", ".diff_b", ".hada_w1_a", ".hada_w1_b",
                 ".hada_w2_a", ".hada_w2_b", ".lokr_w1", ".lokr_w2", ".lokr_w1_a",
                 ".lokr_w1_b", ".lokr_w2_a", ".lokr_w2_b", ".lokr_t2", ".hada_t1", ".hada_t2")
_DOWN = (".lora_A.weight", ".lora_down.weight", ".lora_A.default.weight")
#: Blocks of the main kinds of image model (SD 1.5/SDXL, Flux, SD3): a LoRA made of
#: them is for that kind, when the model has none.
FOREIGN_BLOCKS = ("input_blocks_", "output_blocks_", "middle_block_", "down_blocks_",
                  "up_blocks_", "double_blocks_", "single_blocks_", "joint_blocks_")
#: A layer of a text encoder: not the model's, and not counted.
_TEXT_ENCODER = ("lora_te", "text_encoder", "te_", "te1_", "te2_", "clip_")


def _norm(name: str) -> str:
    return name.replace(".", "_").casefold()


def _layers_of_model(model: dict[str, tuple[int, ...]]) -> dict[str, tuple[int, ...]]:
    """{layer: weight shape} of a model, its names stripped of their prefix."""
    found: dict[str, tuple[int, ...]] = {}
    for key, shape in model.items():
        if not key.endswith(".weight"):
            continue
        layer = key[: -len(".weight")]
        for prefix in MODEL_PREFIXES:
            if layer.startswith(prefix):
                layer = layer[len(prefix):]
                break
        found[_norm(layer)] = shape
    return found


def lora_fits(lora: dict[str, tuple[int, ...]], model: dict[str, tuple[int, ...]]) -> str:
    """"yes", "no" or "unknown": whether a LoRA changes layers this model has, with
    the same input size. Most of a LoRA's layers missing from the model means it was
    made for another one; a few missing is a LoRA format this does not read."""
    layers = _layers_of_model(model)
    if not layers:
        return "unknown"
    asked: dict[str, tuple[int, ...] | None] = {}
    for key, shape in lora.items():
        suffix = next((s for s in LORA_SUFFIXES if key.endswith(s)), None)
        if suffix is None:
            continue
        layer = key[: -len(suffix)]
        if layer.casefold().startswith(_TEXT_ENCODER):
            continue
        for prefix in LORA_PREFIXES:
            if layer.startswith(prefix):
                layer = layer[len(prefix):]
                break
        name = _norm(layer)
        if suffix in _DOWN:
            asked[name] = shape
        else:
            asked.setdefault(name, None)
    if len(asked) < 4:
        return "unknown"
    present = [name for name in asked if name in layers]
    share = len(present) / len(asked)
    if share < 0.3:
        # Names this does not read can be a format ComfyUI converts (diffusers, say).
        # Only the blocks of another kind of model say it is for another one.
        foreign = [m for m in FOREIGN_BLOCKS if not any(m in layer for layer in layers)]
        marked = sum(1 for name in asked if any(m in name for m in foreign))
        return "no" if marked * 2 > len(asked) else "unknown"
    if share < 0.9:
        return "unknown"
    sized = [(asked[n], layers[n]) for n in present if asked[n] and len(asked[n]) >= 2
             and len(layers[n]) >= 2]
    if sized and sum(1 for a, m in sized if a[-1] == m[-1]) / len(sized) < 0.9:
        return "no"
    return "yes"
