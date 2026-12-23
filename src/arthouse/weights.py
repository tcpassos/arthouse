"""What a model file holds, read from its header alone: tensor names and shapes.

Two formats: safetensors (a JSON header) and GGUF (a binary one). Neither holds code;
both are read with limits on every count and length before anything is allocated, and
nothing read from a header is ever shown to the chat.

The shapes answer two questions without loading a byte of weights: whether a model
file is the same kind of model as the package's own (`install.check_same_family`), and
whether a LoRA was trained for that model (`lora_fits`): a LoRA names the layers it
changes, and the model must have those layers, with the same input size (the same
output size in a layer whose weight is packed, see `layer_shapes`).
"""
from __future__ import annotations

import json
import re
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


class ShortHeader(HeaderError):
    """The file ends inside its header."""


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
        raise ShortHeader("the header ends early")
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


#: (elements per block, bytes per block) of GGUF tensor types, by type number.
_GGML_TYPES = {0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24),
               8: (32, 34), 9: (32, 36), 10: (256, 84), 11: (256, 110), 12: (256, 144),
               13: (256, 176), 14: (256, 210), 15: (256, 292), 16: (256, 66),
               17: (256, 74), 18: (256, 98), 19: (256, 50), 20: (32, 18), 21: (256, 110),
               22: (256, 82), 23: (256, 136), 24: (1, 1), 25: (1, 2), 26: (1, 4),
               27: (1, 8), 28: (1, 8), 29: (256, 56), 30: (1, 2)}


def _gguf_extent(f: BinaryIO) -> int:
    """The least size a GGUF file has when all of it is there: where its last tensor
    ends (where it starts, for a tensor type this does not know)."""
    if _read(f, 4) != GGUF_MAGIC:
        raise HeaderError("not a GGUF file")
    if _u32(f) not in (2, 3):
        raise HeaderError("not a GGUF version this reads")
    tensors, kvs = _u64(f), _u64(f)
    if tensors > GGUF_MAX_TENSORS or kvs > GGUF_MAX_KV:
        raise HeaderError("the header names too many things")
    alignment = 32
    for _ in range(kvs):
        key, kind = _string(f), _u32(f)
        if key == "general.alignment" and kind == 4:
            alignment = _u32(f) or 32
        else:
            _skip_value(f, kind)
    end = 0
    for _ in range(tensors):
        _string(f)
        dims = _u32(f)
        if dims > GGUF_MAX_DIMS:
            raise HeaderError("a tensor has too many dimensions")
        count = 1
        for _ in range(dims):
            count *= _u64(f)
        kind, offset = _u32(f), _u64(f)
        block, size = _GGML_TYPES.get(kind, (1, 0))
        end = max(end, offset + -(-count // block) * size)
    start = -(-f.tell() // alignment) * alignment
    return start + end


def incomplete(path: Path) -> bool:
    """Whether a model file is still being downloaded, or was left cut short: aria2's
    control file sits beside it, or its header says it holds more than its size. A
    file this cannot read counts as complete: nothing says otherwise."""
    if path.with_name(path.name + ".aria2").exists():
        return True
    try:
        size = path.stat().st_size
        with open(path, "rb") as f:
            kind = kind_of(f.read(16))
            f.seek(0)
            if kind == "gguf":
                return size < _gguf_extent(f)
            if kind == "safetensors":
                (length,) = struct.unpack("<Q", _read(f, 8))
                if 8 + length > size:
                    return True
                f.seek(0)
                header = safetensors_header(f)
                ends = [value["data_offsets"][1] for key, value in header.items()
                        if key != "__metadata__" and isinstance(value, dict)
                        and isinstance(value.get("data_offsets"), list)
                        and len(value["data_offsets"]) == 2
                        and isinstance(value["data_offsets"][1], int)]
                return size < 8 + length + max(ends, default=0)
    except ShortHeader:
        return True  # the file was cut inside its header
    except (OSError, ValueError):
        return False
    return False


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
_UP = (".lora_B.weight", ".lora_up.weight", ".lora_B.default.weight")
#: What ComfyUI's grouped formats (w3a8 to w6a8) put beside a weight whose 3 to 6 bit
#: values are packed into bytes.
_PACKED = ".weight_s_rel"
#: Blocks of the main kinds of image model (SD 1.5/SDXL, Flux, SD3): a LoRA made of
#: them is for that kind, when the model has none.
FOREIGN_BLOCKS = ("input_blocks_", "output_blocks_", "middle_block_", "down_blocks_",
                  "up_blocks_", "double_blocks_", "single_blocks_", "joint_blocks_")
#: A layer of a text encoder: not the model's, and not counted.
_TEXT_ENCODER = ("lora_te", "text_encoder", "te_", "te1_", "te2_", "clip_")


def _norm(name: str) -> str:
    return name.replace(".", "_").casefold()


def layer_shapes(model: dict[str, tuple[int, ...]]) -> dict[str, tuple[int | None, ...]]:
    """The shapes of a header, with None for the width of a packed weight: the header
    gives it in bytes, not the layer's input (4032 for 5376 at 6 bits). The first
    number, the layer's output, is as in any other file."""
    return {key: (*shape[:-1], None)
            if key.endswith(".weight") and len(shape) >= 2
            and key[: -len(".weight")] + _PACKED in model else shape
            for key, shape in model.items()}


def _layers_of_model(
        model: dict[str, tuple[int, ...]]) -> dict[str, tuple[int | None, ...]]:
    """{layer: weight shape} of a model, its names stripped of their prefix."""
    found: dict[str, tuple[int | None, ...]] = {}
    for key, shape in layer_shapes(model).items():
        if not key.endswith(".weight"):
            continue
        layer = key[: -len(".weight")]
        for prefix in MODEL_PREFIXES:
            if layer.startswith(prefix):
                layer = layer[len(prefix):]
                break
        found[_norm(layer)] = shape
    return found


def _packed(shape: tuple[int | None, ...] | None) -> bool:
    return bool(shape) and shape[-1] is None


def lora_fits(lora: dict[str, tuple[int, ...]], model: dict[str, tuple[int, ...]]) -> str:
    """"yes", "no" or "unknown": whether a LoRA changes layers this model has, with
    the same input size (the same output size where the model's weight is packed). Most
    of a LoRA's layers missing from the model means it was made for another one; a few
    missing is a LoRA format this does not read."""
    layers = _layers_of_model(model)
    if not layers:
        return "unknown"
    asked: dict[str, int | None] = {}   # the size each layer is compared by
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
        asked.setdefault(name, None)
        if len(shape) >= 2 and suffix in (_UP if _packed(layers.get(name)) else _DOWN):
            asked[name] = shape[0] if suffix in _UP else shape[-1]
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
    sized = [(asked[n], layers[n][0 if _packed(layers[n]) else -1]) for n in present
             if asked[n] is not None and len(layers[n]) >= 2]
    if sized and sum(1 for a, m in sized if a == m) / len(sized) < 0.9:
        return "no"
    return "yes"


#: A block of the model itself, once the name is stripped of its prefix: `blocks.7.`
#: or `blocks_7_`. Blocks of a part inside the model (`llm_adapter.blocks.0`) do not
#: match, because their name does not start there.
_TOP_BLOCK = re.compile(r"^(blocks[._])(\d+)(?=[._])")


def _strip(name: str, prefixes: tuple[str, ...]) -> tuple[str, str]:
    """(prefix, rest) of a tensor name, by the first of `prefixes` it starts with."""
    for prefix in prefixes:
        if name.startswith(prefix):
            return prefix, name[len(prefix):]
    return "", name


def model_blocks(model: dict[str, tuple[int, ...]]) -> int | None:
    """How many top-level blocks a model has (`blocks.0` to `blocks.N`): N + 1. None
    for a model whose layers are not named that way."""
    found = [int(m.group(2)) for key in model
             if (m := _TOP_BLOCK.match(_strip(key, MODEL_PREFIXES)[1]))]
    return max(found) + 1 if found else None


def lora_last_block(lora: dict[str, tuple[int, ...]]) -> int | None:
    """The highest top-level block a LoRA changes, or None when it names none. A LoRA
    need not change every block, so this is a floor on the model's count, not the
    count itself."""
    found = []
    for key in lora:
        if key.casefold().startswith(_TEXT_ENCODER):
            continue
        m = _TOP_BLOCK.match(_strip(key, LORA_PREFIXES)[1])
        if m:
            found.append(int(m.group(2)))
    return max(found) if found else None


def renumbered(key: str, mapping: list[int]) -> str:
    """`key` with its top-level block number `i` changed to `mapping[i]`. Other keys,
    and a block past the end of `mapping`, are left as they are."""
    if key.casefold().startswith(_TEXT_ENCODER):
        return key
    prefix, rest = _strip(key, LORA_PREFIXES)
    m = _TOP_BLOCK.match(rest)
    if not m or int(m.group(2)) >= len(mapping):
        return key
    return f"{prefix}{m.group(1)}{mapping[int(m.group(2))]}{rest[m.end():]}"


def write_renumbered(src: Path, dst: Path, mapping: list[int],
                     note: dict[str, str] | None = None) -> int:
    """Copy the safetensors LoRA `src` to `dst` with its blocks renumbered by
    `mapping`. Only the header changes: the tensor bytes are copied as they are, since
    their offsets count from the end of the header. Returns how many keys changed."""
    size = src.stat().st_size
    with open(src, "rb") as f:
        header = safetensors_header(f, size)
        start = f.tell()
        new: dict = {}
        changed = 0
        for key, value in header.items():
            if key == "__metadata__":
                continue
            name = renumbered(key, mapping)
            changed += name != key
            if name in new:
                raise HeaderError(f"two tensors would be named {name}")
            new[name] = value
        meta = dict(header.get("__metadata__") or {})
        meta.update(note or {})
        if meta:
            new = {"__metadata__": meta, **new}
        body = json.dumps(new, separators=(",", ":")).encode("utf-8")
        body += b" " * (-len(body) % 8)
        with open(dst, "wb") as out:
            out.write(struct.pack("<Q", len(body)))
            out.write(body)
            f.seek(start)
            while chunk := f.read(1 << 20):
                out.write(chunk)
    return changed
