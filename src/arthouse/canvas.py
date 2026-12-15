"""The canvas: a page the chat shows inside the conversation, where the user paints
the area of an image to change, or draws what the next image should follow.

The page and what it sends back are [mcp-canvas](https://github.com/tcpassos/mcp-canvas),
an MCP App: the chat program shows it in a frame, and the page talks to arthouse through
that program, by calling tools only the page can see. Neither the image nor the mask
passes through the language model.

This module holds what is arthouse's own: where a mask is kept, its soft edge, and joining
mask and image into the one file ComfyUI's `LoadImage` node reads.
"""
from __future__ import annotations

import io
import re
from pathlib import Path

import mcp_canvas
from PIL import Image, ImageFilter

RESOURCE_URI = "ui://arthouse/canvas"
RESOURCE_MIME = mcp_canvas.RESOURCE_MIME

#: How far the mask is grown and how much its edge is blurred, in pixels of a 896 px
#: wide image, before ComfyUI gets it. Tried on a pod: with these and differential
#: diffusion the seam around a repainted area is gone.
SOFT_GROW = 16
SOFT_BLUR = 16
#: A mask pixel at or above this is repainted.
THRESHOLD = 128

_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class MaskError(ValueError):
    """The mask the page sent cannot be used."""


def canvas_jpeg(image_path: str) -> tuple[bytes, int, int]:
    """The image shrunk for the page, with the size it was shrunk to."""
    with Image.open(image_path) as img:
        return mcp_canvas.shrink_for_canvas(img)


def safe_id(generation_id: str) -> str:
    """A generation id that is safe to use as a file name."""
    if not _ID.match(generation_id or ""):
        raise MaskError("not a generation id")
    return generation_id


def mask_path(data_dir: Path, generation_id: str) -> Path:
    return data_dir / "masks" / f"{safe_id(generation_id)}.png"


def strokes_path(data_dir: Path, sheet_id: str) -> Path:
    return data_dir / "strokes" / f"{safe_id(sheet_id)}.txt"


def keep_strokes(data_dir: Path, sheet_id: str, strokes: str) -> None:
    """Keep what the page sent for a sheet, as it sent it, so the page can show it
    again; empty strokes forget it."""
    path = strokes_path(data_dir, sheet_id)
    if strokes:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(strokes, encoding="utf-8")
    else:
        path.unlink(missing_ok=True)


def kept_strokes(data_dir: Path, sheet_id: str) -> str:
    """What `keep_strokes` kept for the sheet, or nothing."""
    try:
        return strokes_path(data_dir, sheet_id).read_text(encoding="utf-8")
    except (MaskError, OSError):
        return ""


def save_mask(data_dir: Path, generation_id: str, image_path: str, strokes: str) -> dict:
    """Draw the page's strokes at the image's size and store the mask. Returns what
    was stored. Empty strokes are a cleared sheet: the mask is taken away."""
    with Image.open(image_path) as img:
        size = img.size
    if not strokes:
        mask_path(data_dir, generation_id).unlink(missing_ok=True)
        keep_strokes(data_dir, generation_id, "")
        return {"mask_path": "", "width": size[0], "height": size[1], "painted_percent": 0.0}
    try:
        mask = mcp_canvas.draw_mask(strokes, size)
    except mcp_canvas.StrokeError as exc:
        raise MaskError(str(exc)) from exc
    path = mask_path(data_dir, generation_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    mask.save(path, format="PNG")
    keep_strokes(data_dir, generation_id, strokes)
    painted = sum(mask.histogram()[THRESHOLD:])
    return {"mask_path": str(path), "width": size[0], "height": size[1],
            "painted_percent": round(100 * painted / (size[0] * size[1]), 1)}


def draw_sketch(strokes: str, size: tuple[int, int]) -> Image.Image:
    """The page's pen strokes as a drawing of `size`: dark lines on white."""
    try:
        return mcp_canvas.draw_sketch(strokes, size)
    except mcp_canvas.StrokeError as exc:
        raise MaskError(str(exc)) from exc


#: `soft_mask` works on a copy this small on its short side: growing a mask costs
#: time with the area, and a blurred edge loses nothing by being made small.
SOFT_WORK_SIDE = 448


def soft_mask(mask: Image.Image) -> Image.Image:
    """The mask grown a little and blurred at the edge, so the repainted area fades
    into the picture instead of ending on a line. The amounts were measured on a
    ~900 px image and go with the image's size."""
    work = mask
    if min(mask.size) > SOFT_WORK_SIDE:
        factor = SOFT_WORK_SIDE / min(mask.size)
        work = mask.resize((round(mask.width * factor), round(mask.height * factor)),
                           Image.Resampling.BILINEAR)
    scale = min(work.size) / 896
    grow, blur = round(SOFT_GROW * scale), SOFT_BLUR * scale
    grown = work.filter(ImageFilter.MaxFilter(grow * 2 + 1)) if grow else work
    soft = grown.filter(ImageFilter.GaussianBlur(blur))
    return soft if soft.size == mask.size else soft.resize(mask.size, Image.Resampling.BICUBIC)


def masked_image(image_path: str, mask_file: Path | Image.Image, *, soft: bool = True) -> bytes:
    """Image and mask as one PNG for ComfyUI's `LoadImage`: that node reads the mask
    from the alpha channel, where a transparent pixel is one to repaint. The mask is a
    file, or a picture already open (one arthouse found rather than the user painted)."""
    with Image.open(image_path) as img:
        rgba = img.convert("RGBA")
        if isinstance(mask_file, Image.Image):
            grey = mask_file.convert("L").resize(rgba.size)
        else:
            with Image.open(mask_file) as mask:
                grey = mask.convert("L").resize(rgba.size)
        alpha = (soft_mask(grey) if soft else grey).point(lambda v: 255 - v)
        rgba.putalpha(alpha)
        buffer = io.BytesIO()
        rgba.save(buffer, format="PNG")
        return buffer.getvalue()
