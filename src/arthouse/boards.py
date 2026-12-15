"""A board: several finished images laid out in one picture, numbered, for a series of
scenes (a story, a storyboard, a character in several places) to download or post in
one go. Built with Pillow alone, on arthouse's side: no ComfyUI and no model."""
from __future__ import annotations

import math
import unicodedata
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

#: How many images one board takes.
MOST = 24
LEAST = 2
#: The longest side the board may have, and the tallest a row of images may be.
MAX_SIDE = 4096
MAX_ROW_HEIGHT = 768
#: Space between images and around the edge, and the colour behind them.
GAP = 16
BACKGROUND = (24, 24, 27)
TEXT = (235, 235, 240)


class BoardError(ValueError):
    """The images cannot be laid out as asked."""


def columns_for(count: int) -> int:
    """How many images a row holds when the caller does not say: at most four, in as
    few rows as that allows, as even as they can be (10 is 4, 3, 3)."""
    rows = math.ceil(count / 4)
    return math.ceil(count / rows)


#: Fonts with accents and more, tried in order: Pillow finds a bare name in the
#: system's font folders (Windows, macOS, most Linux desktops and many images).
FONTS = ("DejaVuSans.ttf", "NotoSans-Regular.ttf", "arial.ttf", "Arial.ttf",
         "segoeui.ttf", "LiberationSans-Regular.ttf", "Helvetica.ttc")


def _font(size: int) -> tuple[ImageFont.ImageFont | ImageFont.FreeTypeFont, bool]:
    """A font for the captions, and whether it draws more than ASCII. Pillow's own font
    has ASCII only: with it, accents are dropped rather than drawn as boxes."""
    for name in FONTS:
        try:
            return ImageFont.truetype(name, size), True
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size), False  # Pillow 10.1 and later
    except TypeError:
        return ImageFont.load_default(), False


def _ascii(text: str) -> str:
    """`text` with accents dropped and anything else outside ASCII as "?"."""
    plain = unicodedata.normalize("NFKD", text)
    return "".join(c for c in plain if not unicodedata.combining(c)).encode(
        "ascii", "replace").decode("ascii")


def _flat(img: Image.Image) -> Image.Image:
    """The picture as RGB, with any transparency laid over the board's background
    (a cut-out shows its subject, not the colour hidden under the clear part)."""
    if img.mode in ("RGBA", "LA", "PA", "P") and (img.mode != "P" or "transparency" in img.info):
        rgba = img.convert("RGBA")
        base = Image.new("RGB", rgba.size, BACKGROUND)
        base.paste(rgba, mask=rgba.getchannel("A"))
        return base
    return img.convert("RGB") if img.mode != "RGB" else img.copy()


def compose(paths: list[str | Path], labels: list[str | None] | None = None,
            columns: int | None = None) -> Image.Image:
    """The images at `paths`, in order, in rows of `columns`, each row scaled to one
    height and centred, each image with its number (and its label, when given) under it.
    Raises BoardError."""
    count = len(paths)
    if not LEAST <= count <= MOST:
        raise BoardError(f"give {LEAST} to {MOST} images")
    if labels is not None and len(labels) != count:
        raise BoardError("give one label per image, or none")
    columns = columns_for(count) if columns is None else columns
    if not 1 <= columns <= count:
        raise BoardError(f"columns must be 1 to {count}")
    pictures: list[Image.Image] = []
    try:
        for path in paths:
            with Image.open(path) as img:
                img.load()
                pictures.append(_flat(img))
    except OSError as exc:
        raise BoardError(f"an image could not be read: {exc}") from None
    rows = [pictures[start:start + columns] for start in range(0, count, columns)]
    labels = [" ".join(str(label).split())[:60] if label else None for label in labels] \
        if labels else None
    caption = 44
    # One height for every row, as large as the longest side allows: the widest row sets it.
    widest = max(sum(p.width / p.height for p in row) for row in rows)
    height = min(MAX_ROW_HEIGHT, math.floor((MAX_SIDE - GAP * (columns + 1)) / widest))
    height = min(height, (MAX_SIDE - GAP * (len(rows) + 1)) // len(rows) - caption)

    def scale(p: Image.Image, h: int) -> tuple[int, int]:
        return max(1, math.floor(p.width * h / p.height)), h

    def full_width(h: int) -> int:
        return max(sum(scale(p, h)[0] for p in row) + GAP * (len(row) - 1)
                   for row in rows) + 2 * GAP

    while height >= 64 and full_width(height) > MAX_SIDE:
        height -= 1
    if height < 64:
        raise BoardError(
            "these images do not fit on one board at a readable size: use fewer images, "
            "or more columns when the images are tall and narrow, fewer when they are wide")
    scaled = [[p.resize(scale(p, height), Image.Resampling.LANCZOS) for p in row]
              for row in rows]
    row_widths = [sum(p.width for p in row) + GAP * (len(row) - 1) for row in scaled]
    width = max(row_widths) + 2 * GAP
    board = Image.new("RGB", (width, len(rows) * (height + caption) + GAP * (len(rows) + 1)),
                      BACKGROUND)
    draw = ImageDraw.Draw(board)
    font, wide_glyphs = _font(22)
    dots = "…" if wide_glyphs else "..."
    number = 0
    y = GAP
    for row, row_width in zip(scaled, row_widths):
        x = (width - row_width) // 2
        for picture in row:
            board.paste(picture, (x, y))
            label = labels[number] if labels else None
            number += 1
            head = f"{number}"
            if label:
                label = label if wide_glyphs else _ascii(label)
                # Cut the label, never the number, to the width of the image above it.
                while label and draw.textlength(f"{head}  {label}", font=font) > picture.width:
                    label = label[:-len(dots) - 1] + dots if len(label) > len(dots) + 1 else ""
            text = f"{head}  {label}" if label else head
            draw.text((x + 2, y + height + 8), text, fill=TEXT, font=font)
            x += picture.width + GAP
        y += height + caption + GAP
    return board
