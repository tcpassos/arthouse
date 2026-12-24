"""Operations on an earlier image: repaint a marked area, redraw it, enlarge it, make
it wider or taller.

None of them has a workflow of its own. Each turns the package's filled `generate`
graph into what it needs, with ComfyUI core nodes only, at the places the package's
`anchors` name: the earlier image is encoded with the workflow's own VAE and takes the
place of the empty latent, and the sampler redoes `strength` of it.

`inpaint` also tells the sampler to change only the marked part and pastes the result
over the original, so nothing outside the mask moves, not even by the small amount a
trip through the VAE costs. The mask comes with a soft edge (see `canvas.soft_mask`);
`DifferentialDiffusion` makes the sampler follow that edge gradually, which is what
removes the seam.

`upscale` enlarges the image. Where the package names an upscale model, the image is
enlarged by it and resized to the size asked (see `upscale_graph`), with no sampler, so
the picture stays as it was; with a strength it is then also redrawn like `redraw`
(the model's enlargement goes in where the image is loaded, see `apply`). Without one,
it is `redraw` at a low strength on the image resized beforehand (see `enlarged`).

`expand` is `inpaint` on a larger canvas (see `expanded`): the new area is the mask,
at full strength, and the old picture is pasted back as it was.

`cutout` is the one that is not built on `generate` at all: a graph of its own (see
`cutout_graph`) finds the subject and saves the picture with the rest transparent.

`instruct` is the one that is not core nodes: the package names the file and the nodes
that change an image by a written instruction, and they are placed as a control's are.
"""
from __future__ import annotations

import io
from typing import Any

from PIL import Image, ImageChops, ImageFilter

from arthouse.modelpkg import Anchors
from arthouse.render import control, library, slots

#: Sides of an enlarged image are multiples of this, as the image models expect.
SIDE_STEP = 16


#: The sides `expand` can grow, how much of the picture each adds, and how far into
#: the old picture the new paint fades (the old pixels come back whole past that).
SIDES = ("left", "right", "top", "bottom")
EXPAND_PART = 0.3
EXPAND_BLEND = 64
#: The operations that repaint what the uploaded image's alpha channel marks.
MASKED = ("inpaint", "expand")


#: The ComfyUI nodes `cutout_graph` uses. They come with ComfyUI itself.
CUTOUT_NODES = ("LoadBackgroundRemovalModel", "RemoveBackground", "InvertMask",
                "JoinImageWithAlpha")


def cutout_graph(image_name: str, file: str) -> dict:
    """The whole graph of a `cutout`: the uploaded image `image_name` saved again with
    everything but its subject transparent. `file` is the model that finds the
    subject. `JoinImageWithAlpha` takes what is opaque, so the mask is turned over."""
    return {
        "1": {"class_type": "LoadImage", "inputs": {"image": image_name}},
        "2": {"class_type": "LoadBackgroundRemovalModel", "inputs": {"bg_removal_name": file}},
        "3": {"class_type": "RemoveBackground",
              "inputs": {"bg_removal_model": ["2", 0], "image": ["1", 0]}},
        "4": {"class_type": "InvertMask", "inputs": {"mask": ["3", 0]}},
        "5": {"class_type": "JoinImageWithAlpha", "inputs": {"image": ["1", 0], "alpha": ["4", 0]}},
        "6": {"class_type": "SaveImage", "inputs": {"images": ["5", 0], "filename_prefix": "arthouse"}},
    }


#: The ComfyUI nodes an upscale model takes. They come with ComfyUI itself.
UPSCALER_NODES = ("UpscaleModelLoader", "ImageUpscaleWithModel", "ImageScale")


def _model_enlarged(graph: dict, ids, image: list, file: str, size: tuple[int, int]) -> list:
    """Add to `graph` the upscale model `file` enlarging the picture at the wire `image`,
    then a resize to `size` (the model makes its own factor larger, `size` is what was
    asked). Returns the wire of the result."""
    loader, upscale, resize = next(ids), next(ids), next(ids)
    graph[loader] = {"class_type": "UpscaleModelLoader", "inputs": {"model_name": file}}
    graph[upscale] = {"class_type": "ImageUpscaleWithModel",
                      "inputs": {"upscale_model": [loader, 0], "image": image}}
    graph[resize] = {"class_type": "ImageScale",
                     "inputs": {"image": [upscale, 0], "upscale_method": "lanczos",
                                "width": size[0], "height": size[1], "crop": "disabled"}}
    return [resize, 0]


def upscale_graph(image_name: str, file: str, size: tuple[int, int]) -> dict:
    """The whole graph of an `upscale` with no redraw: the uploaded image `image_name`
    enlarged by the upscale model `file` and saved at `size`."""
    graph = {"1": {"class_type": "LoadImage", "inputs": {"image": image_name}}}
    ids = _fresh_ids(graph)
    out = _model_enlarged(graph, ids, ["1", 0], file, size)
    graph[next(ids)] = {"class_type": "SaveImage",
                                  "inputs": {"images": out, "filename_prefix": "arthouse"}}
    return graph


def check_strength(strength: float) -> float:
    if isinstance(strength, bool) or not 0.0 < float(strength) <= 1.0:
        raise ValueError("strength must be above 0 and at most 1")
    return float(strength)


def enlarged_size(size: tuple[int, int], scale: float, max_side: int) -> tuple[int, int]:
    """The size `upscale` makes of an image of `size`: `scale` times larger, held to
    `max_side` on the longest side. Raises ValueError when that is no larger."""
    factor = min(scale, max_side / max(size))
    width, height = (max(SIDE_STEP, round(side * factor / SIDE_STEP) * SIDE_STEP) for side in size)
    if width * height <= size[0] * size[1]:
        raise ValueError(f"the image is {size[0]}x{size[1]} already; this model's upscale "
                         f"stops at {max_side} on the longest side")
    return width, height


def enlarged(image_path: str, size: tuple[int, int]) -> bytes:
    """The image resized to `size`, as a PNG for ComfyUI's `LoadImage`."""
    with Image.open(image_path) as img:
        buffer = io.BytesIO()
        img.convert("RGB").resize(size, Image.Resampling.LANCZOS).save(buffer, format="PNG")
        return buffer.getvalue()


def _fresh_ids(graph: dict):
    numeric = [int(key) for key in graph if str(key).isdigit()]
    candidate = max(numeric, default=0)
    while True:
        candidate += 1
        if str(candidate) not in graph:
            yield str(candidate)


def apply(graph: dict, anchors: Anchors, kind: str, image_name: str, strength: float,
          upscaler: tuple[str, tuple[int, int]] | None = None) -> None:
    """Rewire the filled `generate` graph in place for the operation `kind` on the
    uploaded image `image_name`. For `inpaint` and `expand` that file carries the mask
    in its alpha channel (transparent is repainted). `upscaler` (an `upscale` only) is
    the upscale model's file and the size to make: the image is enlarged by it before
    the sampler redraws it."""
    strength = check_strength(strength)
    latent = library.require_wire(graph, anchors.latent)
    model = library.require_wire(graph, anchors.model)
    vae_node, vae_input = library.require_wire(graph, anchors.vae)
    image = library.require_wire(graph, anchors.image)
    ids = _fresh_ids(graph)
    load, encode = next(ids), next(ids)
    graph[load] = {"class_type": "LoadImage", "inputs": {"image": image_name}}
    pixels = [load, 0]
    if upscaler is not None:
        pixels = _model_enlarged(graph, ids, pixels, *upscaler)
    graph[encode] = {"class_type": "VAEEncode",
                     "inputs": {"pixels": pixels, "vae": graph[vae_node]["inputs"][vae_input]}}
    source = [encode, 0]
    if kind in MASKED:
        masked, gradual, paste = next(ids), next(ids), next(ids)
        graph[masked] = {"class_type": "SetLatentNoiseMask",
                         "inputs": {"samples": source, "mask": [load, 1]}}
        source = [masked, 0]
        graph[gradual] = {"class_type": "DifferentialDiffusion",
                          "inputs": {"model": graph[model[0]]["inputs"][model[1]]}}
        graph[model[0]]["inputs"][model[1]] = [gradual, 0]
        graph[paste] = {"class_type": "ImageCompositeMasked",
                        "inputs": {"destination": [load, 0],
                                   "source": graph[image[0]]["inputs"][image[1]],
                                   "mask": [load, 1], "x": 0, "y": 0, "resize_source": False}}
        graph[image[0]]["inputs"][image[1]] = [paste, 0]
    graph[latent[0]]["inputs"][latent[1]] = source
    slots.apply(graph, slots.resolve(graph, "anchors.denoise", anchors.denoise), strength)


def expansion(size: tuple[int, int], sides: list[str]) -> tuple[int, int, int, int]:
    """How many pixels `expand` adds on the left, top, right and bottom of an image of
    `size`: `EXPAND_PART` of that dimension for each side asked, on the models' grid."""
    if not sides or isinstance(sides, str):
        raise ValueError(f"'sides' says where the image grows: a list of {', '.join(SIDES)}")
    unknown = [side for side in sides if side not in SIDES]
    if unknown:
        raise ValueError(f"unknown side '{unknown[0]}'. Allowed: {', '.join(SIDES)}")
    if size[0] % SIDE_STEP or size[1] % SIDE_STEP:
        raise ValueError(f"this image is {size[0]}x{size[1]}; expand needs sides that are "
                         f"multiples of {SIDE_STEP}")
    wide, high = (max(SIDE_STEP, round(side * EXPAND_PART / SIDE_STEP) * SIDE_STEP)
                  for side in size)
    return (wide if "left" in sides else 0, high if "top" in sides else 0,
            wide if "right" in sides else 0, high if "bottom" in sides else 0)


def _fade(length: int, before: int, after: int) -> Image.Image:
    """One line of the expand mask along a dimension of `length` old pixels with
    `before` and `after` new ones: 255 over the new, fading to 0 inside the old."""
    blend = min(EXPAND_BLEND, length // 2)
    line = [255] * before + [0] * length + [255] * after
    for step in range(blend):
        value = round(255 * (1 - (step + 1) / (blend + 1)))
        if before:
            line[before + step] = value
        if after:
            line[before + length - 1 - step] = value
    row = Image.new("L", (len(line), 1))
    row.putdata(line)
    return row


def expanded(image_path: str, pads: tuple[int, int, int, int]) -> bytes:
    """The image on a canvas grown by `pads` (left, top, right, bottom), as a PNG for
    ComfyUI's `LoadImage` with the area to paint in its alpha channel. The new area
    is all to paint and holds the picture's edge stretched out and blurred, which
    keeps its colours and none of its shapes: a model that paints over less than all
    of it (`strength` under 1) continues a shape it is given, and a head cut by the
    edge came back as a second head. The paint fades over a band inside the old
    picture, so there is no line where they meet."""
    left, top, right, bottom = pads
    with Image.open(image_path) as img:
        old = img.convert("RGB")
    width, height = old.width + left + right, old.height + top + bottom
    canvas = Image.new("RGB", (width, height))
    canvas.paste(old, (left, top))
    if left:
        canvas.paste(old.crop((0, 0, 1, old.height)).resize((left, old.height)), (0, top))
    if right:
        canvas.paste(old.crop((old.width - 1, 0, old.width, old.height))
                     .resize((right, old.height)), (left + old.width, top))
    if top:
        canvas.paste(canvas.crop((0, top, width, top + 1)).resize((width, top)), (0, 0))
    if bottom:
        last = top + old.height
        canvas.paste(canvas.crop((0, last - 1, width, last)).resize((width, bottom)), (0, last))
    canvas = canvas.filter(ImageFilter.GaussianBlur(max(pads) / 2))
    canvas.paste(old, (left, top))
    across = _fade(old.width, left, right).resize((width, height))
    down = _fade(old.height, top, bottom).rotate(-90, expand=True).resize((width, height))
    paint = ImageChops.lighter(across, down)
    canvas.putalpha(paint.point(lambda value: 255 - value))
    buffer = io.BytesIO()
    canvas.save(buffer, format="PNG")
    return buffer.getvalue()


def instruct(graph: dict, operation: Any, spec: Any, image_name: str, instruction: str,
             size: tuple[int, int], guide_name: str | None = None) -> None:
    """Rewire the filled `generate` graph in place to change the uploaded image
    `image_name` as `instruction` says. `spec` is the package's `Instruct`. The image
    is made again from nothing at its own `size`, with the earlier one as reference,
    so the size slots are set here and the prompt slot takes the instruction.
    `guide_name` is the uploaded guide of a pose, which `spec.pose` follows."""
    for name, value in (("width", size[0]), ("height", size[1]), ("positive", instruction)):
        slots.apply(graph, slots.resolve(graph, name, operation.slots[name]), value)
    control.apply(graph, spec, image_name, 1.0, operation=operation)
    if guide_name is not None:
        control.apply(graph, spec.pose, guide_name, spec.pose.strength, ready=True,
                      operation=operation)
