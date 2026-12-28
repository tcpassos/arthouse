"""How an image or a video was made, as Civitai names it.

Civitai lists one technique for an uploaded file (controlnet, img2img, ...). It takes it
from the `workflow` its metadata names (see `pnginfo.compose`), a key `base:variant`: the
technique called like the variant, else the one called like the base. Its Remix button
reads the same key, and drops a variant that the model does not have there.
"""
from __future__ import annotations

from collections.abc import Collection
from typing import Any

from arthouse import modelpkg

TEXT_TO_IMAGE = "txt2img"
CONTROLNET = "txt2img:controlnet"
IMAGE_TO_IMAGE = "img2img"
INPAINTING = "img2img:inpainting"
TEXT_TO_VIDEO = "txt2vid"
IMAGE_TO_VIDEO = "img2vid"
REFERENCE_TO_VIDEO = "img2vid:ref2vid"
VIDEO_TO_VIDEO = "vid2vid"
ALL = frozenset({TEXT_TO_IMAGE, CONTROLNET, IMAGE_TO_IMAGE, INPAINTING, TEXT_TO_VIDEO,
                 IMAGE_TO_VIDEO, REFERENCE_TO_VIDEO, VIDEO_TO_VIDEO})


def of_image(pkg: modelpkg.ModelPackage, operation: str,
             control: dict[str, Any] | list[dict[str, Any]] | None) -> str:
    """The technique of a run of the image workflow. Civitai has none for a picture
    followed for its look, and files its own edits from a reference under img2img."""
    if operation in ("inpaint", modelpkg.EXPAND):
        return INPAINTING
    if operation in modelpkg.EDIT_KINDS or operation == modelpkg.INSTRUCT:
        return IMAGE_TO_IMAGE
    asked = control if isinstance(control, list) else [control] if control else []
    if not asked:
        return TEXT_TO_IMAGE
    shape = any(pkg.controls[one["kind"]].copies == "shape" for one in asked)
    return CONTROLNET if shape else IMAGE_TO_IMAGE


def of_video(taken: Collection[str], references: bool) -> str:
    """The technique of a workflow that made a video: `taken` is the types of the files
    it was given, `references` whether it followed pictures of elements."""
    if "video" in taken:
        return VIDEO_TO_VIDEO
    if references:
        return REFERENCE_TO_VIDEO
    return IMAGE_TO_VIDEO if "image" in taken else TEXT_TO_VIDEO
