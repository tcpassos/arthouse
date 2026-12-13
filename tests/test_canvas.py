"""The mask canvas: the mask kept from what the page sends, and what ComfyUI is given."""
from __future__ import annotations

import io

import pytest
from PIL import Image

from arthouse import canvas


def _picture(tmp_path, size=(896, 1152)):
    path = tmp_path / "picture.png"
    Image.new("RGB", size, (40, 90, 160)).save(path)
    return str(path)


def test_strokes_are_drawn_at_the_image_size(tmp_path):
    # Canvas is 796 wide for an 896 wide image: canvas (398, 512) is the image's middle.
    stored = canvas.save_mask(tmp_path, "gen1", _picture(tmp_path), "80:300,512 500,512")
    with Image.open(stored["mask_path"]) as mask:
        assert mask.size == (896, 1152)
        assert mask.getpixel((448, 576)) == 255
        assert mask.getpixel((448, 576 + 40)) == 255     # within half the brush width
        assert mask.getpixel((448, 576 + 60)) == 0
        assert mask.getpixel((10, 10)) == 0
    assert 0 < stored["painted_percent"] < 20


def test_a_tap_paints_a_dot_and_an_eraser_stroke_removes(tmp_path):
    picture = _picture(tmp_path)
    canvas.save_mask(tmp_path, "gen1", picture, "100:400,500")
    with Image.open(canvas.mask_path(tmp_path, "gen1")) as mask:
        assert mask.getpixel((450, 563)) == 255
    canvas.save_mask(tmp_path, "gen1", picture, "100:200,500 600,500;40e:400,500")
    with Image.open(canvas.mask_path(tmp_path, "gen1")) as mask:
        assert mask.getpixel((450, 563)) == 0            # erased middle
        assert mask.getpixel((250, 563)) == 255


@pytest.mark.parametrize("bad", ["   ", "abc", "50:1,2;", "50:1,2 3", "0:5,5",
                                 "50:99999,5", "5000:5,5", "50e:400,500"])
def test_strokes_that_cannot_be_drawn_are_refused(tmp_path, bad):
    with pytest.raises(canvas.MaskError):
        canvas.save_mask(tmp_path, "gen1", _picture(tmp_path), bad)


def test_empty_strokes_take_the_mask_away(tmp_path):
    picture = _picture(tmp_path)
    canvas.save_mask(tmp_path, "gen1", picture, "100:400,500")
    assert canvas.kept_strokes(tmp_path, "gen1") == "100:400,500"
    assert canvas.save_mask(tmp_path, "gen1", picture, "")["painted_percent"] == 0
    assert not canvas.mask_path(tmp_path, "gen1").exists() and canvas.kept_strokes(tmp_path, "gen1") == ""


def test_a_very_long_stroke_list_is_refused(tmp_path):
    with pytest.raises(canvas.MaskError, match="too much"):
        canvas.save_mask(tmp_path, "gen1", _picture(tmp_path), "9:" + " ".join(["5,5"] * 16000))


@pytest.mark.parametrize("bad", ["../x", "a/b", "", "x" * 65])
def test_generation_id_cannot_leave_the_masks_folder(tmp_path, bad):
    with pytest.raises(canvas.MaskError):
        canvas.mask_path(tmp_path, bad)


def test_comfyui_gets_the_painted_area_as_transparent(tmp_path):
    picture = _picture(tmp_path)
    canvas.save_mask(tmp_path, "gen1", picture, "80:300,512 500,512")
    data = canvas.masked_image(picture, canvas.mask_path(tmp_path, "gen1"))
    with Image.open(io.BytesIO(data)) as rgba:
        assert rgba.mode == "RGBA" and rgba.size == (896, 1152)
        assert rgba.getpixel((448, 576))[3] == 0         # LoadImage repaints alpha 0
        assert rgba.getpixel((10, 10)) == (40, 90, 160, 255)
        # The edge fades: just outside the painted stroke is partly repainted.
        assert 0 < rgba.getpixel((448, 576 + 60))[3] < 255
    hard = canvas.masked_image(picture, canvas.mask_path(tmp_path, "gen1"), soft=False)
    with Image.open(io.BytesIO(hard)) as rgba:
        assert rgba.getpixel((448, 576 + 60))[3] == 255


def test_areas_and_invert_are_drawn_too(tmp_path):
    # A rectangle over the top left of the canvas, then everything but it.
    stored = canvas.save_mask(tmp_path, "gen1", _picture(tmp_path), "a:0,0 398,0 398,512 0,512;i")
    with Image.open(stored["mask_path"]) as mask:
        assert mask.getpixel((100, 100)) == 0 and mask.getpixel((800, 1000)) == 255
    assert 70 < stored["painted_percent"] < 80


def test_a_large_mask_is_softened_quickly():
    import time

    from PIL import Image, ImageDraw

    mask = Image.new("L", (2048, 2048), 0)
    ImageDraw.Draw(mask).ellipse((600, 600, 1200, 1200), fill=255)
    started = time.perf_counter()
    soft = canvas.soft_mask(mask)
    assert time.perf_counter() - started < 2.0
    assert soft.size == mask.size
    assert soft.getpixel((900, 900)) == 255 and soft.getpixel((100, 100)) == 0
    assert 0 < soft.getpixel((570, 900)) < 255      # just outside the painted edge
