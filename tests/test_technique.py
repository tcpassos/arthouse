"""How an image or a video was made, as Civitai names it."""
from __future__ import annotations

from pathlib import Path

import pytest

from arthouse.modelpkg import load_package
from arthouse.render import pnginfo, technique, videotag
from arthouse.render.generate import Generation

MODELS = Path(__file__).resolve().parents[1] / "models"
LOOK = {"character", "character_in_place", "style"}


@pytest.mark.parametrize("package", ["anima", "krea2"])
def test_what_a_control_copies_decides_the_technique(package):
    pkg = load_package(MODELS / package)
    for kind in pkg.controls:
        assert technique.of_image(pkg, "generate", {"kind": kind}) == (
            "img2img" if kind in LOOK else "txt2img:controlnet"), kind
    both = [{"kind": "character"}, {"kind": "lines"}]
    assert technique.of_image(pkg, "generate", both) == "txt2img:controlnet"


@pytest.mark.parametrize("operation, expected", [
    ("generate", "txt2img"), ("portrait", "txt2img"), ("inpaint", "img2img:inpainting"),
    ("expand", "img2img:inpainting"), ("redraw", "img2img"), ("instruct", "img2img"),
    ("upscale", "img2img")])
def test_the_operation_decides_it_without_a_control(operation, expected):
    assert technique.of_image(load_package(MODELS / "anima"), operation, None) == expected


@pytest.mark.parametrize("taken, references, expected", [
    ((), False, "txt2vid"), ({"audio"}, False, "txt2vid"), ({"image", "audio"}, False, "img2vid"),
    ((), True, "img2vid:ref2vid"), ({"video", "image"}, False, "vid2vid")])
def test_what_a_run_was_given_decides_a_videos(taken, references, expected):
    assert technique.of_video(taken, references) == expected


@pytest.mark.parametrize("key, written", [
    ("img2img", "workflow: img2img"), ("txt2img:controlnet", 'workflow: "txt2img:controlnet"')])
def test_the_text_names_it_and_reads_back(key, written):
    text = pnginfo.compose("a fox", None, {"steps": 4, "sampler_name": "euler"}, seed=1, width=8,
                           height=8, model=None, resources=[{"modelVersionId": 7}],
                           technique=key, engine="ComfyUI")
    assert f", engine: ComfyUI, {written}, Civitai resources: [" in text
    made = videotag.parse(text)
    assert (made["technique"], made["engine"]) == (key, "ComfyUI")


def test_an_uploaded_text_gives_only_what_arthouse_knows():
    made = videotag.parse("a\nSteps: 4, engine: ComfyUI, workflow: img2img:edit")
    assert "technique" not in made and made["engine"] == "ComfyUI"
    made = videotag.parse("a\nSteps: 4, engine: Other, workflow: img2vid")
    assert "technique" not in made and "engine" not in made


def _video_of(key: str | None) -> dict:
    return videotag.own(Generation(
        id="g", model="m", status="done", prompt_id="p", prompt="x", seed=1, size="", width=8,
        height=8, run={"files": [], "samplers": []}, technique=key))


def test_joined_videos_have_the_first_technique_known():
    made = videotag.merge([videotag.parse("mine\nSteps: 20"), _video_of(None),
                           _video_of("img2vid"), _video_of("vid2vid")])
    assert (made["technique"], made["engine"]) == ("img2vid", "ComfyUI")
    assert "engine" not in videotag.merge([videotag.parse("mine\nSteps: 20")])
