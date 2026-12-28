"""`show_images`: finished images shown in the chat; where arthouse has no public
address (on the user's computer), the whole pictures go in the result."""
from __future__ import annotations

import base64
import io
import json
import os

import pytest
from mcp import Client
from PIL import Image

from arthouse import server
from tests.test_compare import _image
from tests.test_player import UI, public  # noqa: F401  (a fixture)
from tests.test_run_workflow import comfy  # noqa: F401  (a fixture)

pytestmark = pytest.mark.asyncio


async def test_one_image_goes_whole_in_the_result(comfy):  # noqa: F811
    """Without a public address the whole picture goes in the result (`full`): every
    chat program hands the page what a tool returned."""
    gen_id = _image(96)
    async with Client(server.mcp, extensions=[UI]) as client:
        result = await client.call_tool("show_images", {"generation_ids": [gen_id]})
    config = result.meta["mcp-media"]
    assert config["kind"] == "gallery" and len(config["items"]) == 1
    item = config["items"][0]
    assert "src" not in item and "resource" not in item and "download" not in item
    assert item["thumb"].startswith("data:image/webp;base64,") and item["width"] == 96
    assert item["full"].startswith("data:image/webp;base64,")
    with Image.open(io.BytesIO(base64.b64decode(item["full"].split(",", 1)[1]))) as whole:
        assert whole.size == (96, 96), "at its own size"
    told = json.loads(result.content[0].text)
    assert told["status"] == "showing" and told["images"]["1"]["image_path"].endswith(".png")
    assert "data:image" not in result.content[0].text, "the bytes are for the page, not the model"


async def test_a_grid_by_link_carries_thumbnails(comfy, public, monkeypatch):  # noqa: F811
    monkeypatch.setattr(server, "_page_seen", lambda ctx, kind: True)  # links only for the fallback
    ids = [_image(64, seed=n) for n in range(5)]
    result = server.show_images(ids, title="Hoje")
    config = result.meta["mcp-media"]
    assert config["title"] == "Hoje" and len(config["items"]) == 5
    assert all(item["src"].startswith("https://pod.test/") and item["thumb"] for item in config["items"])
    assert all(item["download"] == item["src"] + "&download=1" for item in config["items"])
    told = json.loads(result.content[0].text)
    assert "pod.test" not in result.content[0].text and "call compare_images with those" in told["next"]


async def test_refusals(comfy):  # noqa: F811
    assert server.show_images([]).is_error
    assert server.show_images(["nope"]).is_error
    assert server.show_images([_image(), _image()], labels=["a"]).is_error
    ids = [_image(16, seed=n) for n in range(26)]
    told = json.loads(server.show_images(ids).content[0].text)
    assert len(told["images"]) == 24 and "left_out" in told


async def test_only_images_in_the_images_folder_go_whole(comfy, tmp_path):  # noqa: F811
    gen_id = _image(32)
    cfg = server.settings()
    gen = server.gen_mod.load_generation(cfg.generations_dir, gen_id)
    outside = tmp_path / "outside.png"
    Image.new("RGB", (8, 8)).save(outside)
    server.gen_mod.save_generation(cfg.generations_dir, gen.model_copy(update={"images": [str(outside)]}))
    item = server.show_images([gen_id]).meta["mcp-media"]["items"][0]
    assert "full" not in item, "outside the folder: the small copy only"
    # A link inside the folder that points out of it is refused too.
    link = cfg.images_dir / "link.png"
    os.symlink(outside, link)
    server.gen_mod.save_generation(cfg.generations_dir, gen.model_copy(update={"images": [str(link)]}))
    assert "full" not in server.show_images([gen_id]).meta["mcp-media"]["items"][0]


async def test_a_small_jpeg_goes_as_it_is(comfy):  # noqa: F811
    gen_id = _image(40)
    cfg = server.settings()
    gen = server.gen_mod.load_generation(cfg.generations_dir, gen_id)
    jpeg = cfg.images_dir / f"{gen_id}.jpg"
    Image.new("RGB", (40, 20)).save(jpeg, format="JPEG")
    server.gen_mod.save_generation(cfg.generations_dir, gen.model_copy(update={"images": [str(jpeg)]}))
    full = server.show_images([gen_id]).meta["mcp-media"]["items"][0]["full"]
    assert full == "data:image/jpeg;base64," + base64.b64encode(jpeg.read_bytes()).decode()


async def test_whole_pictures_go_as_far_as_the_budget_allows(comfy, monkeypatch):  # noqa: F811
    ids = [_image(96, seed=n) for n in range(3)]
    items = server.show_images(ids).meta["mcp-media"]["items"]
    assert all("full" in item for item in items)
    monkeypatch.setattr(server, "INLINE_TOTAL", len(items[0]["full"]) * 2 + 10)
    items = server.compare_images(ids).meta["mcp-media"]["items"]
    assert ["full" in item for item in items] == [True, True, False]
    assert items[2]["thumb"], "the rest go with their small copy"


async def test_no_whole_picture_with_a_link(comfy, public):  # noqa: F811
    item = server.show_images([_image(32)]).meta["mcp-media"]["items"][0]
    assert "full" not in item and item["src"].startswith("https://pod.test/")


def _next(gen, pages) -> str:
    return json.loads(server._report(gen, pages=pages)[0]).get("next", "")


@pytest.mark.parametrize("linked", [False, True])
async def test_a_chat_with_pages_is_always_sent_to_one(comfy, request, linked):  # noqa: F811
    """With an address or without: the same page either way."""
    if linked:
        request.getfixturevalue("public")
    gen = server.gen_mod.load_generation(server.settings().generations_dir, _image(32))
    assert f'show_images with ["{gen.id}"]' in _next(gen, True)
    edited = gen.model_copy(update={"source_id": "x", "operation": "upscale"})
    assert f'compare_images with ["x", "{gen.id}"]' in _next(edited, True)
    board = _next(gen.model_copy(update={"operation": server.BOARD}), True)
    assert board.startswith(server._BOARD_NEXT) and "show_images" in board


async def test_a_chat_without_pages_gets_the_link_or_the_path(comfy, request):  # noqa: F811
    gen = server.gen_mod.load_generation(server.settings().generations_dir, _image(32))
    assert "image_path" in _next(gen, False) and "show_images" not in _next(gen, False)
    request.getfixturevalue("public")
    assert "![](image_url)" in _next(gen, False) and "show_images" not in _next(gen, False)


async def test_what_the_person_has_seen_is_not_shown_again(comfy):  # noqa: F811
    gen = server.gen_mod.load_generation(server.settings().generations_dir, _image(32))
    async with Client(server.mcp, extensions=[UI]) as client:
        again = await client.call_tool("get_generation", {"generation_id": gen.id})
    assert "next" not in json.loads(again.content[0].text), "picked back up to work from"
    assert not _next(gen.model_copy(update={"operation": server.SKETCH}), True)


async def test_a_workflow_that_makes_an_image_says_how_to_show_it(comfy):  # noqa: F811
    gen = server.gen_mod.load_generation(server.settings().generations_dir, _image(32))
    made = gen.model_copy(update={"workflow": "angle"})
    for kwargs, shown in (({"first": True}, True), ({"unseen": True}, True), ({}, False)):
        told = json.loads((await server._workflow_report(made, player=True, **kwargs))[0])
        assert ("show_images" in told.get("next", "")) is shown


async def test_a_repeated_id_keeps_its_first_label(comfy):  # noqa: F811
    a, b = _image(16), _image(16, seed=2)
    result = server.show_images([a, b, a], labels=["A", "B", "again"])
    assert [item["label"] for item in result.meta["mcp-media"]["items"]] == ["A", "B"]
    pair = server.compare_images([a, b, a], labels=["A", "B", "again"])
    assert not pair.is_error and len(pair.meta["mcp-media"]["items"]) == 2


async def test_a_cmyk_jpeg_goes_whole(comfy):  # noqa: F811
    gen_id = _image(16)
    cfg = server.settings()
    gen = server.gen_mod.load_generation(cfg.generations_dir, gen_id)
    jpeg = cfg.images_dir / f"{gen_id}-cmyk.jpg"
    Image.new("CMYK", (16, 16)).save(jpeg, format="JPEG")
    server.gen_mod.save_generation(cfg.generations_dir, gen.model_copy(update={"images": [str(jpeg)]}))
    assert server.show_images([gen_id]).meta["mcp-media"]["items"][0]["full"].startswith("data:image/jpeg")


async def test_an_image_whose_file_is_gone_is_told_not_crashed(comfy):  # noqa: F811
    kept, gone = _image(16), _image(16)
    cfg = server.settings()
    os.remove(server.gen_mod.load_generation(cfg.generations_dir, gone).images[0])
    for result in (server.show_images([kept, gone]), server.compare_images([kept, gone])):
        assert result.is_error and gone in result.content[0].text and "cannot be read" in result.content[0].text


async def test_what_the_model_read_goes_with_each_picture(comfy):  # noqa: F811
    made = _image(64, prompt="a cat on a mat", prompt_id="p1")
    cut = _image(64, prompt="a cat on a mat", prompt_id="p2", operation="cutout", source_id=made)
    imported = _image(64, prompt="", prompt_id="")
    config = server.show_images([made, cut, imported]).meta["mcp-media"]
    first, second, third = config["items"]
    assert first["details"] == [{"text": "a cat on a mat", "title": {"en": "Prompt", "pt-BR": "Prompt"}}]
    note = second["details"][0]
    assert note["note"] == {"en": "from the source", "pt-BR": "da origem"}
    assert made in note["note_title"]["en"] and note["note_title"]["pt-BR"].startswith("Esta imagem foi feita de ")
    assert "details" not in third
    told = json.loads((await server.get_generation(cut))[0])
    assert told["model_read"][0]["text"] == "a cat on a mat" and made in told["model_read"][0]["from"]


async def test_the_settings_go_with_each_picture_after_what_the_model_read(comfy):  # noqa: F811
    run = {"files": [{"kind": "model", "name": "anima-turbo-v1.2b.safetensors"},
                     {"kind": "lora", "name": "styles/ink.safetensors", "strength": 0.8}],
           "samplers": [{"steps": 8, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "seed": 42}]}
    made = _image(64, prompt="a cat on a mat", prompt_id="p1", run=run, width=64, height=64)
    cut = _image(64, prompt="a cat on a mat", prompt_id="p2", operation="cutout", source_id=made,
                 run={"files": [], "samplers": []})
    imported = _image(64, prompt="", prompt_id="")
    first, second, third = server.show_images([made, cut, imported]).meta["mcp-media"]["items"]
    settings = first["details"][-1]
    assert settings["title"] == {"en": "Settings", "pt-BR": "Parâmetros"}
    assert settings["fields"][:2] == [
        {"label": {"en": "Model", "pt-BR": "Modelo"}, "value": "anima-turbo-v1.2b"},
        {"label": {"en": "LoRA", "pt-BR": "LoRA"}, "value": "ink", "aside": "0.8"}]
    assert {"label": {"en": "Seed", "pt-BR": "Seed"}, "value": "42"} in settings["fields"]
    from_source = second["details"][-1]
    assert from_source["fields"] == settings["fields"] and from_source["note"]["pt-BR"] == "da origem"
    assert made in from_source["note_title"]["en"]
    assert "details" not in third


async def test_an_old_video_with_no_recorded_run_has_no_settings_and_lends_none(comfy):  # noqa: F811
    picture = _image(64, prompt="a cat", prompt_id="p1",
                     run={"files": [{"kind": "model", "name": "a.safetensors"}], "samplers": []})
    video = server.gen_mod.Generation(id="old-video", model="wan22", workflow="image_to_video", status="done",
                                      prompt_id="p2", prompt="walks", seed=0, size="", width=64, height=64,
                                      source_id=picture)
    upscaled = _image(128, prompt="a cat", prompt_id="p3", operation="upscale", source_id=picture,
                      run={"files": [], "samplers": []}, width=128, height=128)
    assert server._settings_detail(video, "video") is None
    rows = server._settings_detail(server.gen_mod.load_generation(server.settings().generations_dir, upscaled), "image")
    assert {"label": {"en": "Size", "pt-BR": "Tamanho"}, "value": "128 \u00d7 128"} in rows["fields"]


async def test_scene_pictures_go_to_the_page_too(comfy, monkeypatch):  # noqa: F811
    from arthouse import elements_server, scenes
    scene = scenes.Scene(id="scene-test-0001", model="wan22", blocks=[scenes.Block(
        id="a", kind="gen", prompt="p", start="abc123def456",
        keyframes=[scenes.Keyframe(generation_id="abc123def456", text="p", package="anima", used=[])])])
    assert elements_server._keyframe_next(scene, 0, [], None).startswith("Show the picture")
    monkeypatch.setattr(server, "_offers_pages", lambda ctx: True)
    assert 'show_images with ["abc123def456"]' in elements_server._keyframe_next(scene, 0, [], None)
