"""`show_images` and the image resource: finished images shown in the chat where
arthouse has no public address (on the user's computer), as bytes the page reads."""
from __future__ import annotations

import base64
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


async def test_one_image_as_bytes_and_read_back(comfy):  # noqa: F811
    gen_id = _image(96)
    async with Client(server.mcp, extensions=[UI]) as client:
        result = await client.call_tool("show_images", {"generation_ids": [gen_id]})
        config = result.meta["mcp-media"]
        assert config["kind"] == "gallery" and len(config["items"]) == 1
        item = config["items"][0]
        assert item["resource"] == f"arthouse://image/{gen_id}" and "src" not in item
        assert item["thumb"].startswith("data:image/webp;base64,") and item["width"] == 96
        told = json.loads(result.content[0].text)
        assert told["status"] == "showing" and told["images"]["1"]["image_path"].endswith(".png")
        assert "thumb" not in result.content[0].text, "the bytes are for the page, not the model"
        read = await client.read_resource(item["resource"])
    contents = read.contents[0]
    assert contents.mime_type == "image/png"
    path = server.gen_mod.load_generation(server.settings().generations_dir, gen_id).images[0]
    with open(path, "rb") as handle:
        assert base64.b64decode(contents.blob) == handle.read()


async def test_a_grid_by_link_carries_thumbnails(comfy, public, monkeypatch):  # noqa: F811
    monkeypatch.setattr(server, "_page_seen", lambda ctx, kind: True)  # links only for the fallback
    ids = [_image(64, seed=n) for n in range(5)]
    result = server.show_images(ids, title="Hoje")
    config = result.meta["mcp-media"]
    assert config["title"] == "Hoje" and len(config["items"]) == 5
    assert all(item["src"].startswith("https://pod.test/") and item["thumb"] for item in config["items"])
    told = json.loads(result.content[0].text)
    assert "pod.test" not in result.content[0].text and "compare a few right there" in told["next"]


async def test_refusals(comfy):  # noqa: F811
    assert server.show_images([]).is_error
    assert server.show_images(["nope"]).is_error
    assert server.show_images([_image(), _image()], labels=["a"]).is_error
    ids = [_image(16, seed=n) for n in range(26)]
    told = json.loads(server.show_images(ids).content[0].text)
    assert len(told["images"]) == 24 and "left_out" in told


async def test_the_resource_reads_only_finished_images_in_the_images_folder(comfy, tmp_path):  # noqa: F811
    from mcp.server.mcpserver.exceptions import ResourceError

    for bad in ("../../etc/passwd", "nope"):
        with pytest.raises(ResourceError):
            server.image_bytes(bad)
    gen_id = _image(32)
    cfg = server.settings()
    gen = server.gen_mod.load_generation(cfg.generations_dir, gen_id)
    outside = tmp_path / "outside.png"
    Image.new("RGB", (8, 8)).save(outside)
    server.gen_mod.save_generation(cfg.generations_dir, gen.model_copy(update={"images": [str(outside)]}))
    with pytest.raises(ResourceError, match="images folder"):
        server.image_bytes(gen_id)
    # A link inside the folder that points out of it is refused too.
    link = cfg.images_dir / "link.png"
    os.symlink(outside, link)
    server.gen_mod.save_generation(cfg.generations_dir, gen.model_copy(update={"images": [str(link)]}))
    with pytest.raises(ResourceError, match="images folder"):
        server.image_bytes(gen_id)


async def test_a_jpeg_is_sent_as_png(comfy):  # noqa: F811
    gen_id = _image(40)
    cfg = server.settings()
    gen = server.gen_mod.load_generation(cfg.generations_dir, gen_id)
    jpeg = cfg.images_dir / f"{gen_id}.jpg"
    Image.new("RGB", (40, 20)).save(jpeg, format="JPEG")
    server.gen_mod.save_generation(cfg.generations_dir, gen.model_copy(update={"images": [str(jpeg)]}))
    assert server.image_bytes(gen_id)[:8] == b"\x89PNG\r\n\x1a\n"


async def test_a_render_tells_a_chat_with_pages_to_show_it(comfy):  # noqa: F811
    gen = server.gen_mod.load_generation(server.settings().generations_dir, _image(32))
    assert json.loads(server._report(gen, show=True)[0])["next"].startswith("Call show_images")
    assert "next" not in json.loads(server._report(gen)[0])
    edited = gen.model_copy(update={"source_id": "x", "operation": "upscale"})
    assert "compare_images" in json.loads(server._report(edited, compare=True, show=True)[0])["next"]


async def test_with_a_link_a_render_is_left_to_markdown(comfy, public):  # noqa: F811
    gen = server.gen_mod.load_generation(server.settings().generations_dir, _image(32))
    summary = json.loads(server._report(gen, show=True)[0])
    assert "next" not in summary and summary["image_url"].startswith("https://pod.test/")


async def test_a_repeated_id_keeps_its_first_label(comfy):  # noqa: F811
    a, b = _image(16), _image(16, seed=2)
    result = server.show_images([a, b, a], labels=["A", "B", "again"])
    assert [item["label"] for item in result.meta["mcp-media"]["items"]] == ["A", "B"]
    pair = server.compare_images([a, b, a], labels=["A", "B", "again"])
    assert not pair.is_error and len(pair.meta["mcp-media"]["items"]) == 2


async def test_a_cmyk_jpeg_is_sent_as_png(comfy):  # noqa: F811
    gen_id = _image(16)
    cfg = server.settings()
    gen = server.gen_mod.load_generation(cfg.generations_dir, gen_id)
    jpeg = cfg.images_dir / f"{gen_id}-cmyk.jpg"
    Image.new("CMYK", (16, 16)).save(jpeg, format="JPEG")
    server.gen_mod.save_generation(cfg.generations_dir, gen.model_copy(update={"images": [str(jpeg)]}))
    assert server.image_bytes(gen_id)[:4] == b"\x89PNG"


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
