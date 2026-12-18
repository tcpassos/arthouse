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


async def test_a_grid_by_link_carries_thumbnails(comfy, public):  # noqa: F811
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


async def test_the_page_can_ask_a_tool_for_the_image(comfy):  # noqa: F811
    """The Code tab of the Claude app reads no resource but the page's: the page calls
    `media_image`, which only the app sees, and gets the file itself."""
    gen_id = _image(96)
    async with Client(server.mcp, extensions=[UI]) as client:
        item = (await client.call_tool("show_images", {"generation_ids": [gen_id]})).meta["mcp-media"]["items"][0]
        assert item["tool"] == {"name": "media_image", "arguments": {"generation_id": gen_id}}
        listed = {tool.name: tool for tool in (await client.list_tools()).tools}
        assert listed["media_image"].meta == {"ui": {"visibility": ["app"]}}
        answer = await client.call_tool(item["tool"]["name"], item["tool"]["arguments"])
        refused = await client.call_tool("media_image", {"generation_id": "../../etc/passwd"})
    assert not answer.is_error and answer.structured_content is None
    block = answer.content[0]
    assert block.type == "image" and block.mime_type == "image/png"
    path = server.gen_mod.load_generation(server.settings().generations_dir, gen_id).images[0]
    with open(path, "rb") as handle:
        assert base64.b64decode(block.data) == handle.read()
    assert refused.is_error and "generation id" in refused.content[0].text


async def test_a_picture_too_large_for_a_tool_answer_goes_as_webp_of_the_same_size(comfy, monkeypatch):  # noqa: F811
    import random

    gen_id = _image(16)
    cfg = server.settings()
    gen = server.gen_mod.load_generation(cfg.generations_dir, gen_id)
    noisy = cfg.images_dir / f"{gen_id}-noisy.png"
    rng = random.Random(1)
    Image.frombytes("RGB", (400, 300), bytes(rng.getrandbits(8) for _ in range(400 * 300 * 3))).save(noisy)
    server.gen_mod.save_generation(cfg.generations_dir, gen.model_copy(update={"images": [str(noisy)]}))
    # As if the tool answer held far less: the PNG (about 360 KB) no longer fits.
    monkeypatch.setattr(server.mcp_media, "TOOL_IMAGE_MOST", 300_000)
    server._page_images.clear()
    result = server.media_image(gen_id)
    block = result.content[0]
    assert not result.is_error and block.mime_type == "image/webp" and len(block.data) <= 300_000
    with Image.open(__import__("io").BytesIO(base64.b64decode(block.data))) as webp:
        assert webp.size == (400, 300), "the same size, only compressed"
    assert server.media_image(gen_id).content[0].data == block.data  # kept, not encoded again
    # So small a limit that no WebP of that size fits: a smaller one, still a picture.
    monkeypatch.setattr(server.mcp_media, "TOOL_IMAGE_MOST", 20_000)
    server._page_images.clear()
    small = server.media_image(gen_id).content[0]
    with Image.open(__import__("io").BytesIO(base64.b64decode(small.data))) as webp:
        assert webp.width < 400 and len(small.data) <= 20_000


async def test_the_whole_pictures_go_along_as_far_as_the_budget_allows(comfy, monkeypatch):  # noqa: F811
    """In the Code tab of the Claude app the page may neither read the resource nor call
    a tool: only what comes in the result shows whole."""
    import io as _io

    ids = [_image(96, seed=n) for n in range(3)]
    server._page_images.clear()
    items = server.show_images(ids).meta["mcp-media"]["items"]
    assert all(item["full"].startswith("data:image/webp;base64,") for item in items)
    with Image.open(_io.BytesIO(base64.b64decode(items[0]["full"].split(",", 1)[1]))) as whole:
        assert whole.size == (96, 96), "at its own size"
    assert all("resource" in item and "tool" in item for item in items), "the other ways stay"
    one = len(items[0]["full"])
    monkeypatch.setattr(server, "INLINE_TOTAL", one * 2 + 10)
    items = server.compare_images(ids).meta["mcp-media"]["items"]
    assert ["full" in item for item in items] == [True, True, False]


async def test_no_whole_picture_with_a_link(comfy, public):  # noqa: F811
    items = server.show_images([_image(32)]).meta["mcp-media"]["items"]
    assert "full" not in items[0] and items[0]["src"].startswith("https://pod.test/")
