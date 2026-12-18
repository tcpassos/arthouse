"""`compare_images`: two to four finished images side by side in the chat (mcp-media),
numbered: a change beside the image it came from, or options for the user to choose."""
from __future__ import annotations

import json

import pytest
from mcp import Client
from PIL import Image

from arthouse import server
from tests import test_run_workflow as rw
from tests.test_player import UI, public  # noqa: F401  (a fixture)
from tests.test_run_workflow import comfy  # noqa: F401  (a fixture)

pytestmark = pytest.mark.asyncio


def _image(size: int = 64, **fields) -> str:
    """A finished image with a real PNG of `size`, and the fields given."""
    gen_id = rw._media()
    cfg = server.settings()
    gen = server.gen_mod.load_generation(cfg.generations_dir, gen_id)
    Image.new("RGB", (size, size)).save(gen.images[0], format="PNG")
    server.gen_mod.save_generation(cfg.generations_dir, gen.model_copy(update=fields))
    return gen_id


async def test_an_upscale_beside_its_original(comfy, public):  # noqa: F811
    original = _image(64)
    upscaled = _image(128, source_id=original, operation="upscale", seed=1)
    result = server.compare_images([original, upscaled])
    assert not result.is_error
    config = result.meta["mcp-media"]
    assert config["kind"] == "compare" and config["mode"] == "slider" and config["subtitle"] == "anima"
    first, second = config["items"]
    assert (first["label"], first["meta"], first["width"]) == ("Original", "64 × 64", 64)
    assert (second["label"], second["meta"], second["height"]) == ("Upscale", "128 × 128", 128)
    assert second["src"] == f"https://pod.test/{upscaled}.png?sig=s" and second["filename"] == f"{upscaled}.png"
    told = json.loads(result.content[0].text)
    assert told["status"] == "comparing" and "pod.test" not in result.content[0].text
    assert told["images"] == {"1": {"generation_id": original, "label": "Original"},
                              "2": {"generation_id": upscaled, "label": "Upscale"}}
    # The upscale is what was asked for: the chat goes on from it, it does not ask.
    assert f"Image 2 (generation_id {upscaled})" in told["next"]
    assert "Do not ask which to keep" in told["next"]


async def test_a_broken_or_missing_ancestor_ends_the_chain(comfy, public):  # noqa: F811
    cfg = server.settings()
    original, other = _image(), _image()
    broken = _image()
    lost = _image(source_id="no-such-id", operation="upscale")
    child = _image(source_id=broken, operation="upscale")
    server.gen_mod._sidecar(cfg.generations_dir, broken).write_text("{not json")
    for ids in ([original, lost], [other, child]):
        told = json.loads(server.compare_images(ids).content[0].text)
        assert "answers with a number" in told["next"]


async def test_a_change_is_the_result_whatever_the_order_or_the_chain(comfy, public):  # noqa: F811
    original = _image()
    edited = _image(source_id=original, operation="inpaint")
    upscaled = _image(source_id=edited, operation="upscale")
    followed = _image(control=[{"kind": "pose", "generation_id": original, "strength": 0.6}])
    for ids, result in (([original, upscaled], upscaled),  # an upscale after a change
                        ([upscaled, original], upscaled),  # given newest first
                        ([original, followed], followed)):  # a render that followed it
        told = json.loads(server.compare_images(ids).content[0].text)
        assert f"generation_id {result})" in told["next"] and "answers with a number" not in told["next"]


async def test_options_to_choose_from_are_asked_about(comfy, public):  # noqa: F811
    original = _image()
    ups = [_image(source_id=original, operation="upscale") for _ in range(2)]
    for ids in ([_image(seed=1), _image(seed=2)], ups, [original, *ups]):
        told = json.loads(server.compare_images(ids).content[0].text)
        assert "answers with a number" in told["next"]


async def test_no_page_says_the_change_is_the_result(comfy):  # noqa: F811
    original = _image()
    upscaled = _image(source_id=original, operation="upscale")
    async with Client(server.mcp) as client:
        result = await client.call_tool("compare_images", {"generation_ids": [original, upscaled]})
        told = json.loads(result.content[0].text)
        assert told["status"] == "no page" and "Do not ask which to keep" in told["next"]
        result = await client.call_tool("compare_images",
                                        {"generation_ids": [_image(seed=1), _image(seed=2)]})
        assert "ask which to keep" in json.loads(result.content[0].text)["next"]


async def test_seeds_in_a_grid_with_the_callers_labels(comfy, public):  # noqa: F811
    ids = [_image(seed=seed) for seed in (1, 2, 3)]
    config = server.compare_images(ids, title="Variações").meta["mcp-media"]
    assert config["mode"] == "grid" and config["title"] == "Variações"
    assert [item["label"] for item in config["items"]] == ["Seed 1", "Seed 2", "Seed 3"]
    config = server.compare_images(ids[:2], labels=["Com LoRA", " "]).meta["mcp-media"]
    assert [item["label"] for item in config["items"]] == ["Com LoRA", "Seed 2"]


async def test_what_cannot_be_compared_is_told(comfy, public):  # noqa: F811
    one = _image()
    assert server.compare_images([one]).is_error
    assert server.compare_images([one, one]).is_error  # the same image twice is one
    assert server.compare_images([one] + [_image() for _ in range(4)]).is_error
    assert server.compare_images([one, _image()], labels=["a"]).is_error
    assert server.compare_images([one, "no-such-id"]).is_error
    assert server.compare_images([one, rw._media(suffix=".mp4")]).is_error  # a video
    running_video = rw._media(status="running")
    cfg = server.settings()
    gen = server.gen_mod.load_generation(cfg.generations_dir, running_video)
    server.gen_mod.save_generation(cfg.generations_dir, gen.model_copy(update={"workflow": "i2v"}))
    assert "video" in server.compare_images([one, running_video]).content[0].text
    assert server.compare_images([one, _image()], title="x" * 300).meta["mcp-media"]["title"] == "x" * 200
    told = json.loads(server.compare_images([one, rw._media(status="running")]).content[0].text)
    assert told["status"] == "running" and "get_generation" in told["next"]


async def test_without_a_public_address_the_images_go_in_the_result(comfy):  # noqa: F811
    ids = [_image(), _image(seed=2)]
    result = server.compare_images(ids)
    told = json.loads(result.content[0].text)
    assert told["status"] == "comparing" and told["images"]["1"]["image_path"].endswith(".png")
    assert "paths above" in told["next"]
    first, second = result.meta["mcp-media"]["items"]
    assert "src" not in first and first["full"].startswith("data:image/webp;base64,")
    assert second["thumb"].startswith("data:image/webp;base64,")


async def test_a_chat_without_pages_gets_numbered_links(comfy, public):  # noqa: F811
    ids = [_image(), _image(seed=2)]
    async with Client(server.mcp) as client:
        result = await client.call_tool("compare_images", {"generation_ids": ids})
    told = json.loads(result.content[0].text)
    assert told["status"] == "no page" and told["images"]["2"]["image_url"].startswith("https://pod.test/")
    assert not (result.meta or {}).get("mcp-media")
    async with Client(server.mcp, extensions=[UI]) as client:
        tools = {tool.name: tool for tool in (await client.list_tools()).tools}
        assert tools["compare_images"].meta["ui"]["resourceUri"] == server.PLAYER_URI
        result = await client.call_tool("compare_images", {"generation_ids": ids})
    assert result.meta["mcp-media"]["kind"] == "compare"


async def test_labels_nobody_gave(comfy, public):  # noqa: F811
    original = _image(64, seed=5)
    twice = [_image(128, source_id=original, operation="upscale", seed=5) for _ in range(2)]
    items = server.compare_images([original, *twice]).meta["mcp-media"]["items"]
    assert [item["label"] for item in items] == ["Original", "Upscale", "Upscale 2"]
    same = [_image(seed=9), _image(seed=9)]
    result = server.compare_images(same)
    assert [item.get("label") for item in result.meta["mcp-media"]["items"]] == [None, None]
    assert "label" not in json.loads(result.content[0].text)["images"]["1"]


async def test_a_finished_edit_points_to_the_comparison(comfy, public):  # noqa: F811
    original = _image()
    cfg = server.settings()
    edited = server.gen_mod.load_generation(cfg.generations_dir, _image(source_id=original, operation="upscale"))
    told = json.loads(server._report(edited, compare=True)[0])
    assert "compare_images" in told["next"]
    assert "next" not in json.loads(server._report(edited)[0])
    first = server.gen_mod.load_generation(cfg.generations_dir, original)
    assert "next" not in json.loads(server._report(first, compare=True)[0])


async def test_cursor_gets_file_links_until_it_asks_for_a_page(comfy, monkeypatch):  # noqa: F811
    """Cursor says it shows pages and never asks for one: it gets the numbered list, each
    image a link to its file, until it does ask (and ARTHOUSE_PAGES decides over both)."""
    from mcp.types import Implementation

    monkeypatch.setattr(server, "_page_fetched", False)
    ids = [_image(), _image(seed=2)]
    for name in ("Cursor", "cursor-vscode"):
        async with Client(server.mcp, extensions=[UI],
                          client_info=Implementation(name=name, version="1.0.0")) as client:
            result = await client.call_tool("compare_images", {"generation_ids": ids})
        told = json.loads(result.content[0].text)
        assert told["status"] == "no page" and "`link`" in told["next"]
        link = told["images"]["1"]["link"]
        assert link.startswith("[1. ") and "](file://" in link and link.endswith(".png)")
    cursor = Implementation(name="Cursor", version="1.0.0")
    monkeypatch.setenv("ARTHOUSE_PAGES", "on")
    async with Client(server.mcp, extensions=[UI], client_info=cursor) as client:
        result = await client.call_tool("compare_images", {"generation_ids": ids})
    assert json.loads(result.content[0].text)["status"] == "comparing"
    monkeypatch.delenv("ARTHOUSE_PAGES")
    async with Client(server.mcp, extensions=[UI], client_info=cursor) as client:
        await client.read_resource(server.PLAYER_URI)
        result = await client.call_tool("compare_images", {"generation_ids": ids})
    assert json.loads(result.content[0].text)["status"] == "comparing"
    monkeypatch.setenv("ARTHOUSE_PAGES", "off")
    async with Client(server.mcp, extensions=[UI]) as client:
        result = await client.call_tool("compare_images", {"generation_ids": ids})
    assert json.loads(result.content[0].text)["status"] == "no page"
