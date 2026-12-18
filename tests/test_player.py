"""`play_video`: a finished video in a player inside the chat (mcp-media), and the
`next` that sends a chat program showing MCP App pages there."""
from __future__ import annotations

import contextlib
import json
from pathlib import Path

import pytest
from mcp import Client
from mcp.client.extension import advertise
from mcp.shared.exceptions import MCPError

from arthouse import server
from tests import test_run_workflow as rw
from tests.test_run_workflow import comfy  # noqa: F401  (a fixture)
from tests.test_video import clip

pytestmark = pytest.mark.asyncio

UI = advertise("io.modelcontextprotocol/ui", {"mimeTypes": ["text/html;profile=mcp-app"]})


@pytest.fixture
def public(monkeypatch):
    monkeypatch.setattr(server, "_image_url", lambda path: path and f"https://pod.test/{Path(path).name}?sig=s")


async def _video(comfy_fake, monkeypatch, tmp_path, *, client=None) -> dict:  # noqa: ANN001
    monkeypatch.setattr(rw.Comfy, "video", clip(tmp_path / "real.mp4").read_bytes(), raising=False)
    inputs = {"prompt": "it walks", "image": rw._media()}
    if client is None:
        return json.loads((await server.run_workflow("clips.image_to_video", inputs))[0])
    result = await client.call_tool("run_workflow", {"workflow": "clips.image_to_video", "inputs": inputs})
    return json.loads(result.content[0].text)


async def test_a_finished_video_plays_with_its_numbers(comfy, monkeypatch, tmp_path, public):  # noqa: F811
    out = await _video(comfy, monkeypatch, tmp_path)
    result = server.play_video(out["generation_id"])
    assert not result.is_error
    config = result.meta["mcp-media"]
    assert config["src"] == f"https://pod.test/{out['generation_id']}.mp4?sig=s"
    assert config["title"] == "clips, image to video"  # a package with no title goes by its name
    assert config["subtitle"] == f"seed {out['seed']}, {out['generation_id']}"
    assert config["chips"] == ["2.1 s", "160 × 96", "16 fps"]
    assert (config["fps"], config["width"], config["height"]) == (16.0, 160, 96)
    assert "audio" not in config and config["filename"] == f"{out['generation_id']}.mp4"
    told = json.loads(result.content[0].text)
    assert told["status"] == "playing" and "src" not in told
    # Until a media page ran on this connection, the link is there for a person who sees
    # no player.
    assert "If the person says no page appeared" in told["next"] and "pod.test" in told["next"]


async def test_the_player_counts_on_itself_once_a_media_page_ran(comfy, monkeypatch, tmp_path, public):  # noqa: F811
    """Each kind of page proves only itself: a canvas that ran says nothing of the media
    pages, which need the result's `_meta`. A client of the stateless protocol has no
    connection to remember it by and keeps the way in words; ARTHOUSE_PAGES=on trusts."""
    fallback = "If the person says no page appeared"
    out = await _video(comfy, monkeypatch, tmp_path)
    image = rw._media()

    async def read(client, uri: str) -> None:
        # The page asked: that counts, whether or not the test's stand-in file is a picture.
        with contextlib.suppress(MCPError):
            await client.read_resource(uri)

    async def play(client) -> str:
        return (await client.call_tool("play_video", {"generation_id": out["generation_id"]})
                ).content[0].text

    async with Client(server.mcp, extensions=[UI], mode="legacy") as client:
        assert fallback in await play(client)
        await client.read_resource(server.PLAYER_URI)
        await read(client, f"arthouse://strokes/{image}")
        assert fallback in await play(client)
        await read(client, f"arthouse://image/{image}")
        told = await play(client)
        assert fallback not in told and "pod.test" not in told
    async with Client(server.mcp, extensions=[UI]) as stateless:
        await read(stateless, f"arthouse://image/{image}")
        assert fallback in await play(stateless)
    monkeypatch.setenv("ARTHOUSE_PAGES", "on")
    async with Client(server.mcp, extensions=[UI]) as client:
        assert fallback not in await play(client)


async def test_without_a_public_address_there_is_no_player(comfy, monkeypatch, tmp_path):  # noqa: F811
    out = await _video(comfy, monkeypatch, tmp_path)
    result = server.play_video(out["generation_id"])
    told = json.loads(result.content[0].text)
    assert not result.is_error and result.meta is None
    assert told["status"] == "no player" and told["video_path"].endswith(".mp4")


async def test_what_is_not_a_finished_video_is_told(comfy, public):  # noqa: F811
    running = rw._media(suffix=".mp4", status="running")
    cfg = server.settings()
    gen = server.gen_mod.load_generation(cfg.generations_dir, running)
    server.gen_mod.save_generation(cfg.generations_dir, gen.model_copy(update={"workflow": "image_to_video"}))
    told = json.loads(server.play_video(running).content[0].text)
    assert told["status"] == "running" and "get_generation" in told["next"]
    assert server.play_video(rw._media()).is_error  # an image
    assert server.play_video("no-such-id").is_error
    assert server.play_video("../../etc").is_error


async def test_a_chat_that_shows_pages_is_sent_to_the_player(comfy, monkeypatch, tmp_path, public):  # noqa: F811
    async with Client(server.mcp, extensions=[UI]) as client:
        out = await _video(comfy, monkeypatch, tmp_path, client=client)
        assert out["status"] == "done" and "play_video" in out["next"]
        tools = {tool.name: tool for tool in (await client.list_tools()).tools}
        assert tools["play_video"].meta["ui"]["resourceUri"] == server.PLAYER_URI
        page = (await client.read_resource(server.PLAYER_URI)).contents[0]
        assert page.mime_type == "text/html;profile=mcp-app" and "mcp-media" in page.text


async def test_a_chat_without_pages_gets_the_link(comfy, monkeypatch, tmp_path, public):  # noqa: F811
    async with Client(server.mcp) as client:
        out = await _video(comfy, monkeypatch, tmp_path, client=client)
    assert "play_video" not in out["next"] and "link" in out["next"]


async def test_the_player_may_load_only_from_arthouse(monkeypatch):
    resource = server.mcp._resource_manager._resources[server.PLAYER_URI]
    monkeypatch.setattr(resource, "meta", None)
    server._let_the_player_load("")
    assert resource.meta is None
    server._let_the_player_load("https://abc-8000.proxy.runpod.net/")
    assert resource.meta == {"ui": {"csp": {"resourceDomains": ["https://abc-8000.proxy.runpod.net"]}}}
    canvas = server.mcp._resource_manager._resources[server.canvas.RESOURCE_URI]
    assert "resourceDomains" not in json.dumps(canvas.meta or {})


async def test_play_video_in_a_chat_without_pages_gives_the_link(comfy, monkeypatch, tmp_path, public):  # noqa: F811
    out = await _video(comfy, monkeypatch, tmp_path)
    async with Client(server.mcp) as client:
        result = await client.call_tool("play_video", {"generation_id": out["generation_id"]})
    told = json.loads(result.content[0].text)
    assert told["status"] == "no player" and told["video_url"].startswith("https://pod.test/")
    assert not (result.meta or {}).get("mcp-media")
    async with Client(server.mcp, extensions=[UI]) as client:
        result = await client.call_tool("play_video", {"generation_id": out["generation_id"]})
    assert result.meta["mcp-media"]["src"].startswith("https://pod.test/")


async def test_a_running_image_is_not_called_a_video(comfy, public):  # noqa: F811
    result = server.play_video(rw._media(status="running"))
    assert result.is_error and "image" in result.content[0].text


async def test_a_sound_track_is_found(tmp_path):
    import av
    from PIL import Image

    path = tmp_path / "sound.mp4"
    with av.open(str(path), "w") as out:
        picture = out.add_stream("libx264", rate=16)
        picture.codec_context.width, picture.codec_context.height = 64, 64
        picture.codec_context.pix_fmt = "yuv420p"
        sound = out.add_stream("aac", rate=16000)
        for _ in range(4):
            out.mux(picture.encode(av.VideoFrame.from_image(Image.new("RGB", (64, 64)))))
        frame = av.AudioFrame(format="fltp", layout="mono", samples=1024)
        frame.sample_rate = 16000
        for plane in frame.planes:
            plane.update(bytes(plane.buffer_size))
        out.mux(sound.encode(frame))
        out.mux(picture.encode())
        out.mux(sound.encode())
    assert server.video.has_audio(path)
    assert not server.video.has_audio(clip(tmp_path / "quiet.mp4"))
    assert not server.video.has_audio(tmp_path / "missing.mp4")
