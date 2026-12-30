"""A workflow that makes an audio: how it is saved, reported, listed, served and played,
with a made-up package that speaks a line."""
from __future__ import annotations

import array
import base64
import io
import json
import math
from pathlib import Path

import httpx
import mcp_media
import pytest
from mcp import Client

from arthouse import images, server
from arthouse.modelpkg import PackageError, load_package
from arthouse.render import generate as gen_mod
from arthouse.render import workflow as workflow_mod
from arthouse.render.client import ComfyClient
from tests import test_run_workflow as rw
from tests.test_player import UI

pytestmark = pytest.mark.asyncio

MANIFEST = """
name: voice
title: Voice
works_on: video
operations:
  speak:
    workflow: speak.json
    description: Says a line.
    slots: {positive: "1.text", seed: "1.seed"}
    output: {node: "9", type: audio}
"""
GRAPH = {"1": {"class_type": "Speak", "inputs": {"text": "", "seed": 0}},
         "9": {"class_type": "SaveAudio", "inputs": {"audio": ["1", 0]}}}


def tone(seconds: float = 1.5, codec: str = "flac") -> bytes:
    import av

    rate, buffer = 48000, io.BytesIO()
    wave = array.array("h", (int(math.sin(n * 0.05) * 9000) for n in range(int(rate * seconds))))
    with av.open(buffer, "w", format={"flac": "flac", "libopus": "ogg", "mp3": "mp3"}[codec]) as out:
        stream = out.add_stream(codec, rate=rate, layout="mono")
        frame = av.AudioFrame(format="s16", layout="mono", samples=len(wave))
        frame.planes[0].update(wave.tobytes().ljust(frame.planes[0].buffer_size, b"\0"))
        frame.sample_rate = rate
        fifo = av.AudioFifo()
        resampler = av.AudioResampler(stream.cctx.format, "mono", rate)
        for one in [*resampler.resample(frame), *resampler.resample(None)]:
            one.pts = None
            fifo.write(one)
        while (one := fifo.read(stream.cctx.frame_size or 4096, partial=True)) is not None:
            out.mux(stream.encode(one))
        out.mux(stream.encode(None))
    return buffer.getvalue()


class Comfy(rw.Comfy):
    """A ComfyUI whose audio nodes answer under `audio`, as its own do."""

    name, body = "line_00001_.flac", tone()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path.startswith("/api/history/") and self.state == "done":
            return httpx.Response(200, json={"p1": {
                "status": {"completed": True, "status_str": "success", "messages": []},
                "outputs": {"9": {"audio": [{"filename": self.name, "subfolder": "audio",
                                             "type": "output"}]}}}})
        if request.url.path == "/api/view":
            return httpx.Response(200, content=self.body)
        return super().__call__(request)


def _package(root: Path, manifest: str = MANIFEST) -> Path:
    root.mkdir(parents=True)
    (root / "model.yaml").write_text(manifest, encoding="utf-8")
    (root / "guide.md").write_text("# Voice guide.", encoding="utf-8")
    (root / "speak.json").write_text(json.dumps(GRAPH), encoding="utf-8")
    return root


@pytest.fixture
def comfy(monkeypatch, tmp_path):
    _package(tmp_path / "models" / "voice")
    monkeypatch.setenv("ARTHOUSE_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("ARTHOUSE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("ARTHOUSE_RENDER_WAIT", "0.2")
    monkeypatch.setattr(server, "_settings", None)
    monkeypatch.setattr(server, "_packages", None)
    fake = Comfy()
    fake.nodes.update({"Speak": {}, "SaveAudio": {}})
    client = lambda *_: ComfyClient(rw.URL, transport=httpx.MockTransport(fake))
    monkeypatch.setattr(server, "_client", client)
    monkeypatch.setattr(server, "_client_of", client)
    return fake


@pytest.fixture
def public(monkeypatch):
    monkeypatch.setattr(server, "_image_url", lambda path: path and f"https://pod.test/{Path(path).name}?sig=s")


async def _speak() -> dict:
    return await rw._run("voice.speak", {"prompt": "I knew you would come.", "seed": 3})


async def test_a_run_keeps_the_audio_with_its_length(comfy, public):
    result = await server.run_workflow("voice.speak", {"prompt": "I knew you would come."})
    out = json.loads(result[0])
    assert out["status"] == "done" and len(result) == 1  # no picture goes with it
    assert Path(out["audio_path"]).read_bytes() == comfy.body
    assert out["audio_url"].endswith(".flac?sig=s") and out["duration_seconds"] == 1.5
    assert not {"fps", "width", "height", "image_path", "video_path"} & out.keys()
    assert "link or the path" in out["next"] and "not heard it" in out["next"]


@pytest.mark.parametrize(("name", "codec"), [("a.mp3", "mp3"), ("a.opus", "libopus")])
async def test_the_other_files_comfyui_saves(comfy, name, codec):
    comfy.name, comfy.body = name, tone(codec=codec)
    out = await _speak()
    assert out["status"] == "done" and out["duration_seconds"] == pytest.approx(1.5, abs=0.1)


async def test_an_audio_that_cannot_be_read_is_still_the_result(comfy):
    comfy.body = b"not a flac"
    out = await _speak()
    assert out["status"] == "done" and out["audio_path"] and "duration_seconds" not in out


async def test_a_file_of_another_kind_is_a_failure_that_says_so(comfy):
    comfy.name = "line.wav"
    out = await _speak()
    assert out["status"] == "failed" and "an audio" in out["error"] and "line.wav" in out["error"]
    assert "send" not in out  # it would fail again
    assert "has no audio: it failed" in server.play_video(out["generation_id"]).content[0].text


async def test_what_else_the_node_saved_is_passed_over(comfy, monkeypatch):
    refs = [{"filename": name, "subfolder": "", "type": "output"} for name in ("cover.png", "a.flac")]
    monkeypatch.setattr(workflow_mod, "_files_of", lambda *_: refs)
    out = await _speak()
    assert out["status"] == "done" and out["audio_path"].endswith(".flac")


async def test_the_guide_asks_for_the_text_not_for_a_scene(comfy):
    assert '"prompt": "the text it asks for"' in await server.get_guide("voice")


async def test_an_audio_since_deleted_is_said_to_be_gone(comfy):
    out = await _speak()
    Path(out["audio_path"]).unlink()
    result = server.play_video(out["generation_id"])
    assert result.is_error and "no longer" in result.content[0].text


async def test_the_list_gives_the_audio(comfy, public):
    made = await _speak()
    image = rw._media()
    rows = {row["generation_id"]: row for row in
            json.loads(server.list_generations())["generations"]}
    row = rows[made["generation_id"]]
    assert row["audio_path"] == made["audio_path"] and row["audio_url"] == made["audio_url"]
    assert row["duration_seconds"] == 1.5 and not {"video_path", "image_path", "fps"} & row.keys()
    assert rows[image]["image_path"].endswith(".png") and "duration_seconds" not in rows[image]


async def test_it_plays_from_its_address(comfy, public):
    out = await _speak()
    result = server.play_video(out["generation_id"])
    config = result.meta["mcp-media"]
    assert config["kind"] == "audio" and config["src"] == out["audio_url"] and "full" not in config
    assert config["title"] == "Voice, speak" and config["filename"].endswith(".flac")
    assert config["details"][0]["text"] == "I knew you would come."
    told = json.loads(result.content[0].text)
    assert told["audio_path"] == out["audio_path"] and "not heard it" in told["next"]


async def test_on_the_persons_computer_the_audio_goes_in_the_result(comfy, monkeypatch):
    out = await _speak()
    result = server.play_video(out["generation_id"])
    config = result.meta["mcp-media"]
    assert "src" not in config and "download" not in config
    head, body = config["full"].split(",", 1)
    assert head == "data:audio/flac;base64" and base64.b64decode(body) == comfy.body
    told = json.loads(result.content[0].text)
    assert told["audio_path"] == out["audio_path"] and "full" not in told
    # One too large for a result is given by its path, without being read.
    monkeypatch.setattr(mcp_media, "FULL_MAX", 100)
    result = server.play_video(out["generation_id"])
    told = json.loads(result.content[0].text)
    assert result.meta is None and told["status"] == "no player" and told["audio_path"]
    async with Client(server.mcp, extensions=[UI]) as client:  # nor is a chat sent there
        again = await client.call_tool("get_generation", {"generation_id": out["generation_id"]})
        assert "play_video" not in json.loads(again.content[0].text)["next"]


async def test_a_chat_is_sent_to_the_player_only_when_it_shows_pages(comfy, public):
    arguments = {"workflow": "voice.speak", "inputs": {"prompt": "Good morning."}}
    async with Client(server.mcp, extensions=[UI]) as client:
        out = json.loads((await client.call_tool("run_workflow", arguments)).content[0].text)
        assert "play_video" in out["next"]
    async with Client(server.mcp) as client:
        out = json.loads((await client.call_tool("run_workflow", arguments)).content[0].text)
        assert "play_video" not in out["next"]
        result = await client.call_tool("play_video", {"generation_id": out["generation_id"]})
        told = json.loads(result.content[0].text)
        assert told["status"] == "no player" and told["audio_url"] and "link" in told["next"]


async def test_one_still_being_made_is_called_by_its_kind(comfy):
    comfy.state = "running"
    out = await _speak()
    assert out["status"] == "running"
    assert "The audio is not ready" in server.play_video(out["generation_id"]).content[0].text
    assert "is an audio, not an image" in server.show_images([out["generation_id"]]).content[0].text


async def test_tools_for_images_and_videos_name_it(comfy):
    audio = (await _speak())["generation_id"]
    image = rw._media()
    assert "is an audio, not an image" in server.compare_images([audio, image]).content[0].text
    assert "is an audio, and this tool works on an image" in server.mark_area(audio).content[0].text


async def test_every_kind_of_file_has_an_address():
    for suffix, kind in {**gen_mod.AUDIO_TYPES, **gen_mod.VIDEO_TYPES}.items():
        assert images.url_for(f"/x/20261224-000000-abcd{suffix}", "https://pod.test", b"")
        assert images._TYPES[suffix[1:]] == kind
    assert set(workflow_mod.A_KIND) == {"image", "video", "audio"}


async def test_a_package_that_only_makes_audio_is_an_extra(tmp_path):
    assert load_package(_package(tmp_path / "ok")).works_on == "video"
    with pytest.raises(PackageError, match="works_on"):
        load_package(_package(tmp_path / "bad", MANIFEST.replace("works_on: video\n", "")))
