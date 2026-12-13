"""A saved video: its size and length, its contact sheet, and the route that serves it."""
from __future__ import annotations

import io
import json
from pathlib import Path

import av
import httpx
import pytest
from PIL import Image

from arthouse import images, server, video
from tests import test_run_workflow as rw
from tests.test_run_workflow import comfy  # noqa: F401  (a fixture)

KEY = images.signing_key("a-token-long-enough-to-be-accepted")


def clip(path: Path, frames: int = 33, fps: int = 16, size: tuple[int, int] = (160, 96)) -> Path:
    """A real mp4 whose frames go from black to white, so a frame tells where it is."""
    with av.open(str(path), "w") as out:
        stream = out.add_stream("libx264", rate=fps)
        ctx = stream.codec_context
        ctx.width, ctx.height, ctx.pix_fmt = *size, "yuv420p"
        for index in range(frames):
            shade = round(255 * index / (frames - 1))
            frame = av.VideoFrame.from_image(Image.new("RGB", size, (shade,) * 3))
            out.mux(stream.encode(frame))
        out.mux(stream.encode())
    return path


def test_a_video_is_measured_and_laid_out_on_a_sheet(tmp_path):
    info, sheet = video.read(clip(tmp_path / "a.mp4"))
    assert (info.width, info.height, info.fps, info.frames) == (160, 96, 16.0, 33)
    assert info.duration_seconds == 2.06
    with Image.open(io.BytesIO(sheet)) as img:
        assert img.size == (160, 24 + 96)  # four frames of 40x24 over the last at full size
        row = [img.getpixel((20 + 40 * i, 12))[0] for i in range(4)]
        last = img.getpixel((80, 24 + 48))[0]
    assert row == sorted(row) and row[0] < 20 and row[-1] < last and last > 235


def test_a_tall_video_fills_the_row_of_small_frames(tmp_path):
    _, sheet = video.read(clip(tmp_path / "a.mp4", frames=9, size=(96, 160)))
    with Image.open(io.BytesIO(sheet)) as img:
        assert img.size == (96, 40 + 160)
        assert all(img.getpixel((x, 20))[0] < 250 or x > 71 for x in range(0, 96, 4))
        row = [img.getpixel((12 + 24 * i, 20))[0] for i in range(4)]
    assert row == sorted(row) and row[-1] > row[0]


def test_a_file_that_is_no_video_says_so(tmp_path):
    (tmp_path / "a.mp4").write_bytes(b"not a video")
    with pytest.raises(video.VideoError, match="could not be read as a video"):
        video.read(tmp_path / "a.mp4")


@pytest.mark.asyncio
async def test_the_route_serves_a_video_whole_and_in_ranges(tmp_path):
    data = bytes(range(256)) * 3000  # larger than one piece
    (tmp_path / "v1.mp4").write_bytes(data)
    url = images.url_for("v1.mp4", "http://pod.test", KEY)
    transport = httpx.ASGITransport(app=images.ImageRoute(tmp_path, KEY))
    async with httpx.AsyncClient(transport=transport) as http:
        whole = await http.get(url)
        assert whole.status_code == 200 and whole.content == data
        assert whole.headers["content-type"] == "video/mp4"
        assert whole.headers["accept-ranges"] == "bytes"
        for asked, first, last in (("bytes=0-99", 0, 99), ("bytes=700000-", 700000, len(data) - 1),
                                   ("bytes=-500", len(data) - 500, len(data) - 1),
                                   ("bytes=10-99999999", 10, len(data) - 1)):
            part = await http.get(url, headers={"Range": asked})
            assert part.status_code == 206 and part.content == data[first:last + 1]
            assert part.headers["content-range"] == f"bytes {first}-{last}/{len(data)}"
        for asked in (f"bytes={len(data)}-", "bytes=5-2", "bytes=-0", "lines=1-2", "bytes=0-1,5-6"):
            refused = await http.get(url, headers={"Range": asked})
            assert refused.status_code == 416
            assert refused.headers["content-range"] == f"bytes */{len(data)}"
        head = await http.head(url)
        assert head.headers["content-length"] == str(len(data)) and head.content == b""
        assert (await http.get(url.replace("sig=", "sig=x"))).status_code == 403


@pytest.mark.asyncio
async def test_a_finished_video_comes_with_its_sheet(comfy, tmp_path, monkeypatch):  # noqa: F811
    real = clip(tmp_path / "real.mp4").read_bytes()
    monkeypatch.setattr(rw.Comfy, "video", real, raising=False)
    result = await server.run_workflow("clips.image_to_video",
                                       {"prompt": "it walks", "image": rw._media()})
    out = json.loads(result[0])
    assert out["status"] == "done"
    assert (out["duration_seconds"], out["fps"], out["width"], out["height"]) == (2.06, 16.0, 160, 96)
    assert "contact sheet" in out["next"] and "sheet_url" not in out  # no public address
    monkeypatch.setattr(server, "_image_url", lambda path: path and f"https://pod.test/{Path(path).name}")
    shown = json.loads((await server.get_generation(out["generation_id"]))[0])
    assert shown["sheet_url"] == f"https://pod.test/{out['generation_id']}_sheet.jpg"
    assert shown["video_url"] == f"https://pod.test/{out['generation_id']}.mp4"
    assert len(result) == 2  # the sheet, as the picture of the result
    gen = server.gen_mod.load_generation(server.settings().generations_dir, out["generation_id"])
    assert gen.sheet.endswith(f"{gen.id}_sheet.jpg") and Path(gen.sheet).is_file()
    listed = json.loads(server.list_generations())["generations"][0]
    assert listed["video_path"] == out["video_path"] and listed["duration_seconds"] == 2.06

    # A workflow that takes a video holds it to the limits its input declares.
    refused = await rw._run("clips.smooth", {"video": gen.id})
    assert refused["status"] == "done"
    pkg = server.packages()["clips"]
    pkg.operations["smooth"].params["video"].max_seconds = 1
    refused = await rw._run("clips.smooth", {"video": gen.id})
    assert "is 2.06 seconds long, and this input takes up to 1" in refused["problems"][0]
