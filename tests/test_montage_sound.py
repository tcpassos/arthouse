"""The sound of joined and cut videos (arthouse.montage), and the LTX scene settings."""
from __future__ import annotations

import array
import math
from fractions import Fraction
from pathlib import Path

import pytest

from arthouse import finishing, montage, scene_server, scenes
from arthouse.modelpkg import load_package

FPS = 24
RATE = montage.RATE
MODELS = Path(__file__).resolve().parents[1] / "models"


def _clip(path: Path, frames: int, *, freq: float | None = 440.0, short_ms: float = 31.0,
          beep_frame: int | None = None, color: int = 80) -> Path:
    """A 24 fps clip whose sound, like LTX's, ends `short_ms` before its picture: a tone
    of `freq`, or silence with a loud beep from `beep_frame` on. No sound with freq None."""
    import av
    from PIL import Image

    with av.open(str(path), "w") as c:
        v = c.add_stream("libx264", rate=FPS)
        v.codec_context.width = v.codec_context.height = 64
        v.codec_context.pix_fmt = "yuv420p"
        a = c.add_stream("aac", rate=RATE) if freq is not None else None
        for i in range(frames):
            for p in v.encode(av.VideoFrame.from_image(Image.new("RGB", (64, 64), (color, i % 256, 0)))):
                c.mux(p)
        for p in v.encode():
            c.mux(p)
        if a is not None:
            n = round((frames / FPS - short_ms / 1000) * RATE)
            s = array.array("h", bytes(4 * n))
            for k in range(n):
                if beep_frame is None:
                    val = int(6000 * math.sin(2 * math.pi * freq * k / RATE))
                else:
                    val = 20000 if k >= round(beep_frame / FPS * RATE) else 0
                s[2 * k] = s[2 * k + 1] = val
            pos = 0
            while pos < n:
                m = min(1024, n - pos)
                f = av.AudioFrame(format="s16", layout="stereo", samples=m)
                f.planes[0].update(s[2 * pos:2 * (pos + m)].tobytes())
                f.sample_rate, f.pts, f.time_base = RATE, pos, Fraction(1, RATE)
                for p in a.encode(f):
                    c.mux(p)
                pos += m
            for p in a.encode(None):
                c.mux(p)
    return path


def _left(path: Path) -> list[int]:
    snd = montage._sound(path)
    assert snd is not None
    return [snd.samples[2 * k] for k in range(len(snd.samples) // 2)]


def _longest_quiet(values: list[int], lo: int, hi: int, level: int = 30) -> int:
    run = best = 0
    for v in values[lo:hi]:
        run = run + 1 if abs(v) < level else 0
        best = max(best, run)
    return best


def _onset(values: list[int], level: int = 10000) -> int:
    return next(k for k, v in enumerate(values) if abs(v) > level)


def test_a_cut_keeps_the_sound_in_step_and_no_silence_at_the_seam(tmp_path):
    a = _clip(tmp_path / "a.mp4", 48, freq=440)
    b = _clip(tmp_path / "b.mp4", 48, freq=660)
    out = tmp_path / "j.mp4"
    frames = montage.join([montage.Part(a, cut_after=True), montage.Part(b)], out, fps=FPS)
    assert frames == 96
    left = _left(out)
    # The sound is as long as the picture (within an AAC frame of padding).
    assert abs(len(left) - 96 / FPS * RATE) < 1100
    seam = 2 * RATE
    # The 31 ms hole at the end of the first clip is filled, not left silent: only the
    # fades go quiet, for a few samples.
    assert _longest_quiet(left, seam - 3000, seam + 3000) < 60


def test_a_shared_frame_crossfades_the_dropped_frame_and_keeps_length(tmp_path):
    a = _clip(tmp_path / "a.mp4", 49, freq=440)
    b = _clip(tmp_path / "b.mp4", 49, freq=660)
    out = tmp_path / "j.mp4"
    frames = montage.join([montage.Part(a, drop_end=1), montage.Part(b)], out, fps=FPS)
    assert frames == 97
    left = _left(out)
    assert abs(len(left) - 97 / FPS * RATE) < 1100
    seam = 2 * RATE
    assert _longest_quiet(left, seam - 3000, seam + 3000) < 20


def test_the_sound_of_a_later_block_lands_on_its_frames(tmp_path):
    a = _clip(tmp_path / "a.mp4", 24, freq=440)
    b = _clip(tmp_path / "b.mp4", 48, beep_frame=12)
    out = tmp_path / "j.mp4"
    montage.join([montage.Part(a, cut_after=True), montage.Part(b)], out, fps=FPS)
    left = _left(out)
    want = round((24 + 12) / FPS * RATE)
    assert abs(_onset(left[RATE // 2:]) + RATE // 2 - want) < 48  # within 1 ms


def test_a_block_without_sound_is_silence_over_its_frames(tmp_path):
    a = _clip(tmp_path / "a.mp4", 24, freq=440)
    mute = _clip(tmp_path / "m.mp4", 24, freq=None)
    b = _clip(tmp_path / "b.mp4", 24, freq=660)
    out = tmp_path / "j.mp4"
    montage.join([montage.Part(a), montage.Part(mute), montage.Part(b)], out, fps=FPS)
    left = _left(out)
    assert _longest_quiet(left, RATE + 200, 2 * RATE - 200) >= RATE - 400
    assert max(abs(v) for v in left[2 * RATE + 2000:3 * RATE - 2000]) > 3000


def test_no_sound_anywhere_writes_no_sound_track(tmp_path):
    a = _clip(tmp_path / "a.mp4", 24, freq=None)
    b = _clip(tmp_path / "b.mp4", 24, freq=None)
    out = tmp_path / "j.mp4"
    montage.join([montage.Part(a), montage.Part(b)], out, fps=FPS)
    assert not montage.has_audio(out)


def test_a_cut_from_a_frame_keeps_its_sound_in_step(tmp_path):
    src = _clip(tmp_path / "s.mp4", 72, beep_frame=36)
    out = tmp_path / "c.mp4"
    assert montage.cut(src, out, first_frame=24) == 48
    left = _left(out)
    assert abs(_onset(left) - round(12 / FPS * RATE)) < 48
    # A part reading the file from that frame hears the same.
    joined = tmp_path / "j.mp4"
    montage.join([montage.Part(src, start=24 / FPS)], joined, fps=FPS)
    assert abs(_onset(_left(joined)) - round(12 / FPS * RATE)) < 48


def test_pieces_of_one_video_get_its_own_sound_back(tmp_path):
    src = _clip(tmp_path / "s.mp4", 72, beep_frame=30)
    p1, p2 = tmp_path / "p1.mp4", tmp_path / "p2.mp4"
    montage.cut(src, p1, start=0, end=36 / FPS)
    montage.cut(src, p2, start=36 / FPS)
    out = tmp_path / "j.mp4"
    montage.join([montage.Part(p1), montage.Part(p2)], out, fps=FPS, sound_from=src)
    left = _left(out)
    assert abs(_onset(left) - round(30 / FPS * RATE)) < 48
    # No fade dips where the pieces meet (frame 36): the beep runs on unbroken.
    assert min(abs(v) for v in left[round(31 / FPS * RATE):round(70 / FPS * RATE)]) > 15000


def test_a_24_fps_video_is_not_offered_smoother():
    from arthouse.render.generate import Generation

    gen = Generation(id="g", model="ltx25", operation="image_to_video", status="done",
                     prompt_id="", prompt="", seed=0, size="1280x704", images=["/x.mp4"], width=1280, height=704, fps=24.0,
                     duration_seconds=5.0)
    assert "smoother" not in finishing.labels(gen)
    assert "sharper" in finishing.labels(gen)
    slow = gen.model_copy(update={"fps": 16.0})
    assert "smoother" in finishing.labels(slow)


@pytest.fixture
def ltx():
    return load_package(MODELS / "ltx25")


def test_ltx_makes_scenes_with_sound(ltx):
    tl = ltx.timeline
    assert tl is not None and tl.audio and tl.fps == 24 and tl.max_seconds == 10
    assert tl.ops.continue_ == "extend" and tl.ops.text == "text_to_video"
    assert tl.carries == "last_frames" and tl.blend_frames == 0


def test_ltx_scene_blocks_run_10_s(ltx):
    s = scenes.Scene(id="s1", model="ltx25", blocks=[
        scenes.Block(id="a", kind="gen", start="i1", end="i2", seconds=10),
        scenes.Block(id="b", kind="gen", prompt="then she runs", seconds=10),
        scenes.Block(id="c", kind="gen", start="i3", seconds=10, joined=False),
    ])
    pl = scenes.plans(s, ltx)
    assert pl[0]["op"] == "first_last" and pl[0]["max_seconds"] == 10
    assert pl[1]["op"] == "extend" and pl[1]["max_seconds"] == 10 and pl[1]["trim_before"] == 0
    assert pl[2]["op"] == "image_to_video" and pl[2]["max_seconds"] == 10


def test_an_operation_cap_holds_its_blocks_shorter(ltx):
    capped = ltx.model_copy(update={"timeline": ltx.timeline.model_copy(
        update={"op_max_seconds": {"first_last": 5, "extend": 5}})})
    s = scenes.Scene(id="s1", model="ltx25", blocks=[
        scenes.Block(id="a", kind="gen", start="i1", end="i2", seconds=10),
        scenes.Block(id="b", kind="gen", prompt="then she runs", seconds=10),
        scenes.Block(id="c", kind="gen", start="i3", seconds=10, joined=False),
    ])
    pl = scenes.plans(s, capped)
    assert [p["max_seconds"] for p in pl] == [5, 5, 10]


def test_a_block_from_the_prompt_takes_the_scenes_shape(ltx):
    allowed = ltx.workflows()["text_to_video"].params["aspect"].allowed
    s = scenes.Scene(id="s1", model="ltx25", aspect="9:16")
    assert scene_server._aspect_for(s, allowed) == "9:16 (Portrait Widescreen)"
    s = scenes.Scene(id="s1", model="ltx25", aspect="1:1")
    assert scene_server._aspect_for(s, allowed) == "1:1 (Square)"
    assert scene_server._aspect_for(scenes.Scene(id="s1", model="ltx25"), allowed) is None


def test_a_late_part_of_a_long_file_is_read_from_there(tmp_path):
    # Far enough in that the sound is read after a seek, not from the start.
    src = _clip(tmp_path / "s.mp4", 120, beep_frame=84)
    out = tmp_path / "j.mp4"
    montage.join([montage.Part(src, start=72 / FPS)], out, fps=FPS)
    assert abs(_onset(_left(out)) - round(12 / FPS * RATE)) < 48


def test_a_silent_models_scene_gets_no_sound_track(tmp_path):
    a = _clip(tmp_path / "a.mp4", 24, freq=440)
    out = tmp_path / "j.mp4"
    montage.join([montage.Part(a)], out, fps=FPS, sound=False)
    assert not montage.has_audio(out)


def test_a_continuation_seam_does_not_click(tmp_path):
    a = _clip(tmp_path / "a.mp4", 24, freq=440)
    b = _clip(tmp_path / "b.mp4", 24, freq=660, color=200)
    out = tmp_path / "j.mp4"
    montage.join([montage.Part(a), montage.Part(b)], out, fps=FPS)
    left = _left(out)
    seam = RATE
    # Both sides come to near silence at the seam (a 5 ms fade), with no gap longer
    # than a handful of samples.
    assert abs(left[seam]) < 2000
    assert _longest_quiet(left, seam - 2000, seam + 2000) < 40
