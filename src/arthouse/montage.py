"""Cutting clips and joining a scene's clips into one video, with PyAV.

The clips of a scene are joined frame by frame at the scene's frame rate and size:
where two clips share a frame (one ends at the image the next starts at), the first
loses its last frame so the image is not shown twice, and its last few frames are
evened out in brightness toward that image, which both clips were made to meet.
"""
from __future__ import annotations

import itertools
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

#: Frames over which a clip's end is brought toward the image it meets, and how far
#: a colour may be pulled at the most (as a factor).
RAMP = 8
GAIN_LIMIT = (0.85, 1.18)
CRF = 16


class MontageError(ValueError):
    """A video that could not be read or written."""


@dataclass
class Part:
    path: Path
    #: The part of the file used, in seconds (None: to its end).
    start: float = 0.0
    end: float | None = None
    #: Frames left out at the part's end (a frame it shares with the next, or the
    #: frames the next blends over).
    drop_end: int = 0
    #: The image the part ends at, when the next part starts there.
    toward: Path | None = None


def _decoded(path: Path, start: float, end: float | None, fps: float,
             size: tuple[int, int] | None) -> Iterator[tuple[float, Any]]:
    """(time, RGB image) of each frame of `path` from `start` up to `end` seconds (not
    included), one at a time."""
    import av
    from PIL import Image, ImageOps

    try:
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            base = stream.time_base
            k = 0
            for frame in container.decode(stream):
                t = float(frame.pts * base) if frame.pts is not None else k / fps
                k += 1
                if end is not None and t > end - 0.5 / fps:
                    break
                if t + 0.5 / fps < start:
                    continue
                img = frame.to_image().convert("RGB")
                if size and img.size != size:
                    # Another shape fills the frame and loses its edges, never stretches.
                    img = ImageOps.fit(img, size, Image.Resampling.BILINEAR)
                yield t, img
    except (av.FFmpegError, IndexError, OSError) as exc:
        raise MontageError(f"{path.name} could not be read as a video: {exc}") from None


def _frames(path: Path, fps: float, start: float, end: float | None,
            size: tuple[int, int] | None) -> Iterator[Any]:
    """The frames of `path` between `start` and `end` seconds, at `fps`, as RGB images,
    one at a time: a video at another rate gives the frame nearest each tick."""
    src = _source_fps(path) or fps
    frames = _decoded(path, start, end, src, size)
    if abs(src - fps) < 0.01:
        any_frame = False
        for _, img in frames:
            any_frame = True
            yield img
    else:
        prev = None
        tick = 0.0
        any_frame = False
        for t, img in frames:
            any_frame = True
            if prev is None:
                prev, tick = (t, img), t
                continue
            while tick <= (prev[0] + t) / 2:
                yield prev[1]
                tick += 1 / fps
            prev = (t, img)
        if prev is not None:
            while tick <= prev[0] + 0.5 / fps - 1e-9:
                yield prev[1]
                tick += 1 / fps
    if not any_frame:
        raise MontageError(f"{path.name} has no frames between {start:g} and {end} s")


def _source_fps(path: Path) -> float:
    import av

    try:
        with av.open(str(path)) as container:
            return float(container.streams.video[0].average_rate or 0)
    except (av.FFmpegError, IndexError, OSError) as exc:
        raise MontageError(f"{path.name} could not be read as a video: {exc}") from None


def info(path: Path) -> tuple[int, int, float, int]:
    """(width, height, fps, frames) of a video, without decoding it."""
    import av

    try:
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            count = sum(1 for packet in container.demux(stream) if packet.size)
            return (stream.codec_context.width, stream.codec_context.height,
                    float(stream.average_rate or 0), count)
    except (av.FFmpegError, IndexError, OSError) as exc:
        raise MontageError(f"{path.name} could not be read as a video: {exc}") from None


def _write(frames_iter: Iterator[Any], out: Path, fps: float, size: tuple[int, int]) -> int:
    from fractions import Fraction

    import av

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".part" + out.suffix)
    count = 0
    try:
        with av.open(str(tmp), mode="w") as container:
            stream = container.add_stream("libx264", rate=Fraction(fps).limit_denominator(1000))
            ctx = stream.codec_context
            ctx.width, ctx.height = size
            ctx.pix_fmt = "yuv420p"
            ctx.options = {"crf": str(CRF), "preset": "medium"}
            for img in frames_iter:
                if img.size != size:
                    img = img.resize(size)
                for packet in stream.encode(av.VideoFrame.from_image(img)):
                    container.mux(packet)
                count += 1
            for packet in stream.encode():
                container.mux(packet)
    except av.FFmpegError as exc:
        tmp.unlink(missing_ok=True)
        raise MontageError(f"{out.name} could not be written: {exc}") from None
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    if not count:
        tmp.unlink(missing_ok=True)
        raise MontageError(f"no frames to write to {out.name}")
    tmp.replace(out)
    return count


def _even(size: tuple[int, int]) -> tuple[int, int]:
    return (max(2, size[0] // 2 * 2), max(2, size[1] // 2 * 2))


def fitted(size: tuple[int, int], longest: int | None) -> tuple[int, int]:
    """`size` made smaller, keeping its shape, so its longer side is at most `longest`."""
    w, h = size
    if longest and max(w, h) > longest:
        k = longest / max(w, h)
        w, h = round(w * k), round(h * k)
    return _even((w, h))


def cut(path: Path, out: Path, *, first_frame: int = 0, start: float = 0.0,
        end: float | None = None, fps: float | None = None, longest: int | None = None) -> int:
    """Write the frames of `path` from `first_frame` on (or from `start` up to `end`
    seconds) to `out`, at `fps` (default: its own) and at most `longest` pixels on its
    longer side. Returns how many frames were written."""
    w, h, own, _ = info(path)
    own = own or 16.0
    fps = fps or own
    size = fitted((w, h), longest)
    frames = itertools.islice(_frames(path, fps, start, end, size), first_frame, None)
    return _write(frames, out, fps, size)


def frame_image(path: Path, out: Path, *, at: float | None = None, last: bool = False) -> Path:
    """Save one frame of a video as a PNG: the one nearest `at` seconds, or the last."""
    own = _source_fps(path) or 16.0
    chosen = None
    for t, img in _decoded(path, 0.0, None, own, None):
        if last or chosen is None or abs(t - (at or 0.0)) < chosen[0]:
            chosen = (abs(t - (at or 0.0)), img)
        elif not last and t > (at or 0.0):
            break
    if chosen is None:
        raise MontageError(f"{path.name} has no frames")
    out.parent.mkdir(parents=True, exist_ok=True)
    chosen[1].save(out, format="PNG")
    return out


def _ramp(frames: list[Any], toward: Path, size: tuple[int, int]) -> None:
    """Bring the last frames' colour toward the image they meet, a little more each frame."""
    from PIL import Image, ImageStat

    try:
        with Image.open(toward) as img:
            target = ImageStat.Stat(img.convert("RGB").resize(size)).mean
    except OSError:
        return
    last = ImageStat.Stat(frames[-1]).mean
    gain = [min(max((t + 1) / (c + 1), GAIN_LIMIT[0]), GAIN_LIMIT[1]) for t, c in zip(target, last)]
    n = min(RAMP, len(frames))
    for k in range(n):
        weight = (k + 1) / n
        g = [1 + (x - 1) * weight for x in gain]
        idx = len(frames) - n + k
        bands = frames[idx].split()
        frames[idx] = Image.merge("RGB", [band.point(lambda v, f=f: min(255, int(v * f + 0.5)))
                                          for band, f in zip(bands, g)])


def join(parts: list[Part], out: Path, *, fps: float, size: tuple[int, int] | None = None) -> int:
    """Join `parts` into one video at `out`, one frame at a time. Returns its frame count."""
    if not parts:
        raise MontageError("nothing to join")
    if size is None:
        w, h, _, _ = info(parts[0].path)
        size = (w, h)
    size = _even(size)

    def frames() -> Iterator[Any]:
        for part in parts:
            # Only the end of a part is changed: keep that much back while streaming.
            keep = (RAMP if part.toward is not None else 0) + part.drop_end
            held: deque[Any] = deque()
            emitted = False
            for img in _frames(part.path, fps, part.start, part.end, size):
                held.append(img)
                if len(held) > keep:
                    emitted = True
                    yield held.popleft()
            tail = list(held)
            if part.toward is not None and tail:
                _ramp(tail, part.toward, size)
            if part.drop_end:
                # A part never vanishes: one that is all overlap keeps its first frame.
                kept = tail[:len(tail) - part.drop_end]
                tail = kept or ([] if emitted else tail[:1])
            yield from tail

    return _write(frames(), out, fps, size)
