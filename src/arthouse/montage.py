"""Cutting clips and joining a scene's clips into one video, with PyAV.

The clips of a scene are joined frame by frame at the scene's frame rate and size:
where two clips share a frame (one ends at the image the next starts at), the first
loses its last frame so the image is not shown twice, and its last few frames are
evened out in brightness toward that image, which both clips were made to meet.

The sound goes along, cut to the frames each clip shows. At a continuous seam, the sound
of the frames a clip leaves out is crossfaded over the start of the next (it is real
overlap). A short hole at a clip's end (LTX makes its sound about 31 ms shorter than its
picture) is filled with that sound played backwards, so nothing goes silent at a seam.
At a cut, or next to a clip without sound, the sound fades out and in over a few
milliseconds. A clip without sound is silence. Only the written file is encoded, and
nothing is evened out in loudness: a clip's own sound changes far more from one second to
the next than from one clip to another.
"""
from __future__ import annotations

import array
import itertools
import logging
import math
from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

#: Frames over which a clip's end is brought toward the image it meets, and how far
#: a colour may be pulled at the most (as a factor).
RAMP = 8
GAIN_LIMIT = (0.85, 1.18)
CRF = 16

#: Sound: the rate and channels everything is brought to, how long a fade at a cut
#: lasts, the longest hole at a clip's end filled with its own sound backwards, and the
#: bit rate of the written file.
RATE = 48000
FADE = 0.015
#: The shorter fade where two sounds meet under a continuous picture with nothing to
#: crossfade (a continuation).
SEAM_FADE = 0.005
MIRROR_MAX = 0.1
AUDIO_BITRATE = 192_000
#: Samples per frame of sound handed to the encoder.
CHUNK = 1024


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
    #: The seam after the part is a cut (the next part does not continue it): its sound
    #: fades out there, and the next one's fades in.
    cut_after: bool = False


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
            size: tuple[int, int] | None, first: list[float] | None = None) -> Iterator[Any]:
    """The frames of `path` between `start` and `end` seconds, at `fps`, as RGB images,
    one at a time: a video at another rate gives the frame nearest each tick. The time
    of the first one given is appended to `first`, so its sound can be placed there."""
    src = _source_fps(path) or fps
    frames = _decoded(path, start, end, src, size)
    if abs(src - fps) < 0.01:
        any_frame = False
        for t, img in frames:
            if not any_frame and first is not None:
                first.append(t)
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
                if first is not None:
                    first.append(t)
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


def first_time(path: Path) -> float:
    """The time of a video's first frame, in seconds (0 when the file does not say)."""
    import av

    try:
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            return float(stream.start_time * stream.time_base) if stream.start_time else 0.0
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


def _write(frames_iter: Iterator[Any], out: Path, fps: float, size: tuple[int, int],
           sound: Callable[[], array.array | None] | None = None) -> int:
    """Write the frames to `out`; with `sound`, also the sound it gives once the frames
    are written (48 kHz stereo samples, interleaved), as the file's sound track."""
    from fractions import Fraction

    import av

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".part" + out.suffix)
    count = 0
    try:
        # The sound is written after the picture: the muxer must not hold every picture
        # packet waiting to interleave them (a long join would sit in memory). The index
        # goes to the front so the file plays while it loads.
        options = {"max_interleave_delta": "0", "movflags": "+faststart"} if sound else {}
        with av.open(str(tmp), mode="w", options=options) as container:
            stream = container.add_stream("libx264", rate=Fraction(fps).limit_denominator(1000))
            ctx = stream.codec_context
            ctx.width, ctx.height = size
            ctx.pix_fmt = "yuv420p"
            ctx.options = {"crf": str(CRF), "preset": "medium"}
            # Every stream is added before the first packet is written.
            astream = container.add_stream("aac", rate=RATE) if sound is not None else None
            if astream is not None:
                astream.codec_context.bit_rate = AUDIO_BITRATE
            for img in frames_iter:
                if img.size != size:
                    img = img.resize(size)
                for packet in stream.encode(av.VideoFrame.from_image(img)):
                    container.mux(packet)
                count += 1
            for packet in stream.encode():
                container.mux(packet)
            if astream is not None and sound is not None:
                samples = sound()
                _encode_sound(container, astream, samples if samples is not None
                              else array.array("h", bytes(4 * _count(count / fps))))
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


# --- sound ---------------------------------------------------------------------------

def _count(seconds: float) -> int:
    """Samples (a left and a right value each) in `seconds`."""
    return max(0, round(seconds * RATE))


def has_audio(path: Path) -> bool:
    """Whether a video has a sound track. False when it cannot be read."""
    import av

    try:
        with av.open(str(path)) as container:
            return bool(container.streams.audio)
    except (av.FFmpegError, OSError):
        return False


@dataclass
class _Sound:
    """A file's sound as 48 kHz stereo 16-bit samples (interleaved: two values a sample),
    and the time of its first sample in the file, in seconds."""
    samples: array.array
    start: float

    def window(self, t0: float, n: int) -> tuple[array.array, int]:
        """`n` samples from `t0` seconds (silence where the file has none), and how many
        of them, from the window's start, the file's own sound reaches."""
        first = round((t0 - self.start) * RATE)
        have = len(self.samples) // 2
        out = array.array("h", bytes(4 * n))
        lo, hi = max(first, 0), min(first + n, have)
        if hi > lo:
            out[2 * (lo - first):2 * (hi - first)] = self.samples[2 * lo:2 * hi]
        return out, max(0, hi - first)


def _sound(path: Path, t0: float = 0.0, t1: float | None = None) -> _Sound | None:
    """A file's sound at 48 kHz stereo (mono and 5.1 made stereo), placed by its time
    stamps, from about `t0` to `t1` seconds (None: its end); None when the file has no
    sound track. Sound that cannot be read is treated as none, with a warning: a
    damaged track does not stop a join."""
    import av

    try:
        with av.open(str(path)) as container:
            if not container.streams.audio:
                return None
            stream = container.streams.audio[0]
            if t0 > 1.0 and stream.time_base:
                container.seek(int((t0 - 1.0) / stream.time_base), stream=stream)
            resampler = av.AudioResampler(format="s16", layout="stereo", rate=RATE)
            samples = array.array("h")
            start: float | None = None
            for frame in container.decode(stream):
                at = float(frame.pts * frame.time_base) if frame.pts is not None else None
                if at is not None and t1 is not None and at > t1 + 0.1:
                    break
                if at is not None and at + frame.samples / (frame.sample_rate or RATE) < t0 - 0.1:
                    continue
                if start is None:
                    start = at if at is not None else 0.0
                for f in resampler.resample(frame):
                    samples.frombytes(bytes(f.planes[0])[:f.samples * 4])
            for f in resampler.resample(None):
                samples.frombytes(bytes(f.planes[0])[:f.samples * 4])
            return _Sound(samples, start if start is not None else t0)
    except (av.FFmpegError, IndexError, OSError, ValueError) as exc:
        logger.warning("the sound of %s could not be read, left silent: %s", path.name, exc)
        return None


def _fill(seg: array.array, real: int) -> None:
    """Fill the hole after the first `real` samples of a segment (its own sound): with
    that sound played backwards when the hole is short, else with silence after a fade."""
    n = len(seg) // 2
    gap = n - real
    if gap <= 0 or real <= 0:
        return
    if gap <= min(_count(MIRROR_MAX), real):
        for k in range(gap):
            src = real - 1 - k
            seg[2 * (real + k)] = seg[2 * src]
            seg[2 * (real + k) + 1] = seg[2 * src + 1]
    else:
        _fade(seg, real - min(_count(FADE), real), real, out=True)


def _fade(seg: array.array, a: int, b: int, *, out: bool) -> None:
    """Fade samples a..b (b not included) of a segment out or in, in place."""
    n = b - a
    for k in range(max(0, n)):
        g = (n - k) / (n + 1) if out else (k + 1) / (n + 1)
        i = 2 * (a + k)
        seg[i] = int(seg[i] * g)
        seg[i + 1] = int(seg[i + 1] * g)


def _clip16(v: float) -> int:
    return -32768 if v < -32768 else 32767 if v > 32767 else int(v)


def _window_of(snd: _Sound, t0: float, n: int) -> array.array:
    seg, real = snd.window(t0, n)
    _fill(seg, real)
    return seg


def _heard(path: Path, t0: float, n: int) -> array.array | None:
    """`n` samples of a file's sound from `t0` seconds, with the hole at its end filled
    (None: the file has no sound)."""
    snd = _sound(path, t0, t0 + n / RATE)
    return _window_of(snd, t0, n) if snd is not None else None


def _mixed(parts: list[Part], counts: list[int], starts: list[float], fps: float
           ) -> array.array:
    """The sound of `parts` joined, each showing counts[i] frames from starts[i] seconds
    (the time of its first frame shown). One part's sound is read at a time."""
    voiced = [has_audio(p.path) for p in parts]
    lens = [_count(c / fps) for c in counts]
    out = array.array("h", bytes(4 * sum(lens)))
    pos = 0
    carry: array.array | None = None  # the overlap the part before left to crossfade
    for i, (part, n) in enumerate(zip(parts, lens)):
        last = i + 1 == len(parts)
        next_silent = not last and not voiced[i + 1]
        overlap = (_count(part.drop_end / fps)
                   if part.drop_end and not part.cut_after and not last and not next_silent
                   else 0)
        seg = _heard(part.path, starts[i], n + overlap) if voiced[i] and n else None
        if seg is None:
            voiced[i] = False  # unreadable: the next part fades in after it
            carry = None
            pos += n
            continue
        prev_break = i > 0 and (parts[i - 1].cut_after or not voiced[i - 1])
        f = min(_count(FADE), n)
        if prev_break:
            _fade(seg, 0, f, out=False)
        if not last and (part.cut_after or next_silent):
            _fade(seg, n - f, n, out=True)
        elif not last and not overlap:
            # Joined with nothing to cross over (a continuation): two sounds meet; a
            # few milliseconds of fade keep the edge from clicking.
            _fade(seg, n - min(_count(SEAM_FADE), n), n, out=True)
        if i > 0 and carry is None and not prev_break:
            _fade(seg, 0, min(_count(SEAM_FADE), n), out=False)
        m = 0
        if carry is not None:
            # Equal power: the two sounds are not alike, so their levels add as powers.
            m = min(len(carry) // 2, n)
            for k in range(m):
                x = (k + 0.5) / m * math.pi / 2
                a, b = math.cos(x), math.sin(x)
                j = 2 * (pos + k)
                out[j] = _clip16(carry[2 * k] * a + seg[2 * k] * b)
                out[j + 1] = _clip16(carry[2 * k + 1] * a + seg[2 * k + 1] * b)
        out[2 * (pos + m):2 * (pos + n)] = seg[2 * m:2 * n]
        carry = seg[2 * n:] if overlap else None
        pos += n
    return out


def _encode_sound(container: Any, stream: Any, samples: array.array) -> None:
    from fractions import Fraction

    import av

    n = len(samples) // 2
    pos = 0
    while pos < n:
        m = min(CHUNK, n - pos)
        frame = av.AudioFrame(format="s16", layout="stereo", samples=m)
        frame.planes[0].update(samples[2 * pos:2 * (pos + m)].tobytes())
        frame.sample_rate = RATE
        frame.pts = pos
        frame.time_base = Fraction(1, RATE)
        for packet in stream.encode(frame):
            container.mux(packet)
        pos += m
    for packet in stream.encode(None):
        container.mux(packet)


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
    longer side, with the sound of those frames when it has sound. Returns how many
    frames were written."""
    w, h, own, _ = info(path)
    own = own or 16.0
    fps = fps or own
    size = fitted((w, h), longest)
    written = [0]
    first: list[float] = []

    def frames() -> Iterator[Any]:
        for img in itertools.islice(_frames(path, fps, start, end, size, first),
                                    first_frame, None):
            written[0] += 1
            yield img

    sound = None
    if has_audio(path):
        def sound() -> array.array | None:
            # Frames are picked by their place from the first one shown: the sound
            # starts that far after that frame's time.
            t0 = (first[0] if first else start) + first_frame / fps
            return _heard(path, t0, _count(written[0] / fps))
    return _write(frames(), out, fps, size, sound)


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


def join(parts: list[Part], out: Path, *, fps: float, size: tuple[int, int] | None = None,
         sound_from: Path | None = None, sound: bool = True) -> int:
    """Join `parts` into one video at `out`, one frame at a time, with their sound (see
    the module's text; none with `sound` False). With `sound_from`, the parts are
    pieces of one continuous video: the sound is that file's own, whole, from its
    start, and not the parts'. Returns the frame count."""
    if not parts:
        raise MontageError("nothing to join")
    if size is None:
        w, h, _, _ = info(parts[0].path)
        size = (w, h)
    size = _even(size)

    counts = [0] * len(parts)
    starts = [p.start for p in parts]

    def frames() -> Iterator[Any]:
        for i, part in enumerate(parts):
            for img in _part_frames(part, i):
                counts[i] += 1
                yield img

    def _part_frames(part: Part, i: int) -> Iterator[Any]:
        # Only the end of a part is changed: keep that much back while streaming.
        keep = (RAMP if part.toward is not None else 0) + part.drop_end
        held: deque[Any] = deque()
        emitted = False
        first: list[float] = []
        for img in _frames(part.path, fps, part.start, part.end, size, first):
            if len(first) == 1 and not held and not emitted:
                starts[i] = first[0]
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

    make: Callable[[], array.array | None] | None = None
    if not sound:
        pass
    elif sound_from is not None:
        if has_audio(sound_from):
            def make() -> array.array | None:
                return _heard(sound_from, first_time(sound_from), _count(sum(counts) / fps))
    elif any(has_audio(p.path) for p in parts):
        def make() -> array.array | None:
            return _mixed(parts, counts, starts, fps)
    return _write(frames(), out, fps, size, make)
