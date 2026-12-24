"""A character's voice: a short recording and the words it says, which a voice model
says any line in the voice of. This module reads the audio, wherever it comes from (the
`voice` package, or a recording of the person's), and keeps it in one form: mono FLAC,
up to 48 kHz, with nothing of the first file but its sound.
"""
from __future__ import annotations

import io
import math
from array import array
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

#: The length of a voice, in seconds: what the voice model takes (`models/voice`).
MIN_SECONDS, MAX_SECONDS = 3.0, 30.0
#: The largest file read.
MAX_BYTES = 20 * 1024 * 1024
#: The rate a voice is kept at; one recorded at a lower rate keeps its own.
RATE = 48_000
#: The loudest sample (of 32767) under which a recording is taken as silent: -50 dBFS.
SILENT = 104
#: How many steps an audio's shape is drawn in, and the rate they are measured at.
PEAKS, PEAKS_RATE = 36, 8_000
#: The lowest a step is drawn, so that a pause still shows.
PEAK_MIN = 0.12


class VoiceError(ValueError):
    """An audio that cannot be a voice; `code` says why, for a page to say it."""

    def __init__(self, message: str, code: str, seconds: float | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.seconds = seconds


@dataclass(frozen=True)
class Recording:
    """An audio read whole: its samples (mono, 16 bits) and their rate."""
    samples: array
    rate: int

    @property
    def seconds(self) -> float:
        return round(len(self.samples) / self.rate, 2)


def _decode(source: io.BytesIO | str, rate: int | None, limit: float | None) -> Recording:
    """The first audio stream, mono; `rate` None keeps its own, up to `RATE`. Reading
    stops a little past `limit` seconds: a file of hours is not decoded to be refused."""
    import av

    try:
        with av.open(source) as container:
            if not container.streams.audio:
                raise VoiceError("the file has no sound in it", "not_audio")
            stream = container.streams.audio[0]
            rate = rate or min(stream.codec_context.sample_rate or RATE, RATE)
            to = av.AudioResampler(format="s16", layout="mono", rate=rate)
            samples = array("h")
            most = None if limit is None else int((limit + 1) * rate)
            for frame in container.decode(stream):
                for part in to.resample(frame):
                    samples.frombytes(bytes(part.planes[0])[:part.samples * 2])
                if most is not None and len(samples) > most:
                    break
            else:
                for part in to.resample(None):
                    samples.frombytes(bytes(part.planes[0])[:part.samples * 2])
    except (av.FFmpegError, OSError, ValueError) as exc:
        if isinstance(exc, VoiceError):
            raise
        raise VoiceError("the file is not an audio that can be read", "not_audio") from None
    return Recording(samples, rate)


def read(data: bytes) -> Recording:
    """An audio that can be a voice. Raises VoiceError: not an audio, too short, too long,
    silent."""
    if len(data) > MAX_BYTES:
        raise VoiceError(f"the file is larger than {MAX_BYTES // 2**20} MB", "too_large")
    found = _decode(io.BytesIO(data), None, MAX_SECONDS)
    if found.seconds > MAX_SECONDS:
        raise VoiceError(f"the recording is longer than {MAX_SECONDS:g} seconds: a voice takes "
                         f"{MIN_SECONDS:g} to {MAX_SECONDS:g} (10 to 20 is best)", "too_long")
    if found.seconds < MIN_SECONDS:
        raise VoiceError(f"the recording has {found.seconds:g} seconds: a voice takes "
                         f"{MIN_SECONDS:g} to {MAX_SECONDS:g} (10 to 20 is best)", "too_short",
                         found.seconds)
    if max(max(found.samples), -min(found.samples)) < SILENT:
        raise VoiceError("the recording is silent", "silent")
    return found


def flac(recording: Recording) -> bytes:
    """The recording as a FLAC file."""
    import av

    out = io.BytesIO()
    with av.open(out, "w", format="flac") as container:
        stream = container.add_stream("flac", rate=recording.rate, layout="mono", format="s16")
        step = recording.rate
        for at in range(0, len(recording.samples), step):
            part = recording.samples[at:at + step]
            frame = av.AudioFrame(format="s16", layout="mono", samples=len(part))
            frame.sample_rate, frame.pts = recording.rate, at
            frame.planes[0].update(part.tobytes().ljust(frame.planes[0].buffer_size, b"\0"))
            container.mux(stream.encode(frame))
        container.mux(stream.encode(None))
    return out.getvalue()


def peaks(recording: Recording) -> list[float]:
    """The shape of an audio, to draw: its loudness in `PEAKS` steps, the loudest 1."""
    samples = recording.samples
    size = len(samples) / PEAKS
    loud = []
    for i in range(PEAKS):
        part = samples[int(i * size):int((i + 1) * size)]
        loud.append(math.sqrt(sum(s * s for s in part) / len(part)) if part else 0.0)
    top = max(loud) or 1.0
    return [round(max(PEAK_MIN, (one / top) ** 0.8), 2) for one in loud]


@lru_cache(maxsize=128)
def _shape(path: str, stamp: float) -> tuple[float, ...]:
    return tuple(peaks(_decode(path, PEAKS_RATE, 60.0)))


def shape_of(path: Path) -> list[float] | None:
    """The shape of an audio file, kept per file; None for one that cannot be read."""
    try:
        return list(_shape(str(path), path.stat().st_mtime))
    except (VoiceError, OSError):
        return None
