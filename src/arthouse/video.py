"""What arthouse reads from a video it saved: its length and size, and a contact sheet.
From an audio, its length.

A language model cannot watch a video, and not every chat shows the player of
`play_video`. The contact sheet is what both get to look at: four small frames along
the clip and the last frame large, because the last frame is where the next clip
continues from.
"""
from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any

#: Width of the sheet, and how many small frames run along its top.
SHEET_WIDTH = 1024
SMALL_FRAMES = 4


class VideoError(ValueError):
    """A file that could not be read as a video."""


@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    fps: float
    frames: int

    @property
    def duration_seconds(self) -> float:
        return round(self.frames / self.fps, 2) if self.fps else 0.0


def _decode(path: Path, picks: set[int] | None) -> tuple[int, float, dict[int, Any], Any]:
    """One pass over the video: (frame count, fps, the picked frames, the last frame).
    With `picks` None nothing is kept but the count."""
    import av

    try:
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            fps = float(stream.average_rate or 0)
            kept: dict[int, Any] = {}
            last, count = None, 0
            for frame in container.decode(stream):
                if picks is not None:
                    if count in picks:
                        kept[count] = frame
                    last = frame
                count += 1
    except (av.FFmpegError, IndexError, OSError) as exc:
        raise VideoError(f"{path.name} could not be read as a video: {exc}") from None
    if not count:
        raise VideoError(f"{path.name} has no frames")
    return count, fps, kept, last


def read(path: Path) -> tuple[VideoInfo, bytes]:
    """The video's size and length, and its contact sheet as a JPEG."""
    from PIL import Image

    count, _, _, _ = _decode(path, None)
    # Along the clip but never the last frame, which has the lower part to itself.
    picks = sorted({min(count - 1, round(i * (count - 1) / SMALL_FRAMES))
                    for i in range(SMALL_FRAMES)})
    count, fps, kept, last = _decode(path, set(picks))
    info = VideoInfo(width=last.width, height=last.height, fps=round(fps, 3), frames=count)

    large = last.to_image().convert("RGB")
    large.thumbnail((SHEET_WIDTH, SHEET_WIDTH))
    cell = large.width // SMALL_FRAMES
    small = []
    for index in picks:
        img = kept[index].to_image().convert("RGB")
        # As wide as its cell whatever the shape, so a tall video leaves no gaps.
        small.append(img.resize((cell, max(1, round(cell * img.height / img.width)))))
    top = max(img.height for img in small)
    sheet = Image.new("RGB", (large.width, top + large.height), (0, 0, 0))
    for position, img in enumerate(small):
        sheet.paste(img, (position * cell, 0))
    sheet.paste(large, (0, top))
    buffer = io.BytesIO()
    sheet.save(buffer, format="JPEG", quality=85)
    return info, buffer.getvalue()


def audio_seconds(path: Path) -> float:
    """How long an audio file is, by what it decodes to: a file written as a stream does
    not always say."""
    import av

    try:
        with av.open(str(path)) as container:
            stream = container.streams.audio[0]
            seconds = sum(frame.samples / frame.sample_rate for frame in container.decode(stream))
    except (av.FFmpegError, IndexError, OSError) as exc:
        raise VideoError(f"{path.name} could not be read as an audio: {exc}") from None
    if not seconds:
        raise VideoError(f"{path.name} has no sound")
    return round(seconds, 2)


def has_audio(path: Path) -> bool:
    """Whether the video has a sound track. False when it cannot be read."""
    import av

    try:
        with av.open(str(path)) as container:
            return bool(container.streams.audio)
    except (av.FFmpegError, OSError):
        return False
