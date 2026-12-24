"""The poses a user makes on the mannequin of `edit_pose`, as arthouse keeps them.

A pose is a record in `poses/<id>.json`, made when the page opens: where it came from, the
sizes it may have, what the page opens with, and what the page saved. Once saved it is also
a finished generation (`generate.POSE`) under the same id, whose image is the mannequin's
body, so that `get_generation` shows it and `render` and `edit` follow it. The other
pictures of the pose, each for a kind of control file, are beside that image.

A picture is made with a pose, not with whatever the page saves later: from then on the
pose stays as it was, and `edit_pose` opens a copy of it.
"""
from __future__ import annotations

import io
import json
import threading
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import mcp_pose
from PIL import Image
from pydantic import BaseModel, Field, ValidationError

from arthouse import canvas
from arthouse.render.generate import POSE, Generation, save_generation

#: The guide that stands for the pose where one picture has to: the easiest to read.
SHOWN = "mesh"


class PoseRefused(ValueError):
    """The pose cannot be opened, saved or used. The message says what to do."""


class Record(BaseModel):
    id: str
    #: The image model it is for: the one whose sizes it was offered.
    model: str
    #: The picture its people came from.
    source_id: str | None = None
    #: How many people were read there, and whether `edit` can give one of them the pose
    #: with `model`.
    found: int = 0
    changes: bool = False
    #: The sizes of picture the page offers, the first one first.
    sizes: list[tuple[int, int]] = Field(min_length=1)
    #: What the page opens with: the people read in a picture (as `mcp_pose.pose_config`
    #: takes them) or an earlier pose. With neither, a person standing.
    points: dict[str, Any] | None = None
    start: dict[str, Any] | None = None
    #: What the page saved last.
    pose: dict[str, Any] | None = None
    #: The generations made with it.
    used_by: list[str] = Field(default_factory=list)

    @property
    def people(self) -> int:
        return len((self.pose or {}).get("figures") or [])


def _path(data_dir: Path, pose_id: str) -> Path:
    return data_dir / "poses" / f"{canvas.safe_id(pose_id)}.json"


def load(data_dir: Path, pose_id: str) -> Record | None:
    try:
        return Record.model_validate_json(_path(data_dir, pose_id).read_text(encoding="utf-8"))
    except (FileNotFoundError, canvas.MaskError, ValidationError):
        return None


def keep(data_dir: Path, record: Record) -> None:
    path = _path(data_dir, record.id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(record.model_dump_json(), encoding="utf-8")


def is_free(record: Record, failed: Callable[[str], bool]) -> bool:
    """Whether the pose may still change: no picture was made with it, or only ones that
    `failed`, and none is being made."""
    return not _held[record.id] and all(failed(one) for one in record.used_by)


#: The poses a picture is being made with now, and what keeps a page (its tools run on
#: another thread) from changing one between a check and a write.
_held: Counter[str] = Counter()
_lock = threading.Lock()


@contextmanager
def held(pose_ids: Iterable[str]) -> Iterator[None]:
    """Keep these poses as they are, from reading one until the picture has started (`used`)
    or was refused. Other ids are let through."""
    ids = list(pose_ids)
    with _lock:
        _held.update(ids)
    try:
        yield
    finally:
        with _lock:
            _held.subtract(ids)
            for one in ids:
                if not _held[one]:
                    del _held[one]


def used(data_dir: Path, pose_id: str, generation_id: str) -> None:
    """The generation `generation_id` is being made with the pose."""
    with _lock:
        record = load(data_dir, pose_id)
        if record is not None:
            keep(data_dir, record.model_copy(update={
                "used_by": [*record.used_by, generation_id]}))


def resized(pose: dict[str, Any], size: tuple[int, int]) -> dict[str, Any]:
    """The pose for a picture of another size: the camera stays, and sees as much from top
    to bottom as before."""
    return {**pose, "size": list(size)}


def guide_path(images_dir: Path, pose_id: str, guide: str) -> Path:
    name = canvas.safe_id(pose_id)
    return images_dir / (f"{name}.png" if guide == SHOWN else f"{name}-{guide}.png")


def save(data_dir: Path, images_dir: Path, generations_dir: Path, record: Record,
         pose: Any, guides: Any, size_name: str, failed: Callable[[str], bool]) -> Generation:
    """Store what the page sent for `record`, unless a picture was made with it. `size_name`
    is what the model calls the size, or the size itself."""
    try:
        checked = mcp_pose.read_pose(pose)
        pictures = mcp_pose.read_guides(guides, checked["size"])
    except mcp_pose.PoseError as exc:
        raise PoseRefused(str(exc)) from exc
    width, height = checked["size"]
    if (width, height) not in record.sizes:
        raise PoseRefused("the pose is not of a size this page was given")
    if set(pictures) != set(mcp_pose.GUIDES):
        raise PoseRefused("a picture of the pose is missing")
    for name, png in pictures.items():
        try:
            with Image.open(io.BytesIO(png), formats=("PNG",)) as img:
                img.load()
        except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as exc:
            raise PoseRefused(f"the picture '{name}' of the pose cannot be read") from exc
    gen = Generation(
        id=record.id, model=record.model, operation=POSE, status="done", prompt_id="",
        prompt="", seed=0, size=size_name, width=width, height=height,
        source_id=record.source_id,
        images=[str(guide_path(images_dir, record.id, SHOWN))])
    with _lock:
        if not is_free(load(data_dir, record.id) or record, failed):
            raise PoseRefused("a picture was already made with this pose: ask in the chat to "
                              "open it again, to make another from it")
        images_dir.mkdir(parents=True, exist_ok=True)
        for name, png in pictures.items():
            guide_path(images_dir, record.id, name).write_bytes(png)
        # A record without its generation is a pose still to be saved; the other way round
        # would be a pose that cannot be opened.
        keep(data_dir, record.model_copy(update={"pose": checked, "used_by": []}))
        save_generation(generations_dir, gen)
    return gen


# --- the people read in a picture ----------------------------------------------------------

#: Goes up when a picture would be read in another way: what was kept before is read again.
READER = 1


def _read_path(data_dir: Path, generation_id: str) -> Path:
    return data_dir / "poses" / "read" / f"{canvas.safe_id(generation_id)}.json"


def _mark(image: str) -> list[int]:
    """Tells a picture from another one kept later under the same id."""
    about = Path(image).stat()
    return [READER, about.st_mtime_ns, about.st_size]


def kept_read(data_dir: Path, source: Generation) -> dict[str, Any] | None:
    """What was read in this picture: its `people`, and the pose last opened with them."""
    try:
        kept = json.loads(_read_path(data_dir, source.id).read_text(encoding="utf-8"))
        return kept if kept["mark"] == _mark(source.images[0]) and kept["people"] else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def keep_read(data_dir: Path, source: Generation, people: list[dict[str, Any]],
              pose_id: str | None = None) -> None:
    path = _read_path(data_dir, source.id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"mark": _mark(source.images[0]), "people": people,
                                "pose_id": pose_id}), encoding="utf-8")
