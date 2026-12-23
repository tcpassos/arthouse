"""The small JSON files that keep what was chosen for the models: which file is in use
(choices), its recipe (profiles), where it came from (sources), which roles of the deploy
config were applied (roles) and which files were deleted for another (removed).

They sit in the data directory or, where ARTHOUSE_MODEL_STATE_DIR names one, in a folder
beside the models: on a pod whose models outlive it and whose data does not (a Runpod
Global volume alone), the next pod then finds the choices with the files. Such a folder
may be an object store that several machines share, with no locks: a file is written
whole, and one that is there and cannot be read is never written over.
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import threading
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)
_lock = threading.Lock()
#: Between two readings of a file that did not parse: another machine may be writing it.
RETRY = 0.3


class Unreadable(ValueError):
    """The file is there and is not valid: it is left as it is."""


def read(path: Path) -> dict[str, Any]:
    """What the file holds; {} when it is not there. Raises Unreadable."""
    for last in (False, True):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        except (OSError, ValueError) as exc:
            if last:
                raise Unreadable(f"{path} cannot be read ({exc}); it was left as it is") from None
        else:
            if isinstance(data, dict):
                return data
            if last:
                raise Unreadable(f"{path} does not hold what arthouse writes there; it was "
                                 "left as it is")
        time.sleep(RETRY)
    return {}


def load(path: Path) -> dict[str, Any]:
    """What the file holds; {} when it is not there or cannot be read."""
    try:
        return read(path)
    except Unreadable as exc:
        logger.warning("%s", exc)
        return {}


def change(path: Path, edit: Callable[[dict[str, Any]], None]) -> None:
    """Read the file, apply `edit` and write it whole. Raises Unreadable, and writes
    nothing, when it is there and cannot be read."""
    with _lock:
        data = read(path)
        edit(data)
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
        try:
            part.write_text(json.dumps(data, indent=2), encoding="utf-8")
            os.replace(part, path)
        finally:
            part.unlink(missing_ok=True)


def adopt(names: list[str], old: Path, new: Path) -> None:
    """Copy each of these files from `old` to `new` where `new` has none yet: a machine
    that kept them with its data starts keeping them with the models."""
    for name in names:
        try:
            if (old / name).is_file() and not (new / name).exists():
                new.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(old / name, new / name)
        except OSError:
            logger.warning("could not copy %s to %s", old / name, new, exc_info=True)
