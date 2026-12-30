"""Small text files that one task writes while another reads them.

A file written in place is empty for a moment, then half there. Here it is written
beside its target and moved over it, so a reader finds the text from before or the new
one, whole. Windows refuses the move while a reader has the target open, and refuses the
reader while the move is under way: both try again for a moment.
"""
from __future__ import annotations

import os
import time
import uuid
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path

#: Tries at a file another task holds for a moment, and the seconds between two of them.
TRIES = 5
WAIT = 0.03


def _patiently[T](act: Callable[[], T]) -> T:
    for _ in range(TRIES - 1):
        try:
            return act()
        except PermissionError:
            time.sleep(WAIT)
    return act()


def read_text(path: Path) -> str:
    """The text of the file. Raises OSError, FileNotFoundError when it is not there."""
    return _patiently(lambda: path.read_text(encoding="utf-8"))


def write_text(path: Path, text: str) -> None:
    """Put `text` in the file in one step, making its folder. Raises OSError when it
    cannot be written: the file then stays as it was."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # Not named like the target: a folder is listed by the suffix of its files.
    part = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        part.write_text(text, encoding="utf-8")
        _patiently(lambda: os.replace(part, path))
    finally:
        with suppress(OSError):  # what went wrong above is what the caller has to see
            part.unlink(missing_ok=True)
