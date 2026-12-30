"""Files written by one task while another reads them (arthouse.files)."""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import pytest

from arthouse import files
from arthouse.render.generate import (
    Generation,
    list_generations,
    load_generation,
    save_generation,
)


@pytest.fixture
def no_wait(monkeypatch):
    monkeypatch.setattr(files, "WAIT", 0)


def _gen(prompt: str) -> Generation:
    return Generation(id="g1", model="m", operation="generate", status="done", prompt_id="p",
                      prompt=prompt, seed=1, size="s", width=1, height=1, params={},
                      comfyui_url="http://x")


def _refuse(monkeypatch, owner, name: str, times: int) -> list[int]:
    """Make `owner.name` raise PermissionError its first `times` calls."""
    real, calls = getattr(owner, name), []

    def refused(*args, **kwargs):
        calls.append(1)
        if len(calls) <= times:
            raise PermissionError("held")
        return real(*args, **kwargs)

    monkeypatch.setattr(owner, name, refused)
    return calls


def test_a_generation_being_saved_reads_as_it_was(tmp_path, monkeypatch):
    save_generation(tmp_path, _gen("old"))
    seen = []
    real = os.replace

    def replace(src, dst):
        seen.append((load_generation(tmp_path, "g1").prompt, list_generations(tmp_path)[1]))
        real(src, dst)

    monkeypatch.setattr(os, "replace", replace)
    save_generation(tmp_path, _gen("new"))
    assert seen == [("old", 1)]
    assert load_generation(tmp_path, "g1").prompt == "new"
    assert [p.name for p in tmp_path.iterdir()] == ["g1.json"]


def test_reads_during_many_saves_never_fail(tmp_path):
    gen = _gen("x" * 4000)
    save_generation(tmp_path, gen)
    done, errors, reads = threading.Event(), [], []

    def read():
        while not done.is_set():
            try:
                reads.append(load_generation(tmp_path, "g1").id)
            except Exception as exc:  # noqa: BLE001 - any failure is what is looked for
                errors.append(repr(exc))
            time.sleep(0.001)  # Windows refuses the save while the file is open

    reader = threading.Thread(target=read)
    reader.start()
    try:
        for _ in range(300):
            save_generation(tmp_path, gen)
    finally:
        done.set()
        reader.join()
    assert reads and not errors


def test_a_failed_write_keeps_the_file(tmp_path, monkeypatch, no_wait):
    path = tmp_path / "a.json"
    files.write_text(path, "old")
    calls = _refuse(monkeypatch, os, "replace", files.TRIES)
    with pytest.raises(PermissionError):
        files.write_text(path, "new")
    assert len(calls) == files.TRIES
    assert files.read_text(path) == "old"
    assert [p.name for p in tmp_path.iterdir()] == ["a.json"]


def test_a_file_held_for_a_moment_is_tried_again(tmp_path, monkeypatch, no_wait):
    path = tmp_path / "sub" / "a.json"
    _refuse(monkeypatch, os, "replace", 2)
    files.write_text(path, "text")
    _refuse(monkeypatch, Path, "read_text", 2)
    assert files.read_text(path) == "text"


def test_an_id_that_names_no_generation(tmp_path):
    assert load_generation(tmp_path, "gone") is None
    for bad in ("a\0b", "a?b", "\ud800"):
        assert load_generation(tmp_path, bad) is None
