"""Which Civitai model version an installed file is.

A file from Civitai is one version of a model there. arthouse learns the version id in two
ways: from the link, when `install_file` downloaded the file, and from the file's
SHA-256, which Civitai can look up, for a file that was already on the disk. Either way
the answer is kept in a small file in the data directory, like `choices.py`, so a render
can say which Civitai resources it used (see `render/pnginfo.py`).

The file's size is kept with the answer (and its modification time, when arthouse read the
file itself): a file of the same name that differs is another file, and the record no
longer applies. "Civitai does not know this file" is an answer too, kept for a week.
"""
from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from pathlib import Path

import httpx

FILE_NAME = "sources.json"
BY_HASH = "https://civitai.com/api/v1/model-versions/by-hash/"
logger = logging.getLogger(__name__)
_lock = threading.Lock()


def _key(folder: str, name: str) -> str:
    return f"{folder}/{name.replace(chr(92), '/')}"


def _read(data_dir: Path) -> dict:
    path = data_dir / FILE_NAME
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def _write(data_dir: Path, key: str, entry: dict) -> None:
    with _lock:
        data = _read(data_dir)
        data[key] = entry
        data_dir.mkdir(parents=True, exist_ok=True)
        (data_dir / FILE_NAME).write_text(json.dumps(data, indent=2), encoding="utf-8")


def _entry(data_dir: Path, folder: str, name: str, models_dir: Path | None) -> dict | None:
    """The record for `folder/name`, unless the file on the disk is no longer that file."""
    entry = _read(data_dir).get(_key(folder, name))
    if not isinstance(entry, dict):
        return None
    if models_dir is not None:
        try:
            where = entry.get("path")
            stat = (Path(where) if isinstance(where, str) else models_dir / folder / name).stat()
        except OSError:
            return entry
        if stat.st_size != entry.get("size") or entry.get("mtime", stat.st_mtime_ns) != stat.st_mtime_ns:
            return None
    return entry


def record(data_dir: Path, folder: str, name: str, *, civitai_version: int | None = None,
           hf_repo: str | None = None, size: int) -> None:
    """Remember where `folder/name` came from: the Civitai model version
    `civitai_version`, or the Hugging Face repository `hf_repo`."""
    entry: dict = {"size": int(size)}
    if civitai_version is not None:
        entry["civitai_version"] = int(civitai_version)
    if hf_repo:
        entry["hf_repo"] = hf_repo
    _write(data_dir, _key(folder, name), entry)


def page_key(data_dir: Path, folder: str, name: str, *,
             models_dir: Path | None = None) -> str | None:
    """The page `pages.read` knows this file by, or None when its origin is unknown."""
    entry = _entry(data_dir, folder, name, models_dir)
    if not entry:
        return None
    if isinstance(entry.get("civitai_version"), int):
        return f"civitai:{entry['civitai_version']}"
    if isinstance(entry.get("hf_repo"), str):
        return f"huggingface:{entry['hf_repo']}"
    return None


#: Seconds a "Civitai does not know this file" answer holds: a model published there
#: later is then found.
UNKNOWN_FOR = 7 * 24 * 3600


def is_known(data_dir: Path, folder: str, name: str, *, models_dir: Path | None = None) -> bool:
    """True when there is an answer for `folder/name`: a version, where it was
    downloaded from, or a recent "not on Civitai"."""
    entry = _entry(data_dir, folder, name, models_dir)
    if entry is None:
        return False
    if "civitai_version" in entry and entry["civitai_version"] is None:
        checked = entry.get("checked")
        return isinstance(checked, (int, float)) and time.time() - checked < UNKNOWN_FOR
    return True


def civitai_version(data_dir: Path, folder: str, name: str, *,
                    models_dir: Path | None = None) -> int | None:
    """The Civitai version id recorded for `folder/name`, or None.

    With `models_dir` (ComfyUI's models folder on a shared disk), a file that is there
    with another size than the recorded one gets None.
    """
    entry = _entry(data_dir, folder, name, models_dir)
    version = entry.get("civitai_version") if entry else None
    return version if isinstance(version, int) else None


def identify(data_dir: Path, models_dir: Path, folder: str, name: str, *,
             path: Path | None = None,
             transport: httpx.BaseTransport | None = None) -> int | None:
    """Ask Civitai which model version the file `folder/name` is, by its SHA-256.

    Reads the whole file, so it takes a while for a large one: run it off the event
    loop. Only the hash is sent. `path` is where the file is, when the caller found it
    in another of ComfyUI's folders for that kind than `models_dir/folder`. The answer is recorded, also when Civitai does not know
    the file. When the file cannot be read or Civitai cannot be reached, nothing is
    recorded and the next call tries again.
    """
    try:
        if path is None:
            root = (models_dir / folder).resolve()
            path = (root / name).resolve()
            if not path.is_relative_to(root):
                return None
        if not path.is_file():
            return None
        before = path.stat()
        # A file asked about before and not changed since: its hash is known.
        earlier = _read(data_dir).get(_key(folder, name))
        if (isinstance(earlier, dict) and isinstance(earlier.get("sha256"), str)
                and earlier.get("size") == before.st_size
                and earlier.get("mtime") == before.st_mtime_ns):
            sha = earlier["sha256"]
        else:
            digest = hashlib.sha256()
            with path.open("rb") as handle:
                while block := handle.read(8 * 2**20):
                    digest.update(block)
            sha = digest.hexdigest()
        with httpx.Client(transport=transport, timeout=20.0, follow_redirects=True,
                          headers={"user-agent": "arthouse"}) as client:
            response = client.get(BY_HASH + sha)
        if response.status_code == 404:
            version = None
        else:
            response.raise_for_status()
            version = response.json().get("id")
            if not isinstance(version, int):
                return None
    except (OSError, httpx.HTTPError, ValueError) as exc:
        logger.warning("could not look up %s/%s on Civitai: %s", folder, name, exc)
        return None
    _write(data_dir, _key(folder, name), {"civitai_version": version, "size": before.st_size,
                                         "mtime": before.st_mtime_ns, "sha256": sha,
                                         "path": str(path), "checked": int(time.time())})
    return version
