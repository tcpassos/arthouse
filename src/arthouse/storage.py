"""Where the models and the person's own data are kept, and what the chat installed.

`check_environment` reports this under `storage`, so the chat can answer "where are my
files?" in plain words: for each of the two folders, what it is (a volume, the
machine's own disk, a Runpod Global volume, this computer), how full it is, and what
happens to it when the machine stops or is deleted.

The same report lists what the chat installed earlier and is no longer on the disk.
`installed.json` in the data directory keeps each package `install_package` started
and each file `install_file` downloaded, with its link. The data directory outlives the
models folder in the setup where that matters most: models on a Runpod Global volume,
which Runpod deletes after a long idle time, and data on a Network volume. A new
models folder then shows what to install again; the pod's own config is installed
again at boot without asking.
"""
from __future__ import annotations

import json
import logging
import os
import re
import shutil
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

FILE_NAME = "installed.json"
logger = logging.getLogger(__name__)
_lock = threading.Lock()

GB = 1 << 30

#: What happens to each kind of place, for the person.
KEPT_VOLUME = "kept when the machine stops or is deleted"
KEPT_GLOBAL = ("kept when the pod stops or is deleted; Runpod deletes a Global volume after "
               "15 days with no balance on the account or 180 days without paid use, and "
               "then the models are downloaded again")
KEPT_COMPUTER = "on this computer, or a drive attached to it"

#: A file in the models folder that names it, so a replaced or emptied folder shows.
MARKER = ".arthouse-models-id"
#: How long what a replaced models folder lost is offered again, in seconds.
OFFER_FOR = 3 * 24 * 3600


# ----- what the chat installed ---------------------------------------------------------

def _read(data_dir: Path) -> dict:
    path = data_dir / FILE_NAME
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError):
        logger.warning("%s cannot be read; starting it again", path)
        return {}
    return data if isinstance(data, dict) else {}


def _update(data_dir: Path, change: Callable[[dict], None]) -> None:
    with _lock:
        data = _read(data_dir)
        change(data)
        try:
            data_dir.mkdir(parents=True, exist_ok=True)
            fd, part = tempfile.mkstemp(dir=data_dir, prefix=FILE_NAME + ".", suffix=".part")
            with os.fdopen(fd, "w", encoding="utf-8") as out:
                json.dump(data, out, indent=2)
            os.replace(part, data_dir / FILE_NAME)
        except OSError:  # a list that cannot be kept never fails the install itself
            logger.warning("could not write %s", data_dir / FILE_NAME, exc_info=True)


def _marker(models: Path | None) -> str | None:
    """The id written in the models folder, or None when it has none."""
    if models is None:
        return None
    try:
        return (models / MARKER).read_text(encoding="utf-8").strip() or None
    except OSError:
        return None


def _mark(data: dict, models: Path | None) -> None:
    """Make the models folder and the list name the same id: what the list holds is
    then what this folder had."""
    if models is None:
        return
    current = _marker(models)
    if current is None:
        current = uuid.uuid4().hex
        try:
            (models / MARKER).write_text(current, encoding="utf-8")
        except OSError:
            return
    data["models_id"] = current
    data.pop("lost_since", None)


def record_package(data_dir: Path, name: str, *, models: Path | None = None) -> None:
    """Remember that the chat installed the package (or add-on) `name` into `models`."""
    def change(data: dict) -> None:
        names = [n for n in data.get("packages", []) if isinstance(n, str)]
        if name not in names:
            data["packages"] = [*names, name]
        _mark(data, models)
    _update(data_dir, change)


def record_file(data_dir: Path, *, kind: str, folder: str, name: str, url: str,
                models: Path | None = None) -> None:
    """Remember that the chat downloaded `folder/name` from `url`, as a file of `kind`."""
    def change(data: dict) -> None:
        files = data.get("files")
        files = files if isinstance(files, dict) else {}
        files[f"{folder}/{name}"] = {"kind": kind, "url": url}
        data["files"] = files
        _mark(data, models)
    _update(data_dir, change)


def forget_file(data_dir: Path, *, folder: str, name: str) -> None:
    """The person had `folder/name` deleted: it is not offered again as lost."""
    def change(data: dict) -> None:
        if isinstance(data.get("files"), dict):
            data["files"].pop(f"{folder}/{name}", None)
    _update(data_dir, change)


def replaced(data_dir: Path, models: Path) -> bool:
    """True when `models` is not the folder the list was made for (a new or emptied one),
    for `OFFER_FOR` after that was first seen. Then the folder is taken as the list's
    own: what it lost is offered for a while, not in every chat for good."""
    if not models.is_dir():
        return False
    data = _read(data_dir)
    known = data.get("models_id")
    if not known or _marker(models) == known:
        return False
    since = data.get("lost_since")
    if not isinstance(since, (int, float)):
        _update(data_dir, lambda d: d.setdefault("lost_since", time.time()))
        return True
    if time.time() - since < OFFER_FOR:
        return True
    _update(data_dir, lambda d: _mark(d, models))
    return False


def recorded(data_dir: Path) -> tuple[list[str], list[dict[str, str]]]:
    """The packages and the files the chat installed: (names, [{kind, folder, file, url}])."""
    data = _read(data_dir)
    names = [n for n in data.get("packages", []) if isinstance(n, str)]
    files = []
    raw = data.get("files")
    for key, entry in (raw.items() if isinstance(raw, dict) else ()):
        if not (isinstance(entry, dict) and isinstance(entry.get("url"), str) and "/" in key):
            continue
        folder, _, name = key.rpartition("/")
        files.append({"kind": str(entry.get("kind") or ""), "folder": folder,
                      "file": name, "url": entry["url"]})
    return names, files


# ----- where a folder is -----------------------------------------------------------------

def _mounts(path: str) -> list[tuple[str, str, str]]:
    """(mount point, file system type, what is mounted) of each mount, from /proc/mounts."""
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    found = []
    for line in lines:
        parts = line.split()
        if len(parts) >= 3:
            # Spaces and the like are written as octal escapes (\040).
            point = re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), parts[1])
            found.append((point, parts[2], parts[0]))
    return found


def _holder(path: Path, mounts: list[tuple[str, str, str]]) -> tuple[str, str, str] | None:
    """The deepest mount that holds `path`."""
    best = None
    for point, kind, source in mounts:
        root = Path(point)
        if (path == root or root in path.parents) and (best is None or len(point) > len(best[0])):
            best = (point, kind, source)
    return best


def in_container(env: Mapping[str, str]) -> bool:
    return bool(env.get("RUNPOD_POD_ID") or env.get("VAST_CONTAINERLABEL")
                or Path("/.dockerenv").exists() or Path("/run/.containerenv").exists())


def place(path: Path, *, env: Mapping[str, str], object_store: bool = False,
          mounts_file: str = "/proc/mounts") -> dict[str, Any]:
    """What `path` is on, how full that is, and what happens to it.

    `object_store` is true for the models folder when the pod found it on an object
    store (the image's COMFY_MODELS_OBJECT_STORE): a Runpod Global volume there.
    """
    real = path.resolve()
    out: dict[str, Any] = {"path": str(path)}
    if real != path:
        out["real_path"] = str(real)
    runpod, vast = bool(env.get("RUNPOD_POD_ID")), bool(env.get("VAST_CONTAINERLABEL"))
    if not in_container(env):
        out.update(on="this computer's disk", kept=KEPT_COMPUTER)
    else:
        holder = _holder(real, _mounts(mounts_file))
        point, fs, source = holder if holder else ("/", "", "")
        if object_store:
            out.update(on="Runpod Global volume" if runpod else "an object storage volume",
                       kept=KEPT_GLOBAL if runpod else KEPT_VOLUME)
            return out  # its size is not a disk's: an object store reports none that holds
        if point == "/" or fs == "overlay":
            if runpod:
                out.update(on="the pod's own disk", kept="lost when the pod stops")
            elif vast:
                out.update(on="the instance's own disk",
                           kept="kept when the instance stops, lost when it is destroyed")
            else:
                out.update(on="the container's own disk", kept="lost when the container is deleted")
        elif runpod:
            # The pod's own volume can be on a shared file system too: over NFS in a folder
            # named after the pod (seen in CA-MTL-1), or with a source that says nothing
            # (`mfs#eu-se-1.runpod.net:9421`). Runpod names an attached Network volume in
            # RUNPOD_VOLUME_ID; without it, the files are the pod's and go with it.
            shared = fs.startswith(("nfs", "fuse"))
            own_folder = env["RUNPOD_POD_ID"] in source.split("/")
            if shared and not own_folder and env.get("RUNPOD_VOLUME_ID"):
                out.update(on="Runpod Network volume", kept=KEPT_VOLUME)
            else:
                out.update(on="the pod's volume disk",
                           kept="kept when the pod stops, lost when it is deleted")
            if shared and not own_folder:
                return out  # its size is the cluster's, not the volume's
        elif vast:
            out.update(on="Vast volume", kept=KEPT_VOLUME)
        else:
            out.update(on=f"the volume or folder attached at {point}", kept=KEPT_VOLUME)
    try:
        usage = shutil.disk_usage(real if real.exists() else real.parent)
    except OSError:
        return out
    out["used_gb"] = round(usage.used / GB, 1)
    out["size_gb"] = round(usage.total / GB, 1)
    out["free_gb"] = round(usage.free / GB, 1)
    return out


NOTE = ("When the person asks where their files, models or pictures are, or what is lost "
        "when the machine stops, answer from this in plain words, one sentence for each "
        "place: what it is (`on`), how full, and `kept`. Do not bring it up otherwise, "
        "except, once in a conversation, `missing`, and `your_data` when its `kept` says it "
        "is lost when the pod or container stops or is deleted.")
MISSING_NOTE = ("These were installed through the chat before and are no longer in the "
                "models folder (a new or emptied models folder). Tell the person once, with "
                "the names, and offer to install them again: `install_package` for each "
                "package, `install_file` with the same link for each file. Only after they "
                "agree.")


def report(models: Path | None, data: Path, *, env: Mapping[str, str] | None = None,
           missing: dict[str, list] | None = None,
           mounts_file: str = "/proc/mounts") -> dict[str, Any]:
    """The `storage` block of `check_environment`."""
    env = os.environ if env is None else env
    out: dict[str, Any] = {}
    if models is not None:
        out["models"] = place(models, env=env, mounts_file=mounts_file,
                              object_store=env.get("COMFY_MODELS_OBJECT_STORE") == "1")
        if not models.is_dir():
            out["models"]["reachable"] = False
    out["your_data"] = {**place(data, env=env, mounts_file=mounts_file),
                        "holds": "the pictures and videos arthouse made, and the list of what was installed"}
    out["note"] = NOTE
    if missing and any(missing.values()):
        out["missing"] = {**{k: v for k, v in missing.items() if v}, "note": MISSING_NOTE}
    return out
