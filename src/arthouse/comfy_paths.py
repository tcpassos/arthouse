"""ComfyUI's own folders, asked of a ComfyUI on this computer.

On a pod the chat image says where ComfyUI's `models` folder is
(ARTHOUSE_COMFYUI_MODELS_DIR). On a person's own computer nothing does, so arthouse
asks the ComfyUI it is set up for, when that one answers at a local address, with the
route ComfyUI's own front end uses (`GET /internal/folder_paths`). An address on this
computer does not prove a shared disk (Docker with a published port, WSL, a tunnel
to a pod), and the answer decides where downloads are written, so it is taken only
when its folders are absolute, exist here, and hold the files that ComfyUI lists in
them. Any doubt leaves things as they were: no folder, and nothing installed.

The route is ComfyUI's internal one, which it says may change; a ComfyUI without it
is simply not discovered.
"""
from __future__ import annotations

import ipaddress
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit

import httpx

logger = logging.getLogger(__name__)

#: Seconds each question to ComfyUI may take. It is on this computer: it answers at once
#: or not at all.
TIMEOUT = 3.0
#: Seconds before a ComfyUI that did not answer, or whose folders were not taken, is
#: asked again (it may have been starting).
RETRY_AFTER = 60.0
#: Seconds the folders found are trusted before ComfyUI is asked again (another ComfyUI
#: may since answer at the same port).
KEEP_FOR = 300.0
#: The kinds whose listed files prove the disk is shared.
PROOF_KINDS = ("checkpoints", "loras", "diffusion_models", "vae", "text_encoders")
#: How many listed files of a kind are looked for on disk.
PROOF_SAMPLE = 5


@dataclass(frozen=True)
class Found:
    models: Path
    custom_nodes: Path | None
    #: Every folder of each kind, as ComfyUI searches them (the first is where
    #: arthouse writes, the others are where a file may already be).
    folders: dict[str, tuple[Path, ...]]
    #: Where ComfyUI may save its images: the folder its command line names, else
    #: `output` beside `models`. Only folders that exist. A file there is rewritten only
    #: once it is proven to be the image ComfyUI reported (see render.generate).
    outputs: tuple[Path, ...] = ()


#: url -> (when it was asked, what was found or None).
_cache: dict[str, tuple[float, Found | None]] = {}


def is_local(url: str) -> bool:
    host = (urlsplit(url).hostname or "").strip("[]").lower()
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def discover(url: str, *, auth: str = "",
             transport: httpx.BaseTransport | None = None) -> Found | None:
    """ComfyUI's folders, when the ComfyUI at `url` is on this computer and shares its
    disk; None otherwise. Remembered per address; a miss is asked again after a while."""
    url = url.rstrip("/")
    if not is_local(url):
        return None
    now = time.monotonic()
    known = _cache.get(url)
    if known is not None and now - known[0] < (RETRY_AFTER if known[1] is None else KEEP_FOR):
        return known[1]
    try:
        found = _ask(url, auth, transport)
    except (httpx.HTTPError, ValueError, TypeError, OSError) as exc:
        logger.info("ComfyUI's folders not known from %s: %s", url, exc)
        found = None
    _cache[url] = (now, found)
    if found is not None:
        logger.info("ComfyUI's models folder, from %s: %s", url, found.models)
    return found


def forget() -> None:
    _cache.clear()


def _ask(url: str, auth: str, transport: httpx.BaseTransport | None) -> Found | None:
    headers = {"Authorization": auth} if auth else {}
    # Never through a proxy: the address is this computer's, and the header ComfyUI's.
    with httpx.Client(base_url=url, timeout=httpx.Timeout(TIMEOUT, connect=1.0),
                      headers=headers, transport=transport, trust_env=False) as http:
        response = http.get("/internal/folder_paths")
        if response.status_code != 200:
            return None
        folders = _folders(response.json())
        checkpoints = folders.get("checkpoints")
        if not checkpoints:
            return None
        models = checkpoints[0].parent
        if not models.is_dir():
            return None
        if not _proven(http, folders):
            logger.info("ComfyUI at %s names folders whose files are not on this disk", url)
            return None
        outputs = _outputs(http, models)
    nodes = folders.get("custom_nodes")
    custom = nodes[0] if nodes and nodes[0].is_dir() else None
    return Found(models=models, custom_nodes=custom, folders=folders, outputs=outputs)


def _outputs(http: httpx.Client, models: Path) -> tuple[Path, ...]:
    """The folders ComfyUI may save images in: `--output-directory`, else `output` in
    `--base-directory`, from the command line /system_stats reports, then `output`
    beside `models` (ComfyUI's default). Absolute folders that exist here only."""
    argv: list = []
    try:
        response = http.get("/system_stats")
        if response.status_code == 200:
            found = (response.json().get("system") or {}).get("argv")
            argv = found if isinstance(found, list) else []
    except (httpx.HTTPError, ValueError, AttributeError) as exc:
        logger.info("ComfyUI's command line not known: %s", exc)
    named = _option(argv, "--output-directory")
    base = _option(argv, "--base-directory")
    candidates: list[Path] = []
    if named is not None:
        candidates.append(Path(named))
    elif base is not None:
        candidates.append(Path(base) / "output")
    candidates.append(models.parent / "output")
    seen: list[Path] = []
    for folder in candidates:
        if _local_absolute(str(folder)) and folder.is_dir() and folder not in seen:
            seen.append(folder)
    return tuple(seen)


def _option(argv: list, name: str) -> str | None:
    """The value of `name` in a command line, as `name value` or `name=value`; the last
    one counts, as with argparse."""
    value = None
    for index, arg in enumerate(argv):
        if not isinstance(arg, str):
            continue
        if arg == name and index + 1 < len(argv) and isinstance(argv[index + 1], str):
            value = argv[index + 1]
        elif arg.startswith(name + "="):
            value = arg[len(name) + 1:]
    return value


def _folders(data: Any) -> dict[str, tuple[Path, ...]]:
    """{kind: folders} from the route's answer ({kind: [folder, ...]}), keeping only
    absolute paths (a relative one would be read from wherever arthouse runs)."""
    if not isinstance(data, dict):
        raise TypeError("folder_paths is not an object")
    found: dict[str, tuple[Path, ...]] = {}
    for kind, paths in data.items():
        if not isinstance(kind, str) or not isinstance(paths, list):
            continue
        absolute = tuple(Path(p) for p in paths if isinstance(p, str) and _local_absolute(p))
        if absolute:
            found[kind] = absolute
    return found


def _local_absolute(path: str) -> bool:
    """An absolute path on a local disk: not a network share (`\\\\host\\share`), which
    merely looking at could make Windows reach for another machine."""
    return Path(path).is_absolute() and not path.startswith(("\\\\", "//"))


def _proven(http: httpx.Client, folders: dict[str, tuple[Path, ...]]) -> bool:
    """True when files ComfyUI lists are in the folders it names, on this disk. A
    ComfyUI that lists no files at all is taken when its folders exist here."""
    listed_any = False
    for kind in PROOF_KINDS:
        where = folders.get(kind)
        if not where:
            continue
        response = http.get(f"/models/{quote(kind)}")
        if response.status_code != 200:
            continue
        names = response.json()
        if not isinstance(names, list):
            continue
        names = [n for n in names if isinstance(n, str) and n][:PROOF_SAMPLE]
        if not names:
            continue
        listed_any = True
        if any((folder / name).is_file() for name in names for folder in where):
            return True
    return not listed_any and all(
        folder.is_dir() for kind in ("checkpoints", "loras") for folder in folders.get(kind, ())[:1])
