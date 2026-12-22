"""Model files a deploy's config names for a package, in place of the package's own.

comfyforge writes a config.json with one list of models for ComfyUI to download.
When a person replaces a package's model with a file of their own (a fine-tune, a
merged checkpoint), that one entry carries `"role": "arthouse:<package>.<param>"`,
such as `arthouse:krea2.model` or `arthouse:wan22.model_low`. Nothing else in the
config is about arthouse.

arthouse applies such a file the way `use_file` would, once it is downloaded, and
only once per file: `roles-applied.json` in the data directory records what it applied, so
a later choice made in the chat is not undone at the next start, and a new deploy
that names another file is applied again.

A file `use_file` refused is not tried again either, unless it changes on the disk
(`roles-refused.json` keeps its size and time): a download cut short and finished at
the next start is then tried once more.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Callable

logger = logging.getLogger(__name__)

PREFIX = "arthouse:"
APPLIED = "roles-applied.json"
REFUSED = "roles-refused.json"


def _file_name(model: dict) -> str:
    """The file as ComfyUI lists it: its name, after the subfolder of the model folder
    that `path` puts it in ("models/diffusion_models/anime" gives "anime/x.safetensors")."""
    name = model.get("filename") or str(model.get("url", "")).split("?")[0].split("#")[0]
    name = name.replace("\\", "/").rsplit("/", 1)[-1]
    path = model.get("path")
    if not name or not isinstance(path, str):
        return name
    parts = [p for p in path.replace("\\", "/").split("/") if p not in ("", ".")]
    if "models" in parts[:-1]:              # a path may start above it: ComfyUI/models/...
        parts = parts[parts.index("models") + 1:]
    return "/".join([*parts[1:], name])


def read(config: Path) -> dict[str, dict[str, str]]:
    """{package: {param: file}} named by the config's roles. Unreadable means none."""
    try:
        data = json.loads(config.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    found: dict[str, dict[str, str]] = {}
    for model in data.get("models") or [] if isinstance(data, dict) else []:
        role = model.get("role") if isinstance(model, dict) else None
        if not isinstance(role, str) or not role.startswith(PREFIX):
            continue
        package, _, param = role[len(PREFIX):].partition(".")
        name = _file_name(model)
        if package and param and name:
            found.setdefault(package, {})[param] = name
    return found


def applied(data_dir: Path) -> dict[str, dict[str, str]]:
    try:
        data = json.loads((data_dir / APPLIED).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _load(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _save(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    scratch = path.with_name(f"{path.name}.tmp")
    scratch.write_text(json.dumps(data, indent=2), encoding="utf-8")
    scratch.replace(path)


def pending(config: Path | None, data_dir: Path,
            stamp: Callable[[str, dict[str, str]], str | None] | None = None
            ) -> dict[str, dict[str, str]]:
    """The roles of the config not applied yet, by package: all of a package's
    roles when any of them changed, since a pair is applied as one, and {} for a
    package whose roles were applied and are no longer in the config. A refused
    package comes back when `stamp` (its files' sizes and times) says they changed."""
    if config is None:
        return {}
    done = applied(data_dir)
    now = read(config)
    refused = _load(data_dir / REFUSED) if stamp is not None else {}

    def changed(package: str, files: dict[str, str]) -> bool:
        record = refused.get(package)
        if not isinstance(record, dict) or record.get("files") != files:
            return False
        current = stamp(package, files)
        return current is not None and current != record.get("stamp")

    todo = {package: files for package, files in now.items()
            if done.get(package) != files or changed(package, files)}
    # A package whose roles left the config: {} undoes them.
    todo.update({package: {} for package, files in done.items() if files and package not in now})
    return todo


def mark(data_dir: Path, package: str, files: dict[str, str], *,
         refused: str | None = None) -> None:
    """Record that a package's roles were applied, or refused: then `refused` is the
    files' stamp, and they are tried again only when it changes. {} records that none
    is in effect."""
    data = applied(data_dir)
    data[package] = files
    _save(data_dir / APPLIED, data)
    kept = _load(data_dir / REFUSED)
    if refused is not None:
        kept[package] = {"files": files, "stamp": refused}
    elif package not in kept:
        return
    else:
        kept.pop(package)
    _save(data_dir / REFUSED, kept)
