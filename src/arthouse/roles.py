"""Model files a deploy's config names for a package, in place of the package's own.

comfyforge writes a config.json with one list of models for ComfyUI to download.
When a person replaces a package's model with a file of their own (a fine-tune, a
merged checkpoint), that one entry carries `"role": "arthouse:<package>.<param>"`,
such as `arthouse:krea2.model` or `arthouse:wan22.model_low`. Nothing else in the
config is about arthouse. ARTHOUSE_PACKAGES can name such files too (see arthouse.wanted):
for the same package, the setting wins.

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

from arthouse import state

logger = logging.getLogger(__name__)

PREFIX = "arthouse:"
APPLIED = "roles-applied.json"
REFUSED = "roles-refused.json"
#: Every set of roles applied so far, by package, where the record is shared.
EARLIER = "roles-earlier.json"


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


def in_effect(config: Path | None, asked: dict[str, dict[str, str]] | None = None
              ) -> dict[str, dict[str, str]]:
    """The roles named now: the config's, and in their place the setting's for a package it
    names. All of a package's come from one of them, since a pair is applied as one."""
    return {**(read(config) if config is not None else {}), **(asked or {})}


def applied(data_dir: Path) -> dict[str, dict[str, str]]:
    return state.load(data_dir / APPLIED)


def pending(config: Path | None, data_dir: Path,
            stamp: Callable[[str, dict[str, str]], str | None] | None = None,
            *, asked: dict[str, dict[str, str]] | None = None,
            shared: bool = False) -> dict[str, dict[str, str]]:
    """The roles of the config, and of the setting (`asked`), not applied yet, by package:
    all of a package's roles when any of them changed, since a pair is applied as one, and {} for a
    package whose roles were applied and are no longer in the config. A refused
    package comes back when `stamp` (its files' sizes and times) says they changed.

    `shared`: the record is kept with the models, where machines with other configs keep
    theirs. A role is then applied once for all of them, and none is undone: two configs
    that differ would otherwise change the model back and forth at every start."""
    done = applied(data_dir)
    now = in_effect(config, asked)
    refused = state.load(data_dir / REFUSED) if stamp is not None else {}

    def changed(package: str, files: dict[str, str]) -> bool:
        record = refused.get(package)
        if not isinstance(record, dict) or record.get("files") != files:
            return False
        current = stamp(package, files)
        return current is not None and current != record.get("stamp")

    earlier = state.load(data_dir / EARLIER) if shared else {}
    todo = {package: files for package, files in now.items()
            if (done.get(package) != files and files not in (earlier.get(package) or []))
            or changed(package, files)}
    if shared:
        return todo
    # A package whose roles left the config: {} undoes them.
    todo.update({package: {} for package, files in done.items() if files and package not in now})
    return todo


def refusal(data_dir: Path, package: str, files: dict[str, str]) -> str | None:
    """Why `files` were refused for a package, or None when they were not."""
    record = state.load(data_dir / REFUSED).get(package)
    if not isinstance(record, dict) or record.get("files") != files:
        return None
    return str(record.get("why") or "arthouse refused it")


def mark(data_dir: Path, package: str, files: dict[str, str], *,
         refused: str | None = None, why: str = "", shared: bool = False) -> None:
    """Record that a package's roles were applied, or refused: then `refused` is the
    files' stamp, and they are tried again only when it changes; `why` is for whoever
    tells the person. {} records that none is in effect."""
    if shared:
        def keep(data: dict) -> None:
            seen = [*(data.get(package) or []), applied(data_dir).get(package), files]
            data[package] = [f for i, f in enumerate(seen) if f and f not in seen[:i]]
        state.change(data_dir / EARLIER, keep)
    state.change(data_dir / APPLIED, lambda data: data.update({package: files}))
    if refused is not None:
        state.change(data_dir / REFUSED, lambda data: data.update(
            {package: {"files": files, "stamp": refused, "why": why}}))
    elif package in state.load(data_dir / REFUSED):
        state.change(data_dir / REFUSED, lambda data: data.pop(package, None))
