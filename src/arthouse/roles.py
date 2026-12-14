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
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

PREFIX = "arthouse:"
APPLIED = "roles-applied.json"


def _file_name(model: dict) -> str:
    name = model.get("filename") or str(model.get("url", "")).split("?")[0].split("#")[0]
    return name.replace("\\", "/").rsplit("/", 1)[-1]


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


def pending(config: Path | None, data_dir: Path) -> dict[str, dict[str, str]]:
    """The roles of the config not applied yet, by package: all of a package's
    roles when any of them changed, since a pair is applied as one, and {} for a
    package whose roles were applied and are no longer in the config."""
    if config is None:
        return {}
    done = applied(data_dir)
    now = read(config)
    todo = {package: files for package, files in now.items() if done.get(package) != files}
    # A package whose roles left the config: {} undoes them.
    todo.update({package: {} for package, files in done.items() if files and package not in now})
    return todo


def mark(data_dir: Path, package: str, files: dict[str, str]) -> None:
    """Record that a package's roles were applied (or refused: not tried again).
    {} records that none is in effect."""
    data = applied(data_dir)
    data[package] = files
    data_dir.mkdir(parents=True, exist_ok=True)
    scratch = data_dir / f"{APPLIED}.tmp"
    scratch.write_text(json.dumps(data, indent=2), encoding="utf-8")
    scratch.replace(data_dir / APPLIED)
