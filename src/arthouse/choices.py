"""Files the user chose to render with, instead of the package defaults.

`use_file` stores, for a single-value library param such as `model`, which installed
file every render should use from now on. Like `connection.py`, the choice is a small
file in the data directory, so it holds for every later render and survives a restart
without the chat model having to repeat it. An explicit value in a render's `params`
still wins for that one render.
"""
from __future__ import annotations

import json
from pathlib import Path

FILE_NAME = "choices.json"


def read(data_dir: Path, package: str) -> dict[str, str]:
    """{param: file} chosen for this model package. Unreadable means "no choice"."""
    path = data_dir / FILE_NAME
    if not path.is_file():
        return {}
    try:
        chosen = json.loads(path.read_text(encoding="utf-8")).get(package, {})
    except (ValueError, AttributeError):
        return {}
    if not isinstance(chosen, dict):
        return {}
    return {k: v for k, v in chosen.items() if isinstance(k, str) and isinstance(v, str)}


def write(data_dir: Path, package: str, param: str, value: str | None) -> None:
    """Store `value` for `param`, or drop the choice when `value` is None."""
    path = data_dir / FILE_NAME
    try:
        data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        if not isinstance(data, dict):
            data = {}
    except ValueError:
        data = {}
    chosen = data.get(package) if isinstance(data.get(package), dict) else {}
    if value is None:
        chosen.pop(param, None)
    else:
        chosen[param] = value
    if chosen:
        data[package] = chosen
    else:
        data.pop(package, None)
    data_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
