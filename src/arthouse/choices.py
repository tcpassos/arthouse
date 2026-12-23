"""Files the user chose to render with, instead of the package defaults.

`use_file` stores, for a single-value library param such as `model`, which installed
file every render should use from now on. Like `connection.py`, the choice is a small
file in the data directory (or beside the models, see state.py), so it holds for every later render and survives a restart
without the chat model having to repeat it. An explicit value in a render's `params`
still wins for that one render.
"""
from __future__ import annotations

from pathlib import Path

from arthouse import state

FILE_NAME = "choices.json"


def read(data_dir: Path, package: str) -> dict[str, str]:
    """{param: file} chosen for this model package. Unreadable means "no choice"."""
    chosen = state.load(data_dir / FILE_NAME).get(package, {})
    if not isinstance(chosen, dict):
        return {}
    return {k: v for k, v in chosen.items() if isinstance(k, str) and isinstance(v, str)}


def write(data_dir: Path, package: str, param: str, value: str | None) -> None:
    """Store `value` for `param`, or drop the choice when `value` is None."""
    def edit(data: dict) -> None:
        chosen = data.get(package) if isinstance(data.get(package), dict) else {}
        if value is None:
            chosen.pop(param, None)
        else:
            chosen[param] = value
        if chosen:
            data[package] = chosen
        else:
            data.pop(package, None)
    state.change(data_dir / FILE_NAME, edit)
