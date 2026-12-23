"""Model files deleted for good, each with the file that took its place.

A machine set up from a config.json downloads every file on that list at each start, so a
package's own model, deleted because another one is used, would come back. The list kept
here, `.replaced.json` in ComfyUI's models folder, says otherwise in terms that are not
arthouse's: {"diffusion_models/a.safetensors": "diffusion_models/b.safetensors"} means
"do not download a while b is here". The comfyui-cloud image reads it (comfy-provision).
When b is gone, a is downloaded again: a start never ends with no model at all.
"""
from __future__ import annotations

from pathlib import Path

from arthouse import state

FILE_NAME = ".replaced.json"


def read(models: Path) -> dict[str, str]:
    return {k: v for k, v in state.load(models / FILE_NAME).items() if isinstance(v, str)}


def record(models: Path, old: str, new: str) -> None:
    """Remember that `old` was deleted and `new` is used instead (paths in `models`)."""
    def edit(data: dict) -> None:
        # What `old` itself had replaced now hangs on `new`.
        for key, value in list(data.items()):
            if value == old:
                data[key] = new
        data.pop(new, None)
        data[old] = new
    state.change(models / FILE_NAME, edit)


def forget(models: Path, name: str) -> None:
    """`name` is wanted again."""
    if name in read(models):
        state.change(models / FILE_NAME, lambda data: data.pop(name, None))


def stands_in(models: Path, name: str) -> str | None:
    """The file used in place of `name`, when `name` was deleted for it and it is there."""
    new = read(models).get(name)
    return new if new and (models / new).is_file() else None
