"""What a checkpoint chosen with `use_file` needs to run well: its recipe.

A package of workflows has one recipe, written for the files it ships with. Another
checkpoint of the same model may want other values (more steps, no speed LoRA) and,
when the model comes as two files, has its own low-noise file. That is its profile:
only the values that differ from the package's, kept by package and by file in the
data directory, so choosing the file again brings them back.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

FILE_NAME = "profiles.json"

_STEPS = re.compile(r"(?<!\d)(\d{1,2})[\s_-]?steps?(?![a-z])", re.IGNORECASE)
#: Words in a file name that say the speed-up is already part of the checkpoint.
_MERGED = ("lightx2v", "lightning", "distill", "rapid", "merged")
#: A file name that says the checkpoint is not distilled, for a package whose speed
#: LoRA is off by default (ltx25): such a file wants it on.
_NOT_DISTILLED = re.compile(r"(?<![a-z])(un|non[\s_-]?)distill|(?<![a-z])dev(?![a-z]{2})",
                            re.IGNORECASE)


def _all(data_dir: Path) -> dict[str, Any]:
    path = data_dir / FILE_NAME
    try:
        data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def read(data_dir: Path, package: str, file: str) -> dict[str, Any] | None:
    """The profile of one file: {"low", "params", "source"}. None when it has none."""
    found = (_all(data_dir).get(package) or {}).get(file)
    if not isinstance(found, dict) or not isinstance(found.get("params"), dict):
        return None
    return found


def write(data_dir: Path, package: str, file: str, profile: dict[str, Any]) -> None:
    """Keep the profile of one file. The file is replaced whole, never half written."""
    data = _all(data_dir)
    data.setdefault(package, {})[file] = profile
    data_dir.mkdir(parents=True, exist_ok=True)
    scratch = data_dir / f"{FILE_NAME}.tmp"
    scratch.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(scratch, data_dir / FILE_NAME)


def suggest(file: str, specs: dict[str, Any]) -> dict[str, Any]:
    """What a file's name says of its recipe, among the values the package has."""
    found: dict[str, Any] = {}
    name = file.replace("\\", "/").split("/")[-1]
    steps = specs.get("steps")
    match = _STEPS.search(name)
    if steps is not None and match:
        count = int(match.group(1))
        if (steps.min is None or count >= steps.min) and (steps.max is None or count <= steps.max):
            found["steps"] = count
    speed = specs.get("speed_lora")
    if speed is not None:
        low = name.lower()
        merged = [word for word in _MERGED if word in low]
        if speed.default == 0 and _NOT_DISTILLED.search(name) and merged in ([], ["distill"]):
            # Where the LoRA is off by default (the package's own model is distilled),
            # a dev file turns it on; "undistilled" is not a merged speed-up.
            found["speed_lora"] = 1.0
        elif merged:
            found["speed_lora"] = 0.0
    return found
