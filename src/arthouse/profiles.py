"""What a checkpoint chosen with `use_file` needs to run well: its recipe.

A package of workflows has one recipe, written for the files it ships with. Another
checkpoint of the same model may want other values (more steps, no speed LoRA) and,
when the model comes as two files, has its own low-noise file. That is its profile:
only the values that differ from the package's, kept by package and by file in the
data directory, so choosing the file again brings them back.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from arthouse import state

FILE_NAME = "profiles.json"

#: "8step", "8_Steps", and "8stepTurbo" written together.
_STEPS = re.compile(r"(?<!\d)(\d{1,2})[\s_-]?steps?(?![a-z])|(?<!\d)(\d{1,2})[\s_-]?step(?=turbo)",
                    re.IGNORECASE)
#: Words in a file name that say the speed-up is already part of the checkpoint.
_MERGED = ("lightx2v", "lightning", "distill", "rapid", "merged", "turbo")
#: A file name that says the checkpoint is not distilled, for a package whose speed
#: LoRA is off by default (ltx25): such a file wants it on.
_NOT_DISTILLED = re.compile(r"(?<![a-z])(un|non[\s_-]?)distill|(?<![a-z])dev(?![a-z]{2})",
                            re.IGNORECASE)
#: "non-turbo", "no_turbo": the word is there to deny it.
_NO_TURBO = re.compile(r"(?<![a-z])(non?|without)[\s_-]*turbo", re.IGNORECASE)
#: "raw", also at the end of a word in capitals ("ErosMaxRaw"), as authors call the file
#: before the speed-up went in.
_RAW = re.compile(r"(?<![A-Za-z])raw(?![a-z])|Raw(?![a-z])|(?<![A-Z])RAW(?![A-Z])")


def _base(file: str) -> str:
    return _NO_TURBO.sub(" ", file.replace("\\", "/").split("/")[-1])


def speed_merged(file: str) -> bool | None:
    """What a file's name says of a speed-up merged into it: True, False (raw, dev,
    non-turbo), or None when it says nothing."""
    name = _base(file)
    words = [word for word in _MERGED if word in name.lower()]
    if _NOT_DISTILLED.search(name) and words in ([], ["distill"]):
        return False
    if words:
        return True
    plain = file.replace("\\", "/").split("/")[-1]
    return False if _RAW.search(name) or _NO_TURBO.search(plain) else None


def _all(data_dir: Path) -> dict[str, Any]:
    return state.load(data_dir / FILE_NAME)


def read(data_dir: Path, package: str, file: str) -> dict[str, Any] | None:
    """The profile of one file: {"low", "params", "source"}. None when it has none."""
    found = (_all(data_dir).get(package) or {}).get(file)
    if not isinstance(found, dict) or not isinstance(found.get("params"), dict):
        return None
    return found


def write(data_dir: Path, package: str, file: str, profile: dict[str, Any]) -> None:
    """Keep the profile of one file. The file is replaced whole, never half written."""
    def edit(data: dict[str, Any]) -> None:
        files = data.get(package) if isinstance(data.get(package), dict) else {}
        data[package] = {**files, file: profile}
    state.change(data_dir / FILE_NAME, edit)


def suggest(file: str, specs: dict[str, Any]) -> dict[str, Any]:
    """What a file's name says of its recipe, among the values the package has."""
    found: dict[str, Any] = {}
    name = _base(file)
    steps = specs.get("steps")
    match = _STEPS.search(name)
    if steps is not None and match:
        count = int(match.group(1) or match.group(2))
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
