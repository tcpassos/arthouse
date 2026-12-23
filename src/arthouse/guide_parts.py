"""A guide and its parts: a text the chat always gets, and texts it gets when needed.

A guide is a folder's `guide.md`; each part is a file in the `references` folder beside
it. The author links a part from the list that closes the guide, the request first, with
an ordinary Markdown link:

    - A voice off screen, two people talking: [speech](references/speech.md).

The chat cannot open files, so the link goes out as the call that returns the part
(`shown`). A package's guide has this shape, and so does the text every package that
makes video shares (`src/arthouse/guides/video`).
"""
from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

GUIDE_FILE = "guide.md"
REFERENCES = "references"

_PART = r"[a-z0-9]+(?:-[a-z0-9]+)*"
_LINK = re.compile(rf"\[[^\]\n]*\]\({REFERENCES}/({_PART})\.md\)")
#: Any relative link into the folder, to tell a mistyped one from a good one.
_ANY_LINK = re.compile(rf"\]\((?:\./)?{REFERENCES}/[^)\n]*\)")


class GuideError(ValueError):
    pass


@dataclass(frozen=True)
class Guide:
    text: str = ""
    #: part name -> its text
    parts: dict[str, str] = field(default_factory=dict)


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError) as exc:
        raise GuideError(f"{path.name} cannot be read: {exc}") from None


def load(root: Path, sent: Iterable[str] = ()) -> Guide:
    """Read the guide in `root`. `sent` names the parts that go out with a tool's result,
    which the guide need not link. A link to no file, and a file nothing leads to, are
    errors: the chat would ask for a part that is not there, or never hear of it."""
    path = root / GUIDE_FILE
    text = _read(path) if path.is_file() else ""
    if not text:
        raise GuideError(f"{GUIDE_FILE} is missing or empty in {root}")
    parts = {}
    for file in sorted((root / REFERENCES).glob("*.md")):
        if not re.fullmatch(_PART, file.stem):
            raise GuideError(f"{REFERENCES}/{file.name}: name a part with lowercase letters, "
                             "digits and hyphens")
        parts[file.stem] = _read(file)
        if not parts[file.stem]:
            raise GuideError(f"{REFERENCES}/{file.name} is empty")
    for link in _ANY_LINK.findall(_LINK.sub("", text)):
        raise GuideError(f"{GUIDE_FILE}: the link '{link[1:]}' is not of the form "
                         f"({REFERENCES}/<part>.md)")
    linked, sent = set(_LINK.findall(text)), set(sent)
    if lost := sorted((linked | sent) - set(parts)):
        raise GuideError(f"{REFERENCES}/{lost[0]}.md is named and is not there")
    if unused := sorted(set(parts) - linked - sent):
        raise GuideError(f"{REFERENCES}/{unused[0]}.md is never used: link it from "
                         f"{GUIDE_FILE}, or name it as the `guide` of a library kind")
    return Guide(text, parts)


def shown(text: str, package: str) -> str:
    """The guide as the chat reads it: each link to a part is the call that returns it."""
    return _LINK.sub(lambda m: f'`get_guide(package="{package}", topic="{m[1]}")`', text)
