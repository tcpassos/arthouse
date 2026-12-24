"""Art direction for pictures: texts that help decide what a picture shows.

A model's guide says how to write a prompt for that model. A direction says, for one
subject such as the light, what suits what the person is after. The two never name each
other: they meet in the scene sheet of the image skill, which a direction fills and the
model's guide turns into a prompt. One direction then serves every image model.

A direction is one file, `src/arthouse/guides/image/references/<name>.md`: a front
matter (`when`, `sheet`, `status`) and the text. An `experimental` one is off unless
ARTHOUSE_DIRECTION names it; a `tested` one is on. `get_guide` closes the guide of an
image model with the ones that are on, and returns one as the part of that name.
"""
from __future__ import annotations

import functools
import logging
import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from arthouse import guide_parts

logger = logging.getLogger("arthouse.direction")

FOLDER = Path(__file__).parent / "guides" / "image" / guide_parts.REFERENCES

#: The lines of the scene sheet (skills/generate-image/SKILL.md, step 3).
SheetLine = Literal["Summary", "Moment", "Cast", "Action", "Layout", "Contact", "Wardrobe",
                    "Setting", "Camera", "Light"]

#: What holds for every direction, said once, before its text.
RULES = """\
This says what the picture shows. How to write it is in the model's guide.

- Decide in one phrase, for yourself, what the picture is after. Let that settle at most
  two lines of the scene sheet, counting every direction you read (Camera and Layout
  together count as one): more is noise.
- What is already fixed stays: what the person asked for, someone or a look kept in the
  elements, a series card, a known character's looks and outfit.
- When they comment on a picture you made, change only the line the comment is about.
- Write on the sheet what can be seen, never the mood word."""


class Direction(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    #: The requests it is for, in the words a person would use: all the chat decides by.
    when: str = Field(min_length=1)
    #: The lines of the scene sheet it fills. Two directions may share one.
    sheet: tuple[SheetLine, ...] = Field(min_length=1)
    status: Literal["tested", "experimental"]
    text: str = Field(min_length=1)

    def part(self) -> str:
        """The text as the chat reads it."""
        return f"{RULES}\n- Lines of the sheet it is about: {', '.join(self.sheet)}.\n\n{self.text}"


def read(path: Path) -> Direction:
    """One file. Raises `GuideError`, with what is wrong in it."""
    try:
        match = re.fullmatch(r"---\n(.*?)\n---\n(.*)", path.read_text(encoding="utf-8"), re.DOTALL)
        if match is None:
            raise ValueError("it does not open with a front matter between two lines of ---")
        head = yaml.safe_load(match[1])
        if not isinstance(head, dict):
            raise TypeError("its front matter is not a list of fields")
        return Direction(**{**head, "text": match[2].strip()})
    except (OSError, ValueError, TypeError, yaml.YAMLError, ValidationError) as exc:
        raise guide_parts.GuideError(f"{path.name}: {exc}") from None


@functools.cache
def shipped() -> dict[str, Direction]:
    """Every direction that comes with arthouse, by name. A file that does not load is
    left out and logged: pictures are made without it."""
    found = {}
    for path in sorted(FOLDER.glob("*.md")):
        try:
            found[path.stem] = read(path)
        except guide_parts.GuideError as exc:
            logger.error("direction left out: %s", exc)
    return found


@functools.cache
def turned_on(named: frozenset[str]) -> dict[str, Direction]:
    """The tested ones, and the experimental ones that `named` (ARTHOUSE_DIRECTION) names."""
    if unknown := sorted(named - set(shipped())):
        logger.warning("ARTHOUSE_DIRECTION names what is not there: %s. There is: %s",
                       ", ".join(unknown), ", ".join(shipped()) or "none")
    return {name: it for name, it in shipped().items()
            if it.status == "tested" or name in named}


def lines(on: dict[str, Direction], package: str) -> list[str]:
    """How the guide of an image model closes: one line for each direction, the request
    first and the call last, like the parts of the guide itself."""
    if not on:
        return []
    return ["", "Before you write or change the scene sheet, if not already said:", "",
            *(f'- {it.when}: `get_guide(package="{package}", topic="{name}")`.'
              for name, it in on.items())]
