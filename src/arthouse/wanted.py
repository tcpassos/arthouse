"""What ARTHOUSE_PACKAGES says: the packages to have, each with the model file to use.

    name[:variant][+param=file[@link]]...

`anima` takes the package's own files, `krea2:turbo_nvfp4` those of one variant. With
`+param=file` the person's own file takes the place of the package's: one ComfyUI
already has, or with `@link` one to download under that name. `param` is what the config's
`role` calls it (`model`, `model_high`, `checkpoint`; see arthouse.roles). The packages are
separated by commas or spaces, so those, a `+` and a `%` in a file name are
percent-encoded; a link is taken as it is, with only `,`, `+` and spaces encoded.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from urllib.parse import unquote

from arthouse import install

_PARAM = re.compile(r"[a-z][a-z0-9_]*")
_LINK = "@https://"
_NAME = re.compile(r"[a-z0-9_-]*")
_HEAD = re.compile(r"[a-z0-9_-]+(:[\w.-]+)?")
_KINDS = (install.EXTENSION, install.GGUF)


@dataclass(frozen=True)
class Own:
    """A file of the person's for one param; `link` is "" when ComfyUI has it already."""
    param: str
    file: str
    link: str = ""


@dataclass(frozen=True)
class Wanted:
    #: "" when the entry does not start with a name.
    name: str
    variant: str = ""
    own: tuple[Own, ...] = ()
    #: Why it cannot be read. Nothing of it is installed then: a slip must not
    #: download another model than the one meant.
    wrong: str = ""
    #: Which one it is in the setting, from 1.
    place: int = field(default=0, compare=False)

    def __str__(self) -> str:
        return f"{self.name}:{self.variant}" if self.variant else self.name

    def files(self) -> dict[str, str]:
        return {own.param: own.file for own in self.own}


def parse(text: str) -> tuple[Wanted, ...]:
    """The packages of the setting, in order, each once."""
    found: list[Wanted] = []
    for place, part in enumerate(dict.fromkeys(text.replace(",", " ").split()), 1):
        head, *rest = part.split("+")
        if not head and found:  # of the entry before it, which would lose the file
            found[-1] = replace(found[-1], own=(), wrong="ARTHOUSE_PACKAGES: take out the space "
                                "or comma before the `+`")
            continue
        name = _NAME.match(head)[0]  # type: ignore[index]
        try:
            if not name or not _HEAD.fullmatch(head):
                raise ValueError("an entry is a package's name, such as `anima` or "
                                 "`krea2:turbo_nvfp4`, and `+param=file` after it")
            own = tuple(_own(each) for each in rest)
            if len({each.param for each in own}) < len(own):
                raise ValueError("it names a file twice for the same param")
            found.append(Wanted(name, head[len(name) + 1:], own, place=place))
        except (ValueError, install.InstallError) as exc:
            found.append(Wanted(name, wrong=f"ARTHOUSE_PACKAGES: {exc}", place=place))
    return tuple(_once(each, found) for each in found)


def _once(each: Wanted, found: list[Wanted]) -> Wanted:
    """An entry, wrong too when another one of the same package is, or disagrees with it."""
    others = [w for w in found if w.name == each.name and w is not each]
    if each.wrong or not others:
        return each
    if any(w.wrong for w in others):
        return replace(each, own=(), wrong="another entry of ARTHOUSE_PACKAGES for it is wrong")
    if each.own or any(w.own for w in others):
        return replace(each, own=(), wrong="ARTHOUSE_PACKAGES: it is named more than once, and "
                       "with a file of your own it has to be named once")
    return each


def _own(text: str) -> Own:
    param, equals, rest = text.partition("=")
    if not equals or not _PARAM.fullmatch(param):
        raise ValueError("after a `+` comes `param=file`, such as `anima+model=mine.safetensors`")
    file, at, link = rest.partition(_LINK)
    if "://" in file or "?" in file:
        raise ValueError(f"write the file's name before its link, as in `{param}="
                         "mine.safetensors@https://...`; the link has to start with https://")
    file = unquote(file).replace("\\", "/")
    if at:
        return Own(param, install.sanitize_name(file, _KINDS), "https://" + link)
    if (not file.lower().endswith(_KINDS) or file.startswith("/") or ":" in file
            or ".." in file.split("/")):
        raise ValueError(f"`{param}` needs the file's name as ComfyUI lists it, with its "
                         f"ending ({' or '.join(_KINDS)})")
    return Own(param, file)
