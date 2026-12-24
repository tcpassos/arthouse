"""The elements: the characters, places, things and styles a user keeps, for any scene.

An entry has a kind, a name, what it looks like in words (`traits`, what never changes,
and `look`, the clothes and the hair, which a variant replaces), optional tags for a
tag vocabulary, its pictures (the first is its anchor) and the LoRAs it is drawn with.
Each entry is a folder of the data directory, `elements/<id>/`, with `entry.json` and
copies of its pictures, so an entry stands on its own: removing a generation does not
break it, and copying the folder takes the entry to another machine. Ids keep the
`cast-` prefix of the name the elements had before.

A prompt names an entry as `@Mira`, `@[Café da Esquina]`, or with a variant
`@Mira:winter`. `resolve` finds the entries a text names; `describe` is what an entry
adds to a prompt; `used_hash` says what a picture made from an entry was made from, so a
later change shows the picture as out of date.

This module is pure: it knows nothing of ComfyUI or of scenes.
"""
from __future__ import annotations

import difflib
import hashlib
import json
import logging
import re
import secrets
import shutil
import threading
import time
import unicodedata
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

FOLDER = "elements"
#: Where entries were kept before they were called elements; moved on first read.
OLD_FOLDER = "cast"
REMOVED = "_removed"
ENTRY_FILE = "entry.json"
TEXT_MAX = 600
NAME_MAX = 60
MAX_IMAGES = 8
#: The view of a picture that only shows a style in a list.
COVER = "cover"
MAX_VARIANTS = 12
KINDS = ("character", "place", "object", "style")
_ID = re.compile(r"^cast-[0-9a-z-]{4,60}$")
_VARIANT = re.compile(r"^[a-z0-9][a-z0-9-]{0,29}$")
#: `@Name`, `@[Name with spaces]`, each optionally followed by `:variant` glued to it.
_MENTION = re.compile(r"(?<![\w@])@(?:\[([^\[\]:@\n]{1,60})\]|([^\W\d_][\w-]{0,59}))"
                      r"(?::([^\W_][\w-]{0,29}))?", re.UNICODE)
logger = logging.getLogger(__name__)
_lock = threading.RLock()
_rooted: set[Path] = set()
_retry: dict[Path, float] = {}
#: Seconds before an entry that could not be moved from `cast/` is tried again.
RETRY_SECONDS = 30.0
#: How near (difflib's ratio) an unknown @name must be to an entry's to be taken as a
#: slip for it ("@Mria" for Mira) rather than as the text's own (a handle on a sign).
_SLIP = 0.75


class ElementError(ValueError):
    """An entry that cannot be read, found or changed."""


class Picture(BaseModel):
    model_config = ConfigDict(extra="ignore")
    #: The copy in the entry's folder, and the generation it was copied from. The view
    #: `COVER` is a style's that no render follows.
    file: str
    view: str = "anchor"
    from_generation: str | None = None


class Lora(BaseModel):
    model_config = ConfigDict(extra="ignore")
    #: The image package the LoRA is for, its file, strength and trigger words.
    package: str
    name: str
    strength: float = 1.0
    trigger: str = ""


class Angle(BaseModel):
    """How a view of a place was made from the main picture by the `angles` package:
    the choices, kept so it can be made again, and the main picture its own picture
    came from (`made_from`, the file of that picture; "" until it has one)."""
    model_config = ConfigDict(extra="ignore")
    turn: Literal["none", "left", "right", "opposite"] = "none"
    height: Literal["eye", "high", "low"] = "eye"
    distance: Literal["same", "closer", "farther"] = "same"
    #: A part of the place to show up close, in English; the camera then faces it.
    part: str = Field(default="", max_length=200)
    made_from: str = ""

    def changes(self) -> bool:
        """Whether it asks for anything but the picture it starts from."""
        return bool(self.part.strip()) or (self.turn, self.height, self.distance) != (
            "none", "eye", "same")


class Variant(BaseModel):
    model_config = ConfigDict(extra="ignore")
    #: What replaces the entry's `look` (and its tags'), its own pictures (an empty
    #: list: the entry's anchor), and LoRA strengths that differ from the entry's.
    #: `name` is how the page shows it ("Winter"); the key stays what prompts write.
    name: str = Field(default="", max_length=NAME_MAX)
    look: str = Field(default="", max_length=TEXT_MAX)
    tags_look: str = Field(default="", max_length=TEXT_MAX)
    pictures: list[Picture] = Field(default_factory=list)
    loras: list[Lora] = Field(default_factory=list)
    #: For a view of a place made from the main picture: how (see `Angle`).
    angle: Angle | None = None


class Recipe(BaseModel):
    """How the picture a style was taken from was made (see `arthouse.recipes`), for one
    image package; its LoRAs are the style's own. The values are the ones that ran,
    the package's defaults included, so a later default does not change the recipe."""
    model_config = ConfigDict(extra="ignore")
    package: str
    #: The image model file, and the values it ran with (steps, cfg, sampler...).
    file: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    negative: str = ""
    #: Where each file (the model's, the LoRAs') can be downloaded again, when known:
    #: taking a file out of ComfyUI also forgets its link.
    links: dict[str, str] = Field(default_factory=dict)
    #: What `render` takes to make that same picture again.
    repeat: dict[str, Any] = Field(default_factory=dict)


class VoiceChoices(BaseModel):
    """The choices on the page a voice was described with, to show them again."""
    model_config = ConfigDict(extra="ignore")
    who: Literal["", "woman", "man"] = ""
    age: Literal["", "young", "mature", "old"] = ""
    pitch: Literal["", "high", "deep"] = ""
    husky: bool = False
    pace: Literal["", "slow", "quick"] = ""
    way: list[Literal["calm", "cheerful", "serious", "gentle", "lively"]] = Field(
        default_factory=list, max_length=5)


class Voice(BaseModel):
    """How a character sounds: a short audio and the words it says, which a voice model
    says every line in the voice of. One per character, whatever the look."""
    model_config = ConfigDict(extra="ignore")
    #: The copy in the entry's folder, its exact words and its length.
    file: str
    says: str = Field(min_length=1, max_length=TEXT_MAX)
    seconds: float
    #: The description it was made from, in English; "" for a recording.
    about: str = Field(default="", max_length=TEXT_MAX)
    #: None for a voice described in words.
    choices: VoiceChoices | None = None
    from_generation: str | None = None
    #: The shape of the audio, to draw (see `voices.peaks`).
    peaks: list[float] = Field(default_factory=list)


class Entry(BaseModel):
    model_config = ConfigDict(extra="ignore")
    id: str
    version: int = 1
    kind: Literal["character", "place", "object", "style"] = "character"
    name: str = Field(min_length=1, max_length=NAME_MAX)
    traits: str = Field(default="", max_length=TEXT_MAX)
    look: str = Field(default="", max_length=TEXT_MAX)
    #: Tags for a tag vocabulary, by vocabulary name (e.g. "danbooru"):
    #: {"traits": ..., "look": ...}.
    tags: dict[str, dict[str, str]] = Field(default_factory=dict)
    pictures: list[Picture] = Field(default_factory=list)
    loras: list[Lora] = Field(default_factory=list)
    variants: dict[str, Variant] = Field(default_factory=dict)
    #: The image package its anchor was made with.
    made_with: str | None = None
    #: The image package its portraits are made with (None: the one its anchor was
    #: made with, else the first installed that follows a character).
    portrait_model: str | None = None
    #: The image model file it is drawn with, by image package ({"anima": "nova.safetensors"}):
    #: its portraits and tries, and the scenes it leads (see elements_server.scene_file).
    #: None for a package: the file every render uses.
    models: dict[str, str] = Field(default_factory=dict)
    #: For a style: how the picture it was taken from was made.
    recipe: Recipe | None = None
    #: For a character: the voice their lines are said in.
    voice: Voice | None = None
    #: Its words changed and its tags were dropped: the assistant should write new ones.
    tags_stale: bool = False
    #: The entry's `version` when each field last changed ("name", "traits", "look",
    #: "voice", "variant:<key>"), so a page that read an older version is refused only for a
    #: field someone else changed since.
    field_versions: dict[str, int] = Field(default_factory=dict)
    created_at: float = Field(default_factory=time.time)
    updated_at: float = Field(default_factory=time.time)


# --- names -------------------------------------------------------------------------------

def fold(name: str) -> str:
    """A name as it is compared: no case, no accents, single spaces."""
    text = unicodedata.normalize("NFKD", name)
    text = "".join(c for c in text if not unicodedata.combining(c))
    return " ".join(text.casefold().split())


def check_name(name: Any) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ElementError("give the entry a `name`")
    name = " ".join(name.split())
    if len(name) > NAME_MAX:
        raise ElementError(f"a name has up to {NAME_MAX} characters")
    if any(c in name for c in "[]:@\n"):
        raise ElementError("a name cannot hold [ ] : or @")
    if not any(c.isalpha() for c in name):
        raise ElementError("a name needs a letter")
    return name


def check_variant(name: Any) -> str:
    if not isinstance(name, str):
        raise ElementError("a variant is a short word, e.g. \"winter\"")
    key = fold(name).replace(" ", "-")
    if not _VARIANT.match(key):
        raise ElementError("a variant is a short word of letters, digits and -, e.g. \"winter\"")
    return key


def shown_name(key: str, var: Variant) -> str:
    """How the page shows a variant: its name, or its key in words."""
    return var.name or key.replace("-", " ").capitalize()


def same_variant_names(entry: Entry) -> set[frozenset[str]]:
    """Each pair of variants the page would show under one name (no case, no accents).
    Checked once all of a save's changes are in, so two names may swap."""
    groups: dict[str, list[str]] = {}
    for key, var in entry.variants.items():
        groups.setdefault(fold(shown_name(key, var)), []).append(key)
    return {frozenset((a, b)) for keys in groups.values()
            for i, a in enumerate(keys) for b in keys[i + 1:]}


def mention(entry: Entry, variant: str | None = None) -> str:
    """How a prompt names the entry."""
    base = f"@{entry.name}" if re.fullmatch(r"[^\W\d_][\w-]*", entry.name) else f"@[{entry.name}]"
    return f"{base}:{variant}" if variant else base


def _slug(name: str) -> str:
    text = re.sub(r"[^a-z0-9]+", "-", fold(name)).strip("-")
    return (text or "entry")[:40].strip("-") or "entry"


def new_id(name: str) -> str:
    return f"cast-{_slug(name)}-{secrets.token_hex(2)}"


def safe_id(entry_id: Any) -> str:
    if not isinstance(entry_id, str) or not _ID.match(entry_id):
        raise ElementError(f"no element '{entry_id}'")
    return entry_id


# --- keeping entries ---------------------------------------------------------------------

def lock() -> threading.RLock:
    """Held while an entry is read, changed and written back."""
    return _lock


def root(data_dir: Path) -> Path:
    """The folder of every entry, `elements/`, with what an older arthouse kept in
    `cast/` moved there. Done once per process; when an entry could not be moved (a
    file held open on Windows) it is tried again a little later. An older arthouse
    still running may write in `cast/` again: what it writes comes over on the next
    start."""
    new = data_dir / FOLDER
    if data_dir in _rooted:
        return new
    with _lock:
        if data_dir not in _rooted and time.monotonic() >= _retry.get(data_dir, 0.0):
            try:
                done = _move_old(data_dir)
            except OSError as exc:  # `cast/` cannot be read: the entries in `elements/` still are
                logger.warning("could not read %s: %s", data_dir / OLD_FOLDER, exc)
                done = False
            if done:
                _rooted.add(data_dir)
            else:
                _retry[data_dir] = time.monotonic() + RETRY_SECONDS
    return new


def _move_old(data_dir: Path) -> bool:
    """Move `cast/` to `elements/`; whether nothing is left to try again."""
    old, new = data_dir / OLD_FOLDER, data_dir / FOLDER
    if not old.is_dir():
        return True
    if not new.exists():
        try:
            old.rename(new)
            return True
        except FileNotFoundError:
            return True  # another arthouse moved it a moment ago
        except OSError as exc:  # e.g. a file held open on Windows: one by one below
            logger.warning("could not move %s to %s: %s", old, new, exc)
    # Both are there (an older arthouse wrote again, or the move above failed): what
    # has no twin, by id or by name, comes over; a twin is left in `cast/`.
    names = {fold(e.name) for e in _read_all(new)}
    done = True
    for sub in (Path(), Path(REMOVED)):
        if not (old / sub).is_dir():
            continue
        for item in (old / sub).iterdir():
            if item.name == REMOVED or not item.is_dir():
                continue
            target = new / sub / item.name
            if target.exists():
                logger.warning("%s is in %s too: kept the one there", item.name, new)
                continue
            if sub == Path():
                name = _name_in(item)
                if name is not None and fold(name) in names:
                    logger.warning("%s in %s has the name of an entry in %s: left there",
                                   item.name, old, new)
                    continue
            if not _move_entry(item, target):
                done = False
    for sub in (old / REMOVED, old):
        try:
            sub.rmdir()
        except OSError:
            pass  # not empty: left as it is
    return done


def _read_all(where: Path) -> list[Entry]:
    found = []
    for path in where.glob(f"cast-*/{ENTRY_FILE}") if where.is_dir() else ():
        try:
            found.append(Entry.model_validate_json(path.read_text(encoding="utf-8")))
        except (ValidationError, ValueError, OSError):
            continue
    return found


def _name_in(item: Path) -> str | None:
    try:
        return json.loads((item / ENTRY_FILE).read_text(encoding="utf-8")).get("name")
    except (OSError, ValueError, AttributeError):
        return None


def _move_entry(item: Path, target: Path) -> bool:
    """One entry's folder moved whole, or not at all."""
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        item.rename(target)
        return True
    except OSError:
        pass
    # A file held open: copied under another name, put in place, then the old removed.
    part = target.with_name(f".moving-{target.name}")
    try:
        shutil.rmtree(part, ignore_errors=True)
        shutil.copytree(item, part)
        part.rename(target)
    except (OSError, shutil.Error) as exc:
        shutil.rmtree(part, ignore_errors=True)
        logger.warning("could not move %s: %s", item, exc)
        return False
    shutil.rmtree(item, ignore_errors=True)  # what stays is a twin: left alone after
    return True


def folder(data_dir: Path, entry_id: str) -> Path:
    return root(data_dir) / safe_id(entry_id)


def load(data_dir: Path, entry_id: str) -> Entry:
    path = folder(data_dir, entry_id) / ENTRY_FILE
    try:
        return Entry.model_validate_json(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ElementError(f"no element '{entry_id}'") from None
    except (ValidationError, ValueError, OSError) as exc:
        raise ElementError(f"element '{entry_id}' could not be read: {exc}") from None


def save(data_dir: Path, entry: Entry) -> None:
    """Write the entry, checked as it will be read back (a field too long would make it
    unreadable, and so lost)."""
    given = entry
    try:
        entry = Entry.model_validate(entry.model_dump())
    except ValidationError as exc:
        err = exc.errors()[0]
        raise ElementError(f"{'.'.join(str(x) for x in err.get('loc', ()))}: {err.get('msg')}"
                        ) from None
    where = folder(data_dir, entry.id)
    path = where / ENTRY_FILE
    try:
        before: Entry | None = Entry.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValidationError, ValueError):
        before = None
    if before is not None:
        for key in changed_fields(before, entry):
            entry.field_versions[key] = entry.version
        # New tags were written (any of them: the assistant writes what it was told
        # is missing in one call).
        if entry.tags_stale and (any(
                text and before.tags.get(vocab, {}).get(field) != text
                for vocab, kept in entry.tags.items() for field, text in kept.items()) or any(
                v.tags_look and (before.variants.get(k) or Variant()).tags_look != v.tags_look
                for k, v in entry.variants.items())):
            entry.tags_stale = False
    # The caller goes on with its own object: it sees what was written.
    given.field_versions, given.tags_stale = dict(entry.field_versions), entry.tags_stale
    where.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(entry.model_dump_json(indent=1), encoding="utf-8")
    tmp.replace(path)


def changed_fields(before: Entry, after: Entry) -> list[str]:
    """The fields (as `field_versions` names them) that differ between two versions."""
    out = [f for f in ("name", "kind", "traits", "look", "made_with", "portrait_model", "models",
                       "recipe", "voice") if
           getattr(before, f) != getattr(after, f)]
    if before.pictures[:1] != after.pictures[:1]:
        out.append("picture")
    if before.loras != after.loras:
        out.append("loras")
    for key in set(before.variants) | set(after.variants):
        if before.variants.get(key) != after.variants.get(key):
            out.append(f"variant:{key}")
    return out


def entries(data_dir: Path) -> list[Entry]:
    """Every entry, by name; one that cannot be read is skipped."""
    return sorted(_read_all(root(data_dir)), key=lambda e: fold(e.name))


def find(data_dir: Path, name: str, *, among: list[Entry] | None = None) -> Entry | None:
    """The entry of this name (or id), whatever the case and the accents."""
    wanted = fold(name)
    for entry in among if among is not None else entries(data_dir):
        if fold(entry.name) == wanted or entry.id == name:
            return entry
    return None


def close_names(name: str, among: list[Entry]) -> list[str]:
    """Names like `name`, for an error that says which exist."""
    wanted = fold(name)
    near = [e.name for e in among if wanted[:3] and fold(e.name).startswith(wanted[:3])]
    return near or [e.name for e in among][:8]


def copy_picture(data_dir: Path, entry: Entry, source: str, *, view: str,
                 from_generation: str | None) -> Picture:
    """Copy a generation's picture into the entry's folder."""
    src = Path(source)
    if not src.is_file():
        raise ElementError("that picture is not on the disk any more")
    where = folder(data_dir, entry.id)
    where.mkdir(parents=True, exist_ok=True)
    suffix = src.suffix.lower() if src.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp") else ".png"
    name = f"{_slug(view)}-{secrets.token_hex(3)}{suffix}"
    shutil.copyfile(src, where / name)
    return Picture(file=name, view=view, from_generation=from_generation)


def keep_voice(data_dir: Path, entry: Entry, sound: bytes) -> str:
    """Write a voice (FLAC, see `voices.flac`) in the entry's folder; its file name."""
    where = folder(data_dir, entry.id)
    where.mkdir(parents=True, exist_ok=True)
    name = f"voice-{secrets.token_hex(3)}.flac"
    (where / name).write_bytes(sound)
    return name


def voice_mark(entry: Entry) -> str | None:
    """What a line said by the character is said with: another voice, or other words of
    the same recording, is another mark. None without a voice."""
    if entry.voice is None or entry.kind != "character":
        return None
    return hashlib.sha256(f"{entry.id}|{entry.voice.file}|{entry.voice.says}".encode()
                          ).hexdigest()[:12]


def voice_path(data_dir: Path, entry: Entry, voice: Voice) -> Path:
    return folder(data_dir, entry.id) / Path(voice.file).name


def picture_path(data_dir: Path, entry: Entry, picture: Picture) -> Path:
    return folder(data_dir, entry.id) / Path(picture.file).name


def anchor(entry: Entry, variant: str | None = None) -> Picture | None:
    """The picture that stands for the entry (or its variant): the variant's own first
    picture, else the entry's."""
    if variant and entry.variants.get(variant) and entry.variants[variant].pictures:
        return entry.variants[variant].pictures[0]
    return entry.pictures[0] if entry.pictures else None


def move_out(data_dir: Path, entry: Entry) -> str:
    """Take the entry out, into `elements/_removed/`, where it can be found by hand.
    The name of its folder there, for `restore`."""
    src = folder(data_dir, entry.id)
    name = f"{entry.id}-{int(time.time())}-{secrets.token_hex(2)}"
    dest = root(data_dir) / REMOVED / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), str(dest))
    return name


_REMOVED_NAME = re.compile(r"^(cast-[0-9a-z-]{4,60})-\d+-[0-9a-f]{4}$")


def restore(data_dir: Path, removed: str) -> Entry:
    """Put back an entry `move_out` took out, under its own id."""
    m = _REMOVED_NAME.match(removed or "")
    if not m:
        raise ElementError("nothing to put back")
    src = root(data_dir) / REMOVED / removed
    dest = folder(data_dir, m.group(1))
    if not (src / ENTRY_FILE).is_file():
        raise ElementError("nothing to put back")
    if dest.exists():
        raise ElementError("an entry with that id is in the elements again")
    try:
        back = Entry.model_validate_json((src / ENTRY_FILE).read_text(encoding="utf-8"))
    except (OSError, ValidationError, ValueError) as exc:
        raise ElementError(f"it could not be read: {exc}") from None
    other = find(data_dir, back.name)
    if other is not None:
        raise ElementError(f"{other.name} is in the elements again")
    shutil.move(str(src), str(dest))
    return load(data_dir, m.group(1))


def touch(entry: Entry) -> None:
    entry.version += 1
    entry.updated_at = time.time()


# --- in a prompt -------------------------------------------------------------------------

def mentions(text: str) -> list[tuple[str, str | None, tuple[int, int]]]:
    """The entries a text names: (name, variant or None, span), in order."""
    out = []
    for m in _MENTION.finditer(text or ""):
        name = (m.group(1) or m.group(2) or "").strip()
        # A trailing dash is punctuation, not part of the name.
        name = name.rstrip("-") if m.group(2) else name
        if name:
            variant = fold(m.group(3)).replace(" ", "-").rstrip("-") if m.group(3) else None
            out.append((name, variant, m.span()))
    return out


def resolve(text: str, among: list[Entry], *, strict: bool = True
            ) -> tuple[list[tuple[Entry, str | None]], list[str]]:
    """The entries `text` names, with their variants, each once in order; and what is
    wrong (an unknown name or variant), in words. Not `strict` (a prompt that may have
    an @ of its own, such as a handle on a sign): an unknown name is the text's own and
    is left alone, unless it is near enough an entry's name to be a slip."""
    found: list[tuple[Entry, str | None]] = []
    problems: list[str] = []
    for name, variant, _ in mentions(text):
        entry = find(Path("."), name, among=among)
        if entry is None and not strict and not difflib.get_close_matches(
                fold(name), [fold(e.name) for e in among], n=1, cutoff=_SLIP):
            continue
        if entry is None:
            near = close_names(name, among) if among else []
            spaced = [n for n in near if " " in n and fold(n).startswith(fold(name))]
            problems.append(f"no one called @{name} in the elements"
                            + (f" (there is {', '.join(near)})" if among else " (it is empty)")
                            + (f": a name with spaces is written @[{spaced[0]}]"
                               if spaced else ""))
            continue
        if variant and variant not in entry.variants and not entry.variants:
            # "@Mira:10pm": no variants at all, so the colon was the text's own.
            variant = None
        elif variant and variant not in entry.variants:
            have = ", ".join(entry.variants)
            problems.append(f"{entry.name} has no variant '{variant}' (variants: {have}). "
                            "A change for one picture only goes in the text, not after the "
                            "name")
            continue
        if all(e.id != entry.id or v != variant for e, v in found):
            found.append((entry, variant))
    return found, problems


#: What stands for an entry in a prompt when its name need not be there: a name a model
#: does not know is drawn as text (a sign reading "MIRA").
_STAND_IN = {"character": "the character", "place": "the place", "object": "the object",
             "style": "this style"}


def named(found: list[tuple[Entry, str | None]]) -> set[str]:
    """The kinds whose entries a prompt must name to tell them apart: more than one
    entry (not variant) of that kind."""
    kinds = [e.kind for e in {e.id: e for e, _ in found}.values()]
    return {k for k in kinds if kinds.count(k) > 1}


def plain_text(text: str, found: list[tuple[Entry, str | None]],
               instead: dict[str, str] | None = None) -> str:
    """The text as the model reads it: each mention replaced by the entry's name when
    the names are needed to tell entries apart (`named`), else by "the character", "the
    place"... `instead` gives, by entry id, the words for the ones that go in another way."""
    names = named(found)

    def name_of(m: re.Match) -> str:
        name = (m.group(1) or m.group(2) or "").strip()
        tail = ""
        if m.group(2):
            stripped = name.rstrip("-")
            tail, name = name[len(stripped):], stripped
        entry = find(Path("."), name, among=[e for e, _ in found])
        if entry is None:
            return m.group(0)
        variant = m.group(3)
        if variant and fold(variant).replace(" ", "-").rstrip("-") not in entry.variants:
            tail += ":" + variant  # "@Mira:10pm": the colon was the text's own
        own = (instead or {}).get(entry.id)
        return (own or (entry.name if entry.kind in names else _STAND_IN[entry.kind])) + tail
    return _MENTION.sub(name_of, text or "")


def without_mentions(text: str) -> str:
    """The text with each mention taken out."""
    return _MENTION.sub(" ", text or "")


def said(text: str) -> str:
    """The text with each mention written as the bare name, as someone says it."""
    return _MENTION.sub(lambda m: (m.group(1) or m.group(2)).strip(), text)


def renamed(text: str, old: str, entry: Entry) -> str:
    """`text` with each mention of the name `old` written with the entry's name now,
    its variant kept."""
    wanted = fold(old)

    def again(m: re.Match) -> str:
        name = (m.group(1) or m.group(2) or "").strip()
        tail = ""
        if m.group(2):
            stripped = name.rstrip("-")
            tail, name = name[len(stripped):], stripped
        if fold(name) != wanted:
            return m.group(0)
        variant = m.group(3)
        # A dash before ":variant" is no punctuation of the text: it goes.
        return f"{mention(entry)}:{variant}" if variant else mention(entry) + tail
    return _MENTION.sub(again, text or "")


def unmarked(text: str, among: list[Entry]) -> list[str]:
    """Names of elements written in `text` without `@`: probably meant as mentions."""
    marked = {fold(n) for n, _, _ in mentions(text)}
    out = []
    bare = re.sub(r"[^\w]+", " ", _MENTION.sub(" ", text or ""))
    folded = " " + fold(bare) + " "
    for entry in among:
        key = fold(entry.name)
        if key not in marked and f" {key} " in folded:
            out.append(entry.name)
    return out


def describe(entry: Entry, variant: str | None = None, vocabulary: str | None = None) -> str:
    """What the entry adds to a prompt: its traits and its look (the variant's in place
    of its own), in tags when the model reads that vocabulary and the entry has them."""
    var = entry.variants.get(variant) if variant else None
    tags = entry.tags.get(vocabulary) if vocabulary else None
    if tags and (tags.get("traits") or tags.get("look")):
        traits = tags.get("traits") or entry.traits
        look = (var.tags_look or var.look) if var and (var.tags_look or var.look) else (
            tags.get("look") or entry.look)
    else:
        traits = entry.traits
        look = (var.look or entry.look) if var else entry.look
    return ", ".join(p.strip().strip(",").strip() for p in (traits, look) if p and p.strip())


def loras_for(entry: Entry, package: str, variant: str | None = None) -> list[Lora]:
    """The entry's LoRAs for one image package, with the variant's strengths over them."""
    own = [lo for lo in entry.loras if lo.package == package]
    var = entry.variants.get(variant) if variant else None
    if var:
        over = {(lo.package, lo.name): lo for lo in var.loras}
        own = [over.pop((lo.package, lo.name), lo) for lo in own]
        own += [lo for lo in over.values() if lo.package == package]
    return own


def used_hash(data_dir: Path, entry: Entry, variant: str | None, package: str | None) -> str:
    """What a picture made from the entry is made from: change any of it and the picture
    is out of date. Changing another variant does not count."""
    pic = anchor(entry, variant)
    if pic is not None and entry.kind == "style" and pic.view == COVER:
        pic = None  # only shown, never followed
    var = entry.variants.get(variant) if variant else None
    stamp = None
    if pic is not None:
        try:
            stamp = picture_path(data_dir, entry, pic).stat().st_size
        except OSError:
            stamp = None
    parts = [entry.kind, entry.traits, var.look if var and var.look else entry.look,
             entry.tags, var.tags_look if var else None, pic.file if pic else None, stamp,
             [lo.model_dump() for lo in loras_for(entry, package or "", variant)]]
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]


def summary(entry: Entry, *, long: bool = False) -> dict[str, Any]:
    """The entry as the assistant reads it: short in a list, whole when asked for."""
    text = entry.traits + (f"; {entry.look}" if entry.look else "")
    out: dict[str, Any] = {"name": entry.name, "mention": mention(entry), "kind": entry.kind,
                           "about": text if long else (text[:80] + ("..." if len(text) > 80 else "")),
                           "pictures": len(entry.pictures)}
    if entry.variants:
        out["variants"] = list(entry.variants)
    if entry.recipe and entry.kind == "style":
        out["recipe"] = entry.recipe.model_dump(exclude_defaults=True) if long else (
            f"{entry.recipe.package}, {entry.recipe.file}")
    if long:
        out.update({"id": entry.id, "version": entry.version, "traits": entry.traits,
                    "look": entry.look, "made_with": entry.made_with,
                    "views": [p.view for p in entry.pictures]})
        if entry.tags:
            out["tags"] = entry.tags
        if entry.tags_stale:
            out["tags_stale"] = ("its words changed and the old tags were dropped: write "
                                 "new tags for them")
        if entry.loras:
            out["loras"] = [lo.model_dump() for lo in entry.loras]
        if entry.voice and entry.kind == "character":
            out["voice"] = {"about": entry.voice.about or "a recording",
                            "says": entry.voice.says, "seconds": entry.voice.seconds}
        if entry.models:
            out["models"] = dict(entry.models)
        if entry.variants:
            out["variants"] = {k: {"look": v.look, "pictures": len(v.pictures),
                                   **({"name": v.name} if v.name else {})}
                               for k, v in entry.variants.items()}
    return out
