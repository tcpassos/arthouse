"""What the Elements page asks for: portraits of an entry and tries of it in a scene, and a
character's voice and lines said in it.

The page asks with one call and polls what it reads; they are made here, one
at a time, by one worker thread that ends when nothing is left. A portrait is kept as
a candidate in the entry's folder (`drafts.json`) until the user picks it, and so is a
voice; a try and a line are kept in memory only, with the last few per entry. All are
generations of their own operation, left out of the user's recent images and audios.

While a scene video is being generated the worker waits: on a small GPU a portrait
between two clips would unload the video model and load it back each time.
"""
from __future__ import annotations

import asyncio
import hashlib
import itertools
import json
import logging
import re
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from arthouse import elements as elements_mod
from arthouse import elements_server, jobs, modelpkg
from arthouse import server as srv
from arthouse import voices as voices_mod
from arthouse.elements import ElementError, Entry
from arthouse.modelpkg import ModelPackage
from arthouse.render import control as control_mod
from arthouse.render import generate as gen_mod
from arthouse.render import library
from arthouse.render import workflow as workflow_mod

logger = logging.getLogger(__name__)

PORTRAIT, TRY = "cast_portrait", "cast_try"
VOICE, LINE = "cast_voice", "cast_line"
#: What the page can cancel, one at a time: a cancel of one leaves the others going.
CANCELS = {"portrait": (PORTRAIT,), "try": (TRY,), "voice": (VOICE,), "line": (LINE,)}
DRAFTS = "drafts.json"
#: Candidate portraits kept per entry and variant, tries kept per entry.
CANDIDATES_MAX = 6
TRIES_MAX = 6
#: Voices kept per character when another is asked for, and lines said in them.
VOICES_MAX = 3
LINES_MAX = 3
#: Pictures waiting, per entry and in all.
QUEUE_PER_ENTRY = 4
QUEUE_MAX = 12
#: Seconds between looks at a render, and the most one is waited.
POLL = 3.0
PATIENCE = 900.0
#: How a place's picture is asked for: empty (people in it would come back in every
#: scene), at eye level, by the model's vocabulary. Measured on Anima 1.2b: "wide shot"
#: or "perspective" added nothing (the latter a dark vignette); what keeps a square from
#: coming out as an isometric diorama is its words naming what is around it.
SCENERY = {"danbooru": "scenery, no humans, eye level, background",
           None: "an empty place with no people, seen at eye level, as a scene's background"}
#: What makes a picture a bust portrait, in tags or in words.
BUST = {"danbooru": "upper body, looking at viewer, simple background, white background, "
                    "solo",
        None: "bust portrait, head and shoulders, looking at the camera, plain light "
              "background"}


class WorkRefused(ElementError):
    """A picture that cannot be asked for now; `code` says why, for the page."""

    def __init__(self, message: str, code: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass
class Item:
    kind: str                       # PORTRAIT, TRY, VOICE or LINE
    entry_id: str
    variant: str | None = None
    text: str = ""                  # a try's scene, or a line
    draft: dict[str, Any] = field(default_factory=dict)
    picture: str | None = None      # a portrait following this image
    promote: bool = False           # becomes the entry's picture when it has none
    made_from: str = ""
    #: A view of a place made from its main picture by `angles` (an `Angle` dumped).
    angle: dict[str, Any] | None = None
    #: A voice to make ({about, says, choices}), or the one a line is said in
    #: ({generation_id, says?}).
    voice: dict[str, Any] = field(default_factory=dict)
    id: int = field(default_factory=lambda: next(_ids))
    waiting: bool = False
    gen_id: str | None = None
    finished: bool = False          # kept: a cancel that comes now changes nothing


_ids = itertools.count(1)
_lock = threading.Lock()
_queue: deque[Item] = deque()
_current: Item | None = None
_alive = False
_cancelled: set[int] = set()
_tries: dict[str, list[dict[str, Any]]] = {}
_lines: dict[str, list[dict[str, Any]]] = {}
_seconds: dict[str, float] = {}
#: The last portrait of each entry that failed, and why.
_errors: dict[str, str] = {}
#: Why, for the page to say in its own words (e.g. "no_image_model").
_error_codes: dict[str, str] = {}
#: The last voice of each entry that failed: (why, its code or None).
_voice_errors: dict[str, tuple[str, str | None]] = {}
_collected = False


def _cfg():
    return srv.settings()


# --- what is asked ------------------------------------------------------------------------

def words_hash(entry: Entry, variant: str | None) -> str:
    """What a portrait is drawn from: changing it makes the portrait another one."""
    var = entry.variants.get(variant) if variant else None
    parts = [entry.kind, entry.traits, var.look if var else entry.look]
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:12]


def with_draft(entry: Entry, draft: dict[str, Any], variant: str | None) -> Entry:
    """A copy of the entry as the page shows it, unsaved words included (and the tags
    of changed words dropped, as a save would)."""
    copy = entry.model_copy(deep=True)
    for f in ("traits", "look"):
        value = draft.get(f)
        if isinstance(value, str) and value.strip() != getattr(copy, f):
            setattr(copy, f, value.strip()[:elements_mod.TEXT_MAX])
            for kept in copy.tags.values():
                kept.pop(f, None)
    look = draft.get("variant_look")
    if variant and isinstance(look, str):
        var = copy.variants.setdefault(variant, elements_mod.Variant())
        if look.strip() != var.look:
            var.look, var.tags_look = look.strip()[:elements_mod.TEXT_MAX], ""
    return copy


def ask(items: list[Item]) -> None:
    """Queue pictures; the worker starts when it is not running."""
    global _alive
    with _lock:
        mine = sum(1 for i in _queue if i.entry_id == items[0].entry_id) + (
            1 if _current is not None and _current.entry_id == items[0].entry_id else 0)
        if mine + len(items) > QUEUE_PER_ENTRY or len(_queue) + len(items) > QUEUE_MAX:
            raise WorkRefused("too many pictures waiting: wait for these", "busy")
        if items[0].kind == VOICE:
            _voice_errors.pop(items[0].entry_id, None)
        elif items[0].kind != LINE:
            _errors.pop(items[0].entry_id, None)
            _error_codes.pop(items[0].entry_id, None)
        for item in items:
            _queue.append(item)
            if item.kind == TRY:
                tries = _tries.setdefault(item.entry_id, [])
                tries.insert(0, {"id": item.id, "text": item.text, "variant": item.variant,
                                 "status": "waiting"})
                for old in tries[TRIES_MAX:]:
                    _drop_generation(old.get("generation_id"))
                del tries[TRIES_MAX:]
            elif item.kind == LINE:
                lines = _lines.setdefault(item.entry_id, [])
                lines.insert(0, {"id": item.id, "text": item.text, "status": "waiting",
                                 "voice": item.voice.get("generation_id")})
                for old in lines[LINES_MAX:]:
                    _drop_generation(old.get("generation_id"))
                del lines[LINES_MAX:]
        if not _alive:
            _alive = True
            threading.Thread(target=_run, name="arthouse-elements", daemon=True).start()


async def cancel(entry_id: str, what: str = "portrait") -> None:
    """Drop what is still waiting for the entry, and what is being made, of one of
    `CANCELS`: its portraits, its test pictures, its voice or its line."""
    kinds = CANCELS[what]
    with _lock:
        for item in [i for i in _queue if i.entry_id == entry_id and i.kind in kinds]:
            _queue.remove(item)
            _forget_shown(item)
        if _current is not None and _current.entry_id == entry_id and _current.kind in kinds:
            _cancelled.add(_current.id)
            gen_id = _current.gen_id
        else:
            gen_id = None
    if gen_id:
        gen = gen_mod.load_generation(_cfg().generations_dir, gen_id)
        if gen is not None and gen.status != "done":
            try:
                await srv._client_of(gen).cancel(gen.prompt_id)
            except Exception as exc:  # noqa: BLE001  ComfyUI may be gone: the result is dropped anyway
                logger.warning("could not stop %s: %s", gen_id, exc)


def drop_try(entry_id: str, try_id: int, keep: bool = False) -> str | None:
    """Take a try off the list; with `keep`, its picture becomes one of the user's own
    images (its id is returned)."""
    with _lock:
        tries = _tries.get(entry_id, [])
        found = next((t for t in tries if t["id"] == try_id), None)
        if found is None:
            return None
        gen_id = found.get("generation_id")
        if keep:
            if found.get("status") != "done" or not gen_id:
                return None
        else:
            tries.remove(found)
            for item in [i for i in _queue if i.id == try_id]:
                _queue.remove(item)
            if _current is not None and _current.id == try_id:
                _cancelled.add(try_id)  # the worker deletes what it makes
                return None
    if keep:
        gen = gen_mod.load_generation(_cfg().generations_dir, gen_id)
        if gen is not None:
            gen.operation = gen_mod.OPERATION
            gen_mod.save_generation(_cfg().generations_dir, gen)
            with _lock:
                found["kept"] = True
        return gen_id
    _drop_generation(gen_id)
    return gen_id


def state(entry_id: str) -> dict[str, Any]:
    """What the page shows of the entry's work: the picture being made, those waiting,
    the tries, the voice being made and the lines."""
    with _lock:
        waiting = [i for i in _queue if i.entry_id == entry_id and i.kind == PORTRAIT]
        mine = _current if _current is not None and _current.entry_id == entry_id else None
        out: dict[str, Any] = {
            key: [dict(t) for t in shown.get(entry_id, []) if t["id"] not in _cancelled]
            for key, shown in (("tries", _tries), ("lines", _lines))}
        if (mine is not None and mine.kind == VOICE and mine.id not in _cancelled) or any(
                i.entry_id == entry_id and i.kind == VOICE for i in _queue):
            out["vjob"] = True
        if entry_id in _voice_errors:
            out["voice_error"], code = _voice_errors[entry_id]
            if code:
                out["voice_error_code"] = code
        if entry_id in _errors:
            out["portrait_error"] = _errors[entry_id]
            if entry_id in _error_codes:
                out["portrait_error_code"] = _error_codes[entry_id]
        if mine is not None and mine.waiting:
            out["waiting_video"] = True  # a scene's video goes first
        doing = mine if mine is not None and mine.kind == PORTRAIT else None
        if doing is not None or waiting:
            out["job"] = {"left": len(waiting) + (1 if doing else 0),
                          "variant": (doing or waiting[0]).variant,
                          "waiting_video": bool(doing and doing.waiting)}
    return out


def seconds(package: str, file: str | None = None) -> float | None:
    """How long the last portrait or try took with that model file of the package
    (None: the one every render uses); a larger file can take several times as long."""
    pkg = srv.image_packages().get(package)
    if file is None and pkg is not None:
        file = srv.model_file(pkg)
    return _seconds.get(f"{package}|{file}")


def seconds_of_angle() -> float | None:
    """How long the last view of a place made from its picture took."""
    return _seconds.get(ANGLES)


# --- candidates ---------------------------------------------------------------------------

def _drafts_path(data_dir: Path, entry_id: str) -> Path:
    return elements_mod.folder(data_dir, entry_id) / DRAFTS


def candidates(data_dir: Path, entry_id: str) -> dict[str, Any]:
    try:
        return json.loads(_drafts_path(data_dir, entry_id).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _write_drafts(data_dir: Path, entry_id: str, drafts: dict[str, Any]) -> None:
    path = _drafts_path(data_dir, entry_id)
    if not path.parent.is_dir():
        return  # the entry was taken out: nothing of it is made again
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(drafts, indent=1), encoding="utf-8")
    tmp.replace(path)


def forget_candidate(data_dir: Path, entry_id: str, gen_id: str) -> None:
    with elements_mod.lock():
        drafts = candidates(data_dir, entry_id)
        kept = [c for c in drafts.get("portraits", []) if c.get("generation_id") != gen_id]
        if len(kept) != len(drafts.get("portraits", [])):
            drafts["portraits"] = kept
            _write_drafts(data_dir, entry_id, drafts)
            _drop_generation(gen_id)


def prune_voices(data_dir: Path, entry_id: str, keep: str | None) -> None:
    """Drop the oldest voices when another is asked for, but the one the page's draft
    has (`keep`)."""
    with elements_mod.lock():
        drafts = candidates(data_dir, entry_id)
        old = [v for v in drafts.get("voices", [])[:-VOICES_MAX] if v["generation_id"] != keep]
        if old:
            drafts["voices"] = [v for v in drafts["voices"] if v not in old]
            _write_drafts(data_dir, entry_id, drafts)
    for one in old:
        _drop_generation(one["generation_id"])


def _drop_generation(gen_id: str | None) -> None:
    """Delete a hidden picture or audio nobody keeps."""
    if not gen_id:
        return
    cfg = _cfg()
    gen = gen_mod.load_generation(cfg.generations_dir, gen_id)
    if gen is None or gen.operation not in (PORTRAIT, TRY, VOICE, LINE):
        return
    for path in gen.images:
        Path(path).unlink(missing_ok=True)
    gen_mod.forget_generation(cfg.generations_dir, gen_id)


def _shown(item: Item) -> list[dict[str, Any]]:
    """The list the page shows a try or a line in (an empty one for the rest)."""
    return {TRY: _tries, LINE: _lines}.get(item.kind, {}).get(item.entry_id, [])


def _forget_shown(item: Item) -> None:
    shown = _shown(item)
    shown[:] = [t for t in shown if t["id"] != item.id]


def collect_after_restart() -> None:
    """Portraits and voices that were being made when arthouse stopped: collected once."""
    global _collected
    if _collected:
        return
    _collected = True
    data_dir = _cfg().data_dir
    for entry in elements_mod.entries(data_dir):
        # Under the entries' lock, as _set_pending writes: a record seen here belongs to
        # a picture this process is making (not collected twice) or to an earlier one.
        with elements_mod.lock():
            with _lock:
                live = {i.gen_id for i in (*_queue, *([_current] if _current else []))
                        if i.gen_id}
            pending = [p for p in candidates(data_dir, entry.id).get("pending", [])
                       if p.get("generation_id") not in live]
        if pending:
            try:
                ask([Item(kind=VOICE if p.get("kind") == VOICE else PORTRAIT,
                          entry_id=entry.id, variant=p.get("variant"),
                          gen_id=p.get("generation_id"), made_from=p.get("made_from", ""),
                          promote=bool(p.get("promote")), voice=p.get("voice") or {})
                     for p in pending[:QUEUE_PER_ENTRY]])
            except WorkRefused:
                pass


# --- making them --------------------------------------------------------------------------

def _run() -> None:
    global _current, _alive
    try:
        asyncio.run(_loop())
    finally:  # whatever ended the loop, the next ask starts another
        with _lock:
            _current, _alive = None, False


async def _loop() -> None:
    global _current, _alive
    while True:
        with _lock:
            if not _queue:
                _current, _alive = None, False
                return
            item = _current = _queue.popleft()
        lost = False
        try:
            while _video_running() and not _is_cancelled(item):
                item.waiting = True
                await asyncio.sleep(POLL)
            item.waiting = False
            if not _is_cancelled(item):
                await _make(item)
        except Exception as exc:
            if not isinstance(exc, WorkRefused):
                logger.exception("elements %s failed", item.kind)
            _failed(item, str(exc) or type(exc).__name__, getattr(exc, "code", None))
            lost = True
        finally:
            # Never under `_lock`: what follows takes the entries' lock.
            with _lock:
                dropped = item.id in _cancelled and not item.finished
                _cancelled.discard(item.id)
                if dropped:
                    _forget_shown(item)
            if (dropped or lost) and not item.finished:
                _drop_generation(item.gen_id)
                _set_pending(item, None)


def _video_running() -> bool:
    """A scene's video is being made (joining its clips needs no GPU)."""
    return jobs.running("scene:", but="scene:join:")


def _is_cancelled(item: Item) -> bool:
    with _lock:
        return item.id in _cancelled


async def _package(entry: Entry) -> ModelPackage:
    known = srv.image_packages()
    installed = await srv.available()
    # The model whose scenes follow the entry's picture: a character's, or a place's.
    follows = [n for n, p in known.items() if "character" in p.controls] \
        if entry.kind != "place" else [n for n, p in known.items()
                                       if "place" in modelpkg.follows(p)]
    # The page shows the same choice (the first installed model that follows a picture).
    for name in (entry.portrait_model, *follows, entry.made_with, *known):
        if name in known and (installed is None or name in installed):
            return known[name]
    raise WorkRefused("no image model is installed here: install_package adds one "
                      "(get_guide lists them)", "no_image_model")


async def _make(item: Item) -> None:
    cfg = _cfg()
    try:
        entry = elements_mod.load(cfg.data_dir, item.entry_id)
    except ElementError:
        return
    if item.gen_id:  # collected after a restart
        gen = gen_mod.load_generation(cfg.generations_dir, item.gen_id)
        if gen is None:
            _set_pending(item, None)
            return
        await _collect(item, srv._client_of(gen), gen, None)
        return
    if item.angle is not None:
        await _make_angle(item, entry)
        return
    if item.kind in (VOICE, LINE):
        await _make_audio(item, entry)
        return
    shown = with_draft(entry, item.draft, item.variant)
    pkg = await _package(entry)
    # A character's own model file draws its portraits and tries (a place has none).
    file = await elements_server.installed_file(
        pkg, entry.models.get(pkg.name) if entry.kind == "character" else None)
    started = time.monotonic()
    if item.kind == PORTRAIT and entry.kind == "place":
        # The place empty, at eye level, in the scene's wide shape: what its picture is for.
        size = elements_server._size_name(pkg, "16:9")
        about = elements_mod.describe(shown, None, pkg.vocabulary)
        prompt = ", ".join(p for p in (SCENERY.get(pkg.vocabulary, SCENERY[None]), about) if p)
        lora_list = elements_mod.loras_for(shown, pkg.name, None)
        loras = [{"name": lo.name, "strength": lo.strength} for lo in lora_list]
        triggers = [lo.trigger for lo in lora_list if lo.trigger]
        if triggers:
            prompt = ", ".join([*triggers, prompt])
        control = None
    elif item.kind == PORTRAIT:
        size = elements_server._size_name(pkg, "1:1")
        dims = pkg.operation(gen_mod.OPERATION).sizes[size]
        about = elements_mod.describe(shown, item.variant, pkg.vocabulary)
        prompt = ", ".join(p for p in (BUST.get(pkg.vocabulary, BUST[None]), about) if p)
        control = None
        if item.picture and "character" in pkg.controls:
            # Asked for: a missing control file is told, not passed over.
            control = {"generation_id": item.picture, "kind": "character"}
        elif (elements_mod.anchor(entry) is not None and shown.traits == entry.traits
              and await _can_follow(pkg, "character")):
            # The same face as the picture, unless the face itself is being rewritten.
            try:
                control = {"generation_id": elements_server._reference(pkg, entry, None, dims),
                           "kind": "character"}
            except ElementError as exc:
                logger.warning("portrait of %s from words alone: %s", entry.id, exc)
        loras = [{"name": lo.name, "strength": lo.strength}
                 for lo in elements_mod.loras_for(shown, pkg.name, item.variant)]
        triggers = [lo.trigger for lo in elements_mod.loras_for(shown, pkg.name, item.variant)
                    if lo.trigger]
        if triggers:
            prompt = ", ".join([*triggers, prompt])
    else:
        size = elements_server._size_name(pkg, "16:9")
        dims = pkg.operation(gen_mod.OPERATION).sizes[size]
        everyone = [shown if e.id == shown.id else e for e in elements_mod.entries(cfg.data_dir)]
        text = _marked(item.text, shown)
        wanted, _ = elements_mod.resolve(text, everyone)
        if not any(e.id == shown.id for e, _ in wanted):
            wanted.insert(0, (shown, item.variant))
        else:
            wanted = [(e, item.variant if e.id == shown.id and not v else v) for e, v in wanted]
        prompt, controls, loras, _ = elements_server._compose(
            text, wanted, pkg, "", dims, await elements_server.usable_controls(pkg, wanted),
            file=file)
        control = controls[0] if len(controls) == 1 else controls or None
    if _is_cancelled(item):
        return
    client = srv._client()
    picked = elements_server._picture_params(pkg, file, loras)
    # The file decides the variant too, where a package's variants are by file (krea2).
    run, _ = await srv.active_package(picked, package=pkg.name)
    params = srv.file_values(run, picked)
    follow: dict[str, Any] = {}
    asked = control_mod.parse_all(control, run.controls)
    if asked:
        size, follow = await srv._follow_all(client, run, asked, size)
    # Started without waiting, so that a cancel knows which job to stop; labelled
    # hidden from the start, and left untagged (nobody reads these files' metadata).
    gen = await srv._start(client, run, cfg.generations_dir, prompt=prompt, size=size,
                           params=params or None, operation=item.kind, **follow)
    with _lock:
        item.gen_id = gen.id
    _set_pending(item, gen.id)
    await _collect(item, client, gen, started)


#: The package that makes a view of a place from its main picture, and its workflows:
#: one that moves the camera, one that shows a part of the place up close.
ANGLES, ANGLE, ANGLE_PART = "angles", "angle", "angle_part"


def angle_workflow(angle: elements_mod.Angle) -> tuple[str, dict[str, Any]]:
    """The workflow of `ANGLES` that makes a view, and its inputs but the picture."""
    if angle.part.strip():
        return ANGLE_PART, {"part": angle.part.strip(), "height": angle.height,
                            "distance": angle.distance}
    return ANGLE, {"turn": angle.turn, "height": angle.height, "distance": angle.distance}


async def _make_angle(item: Item, entry: Entry) -> None:
    """A view of the place from its main picture, by the `angles` package."""
    cfg = _cfg()
    pkg = srv.packages().get(ANGLES)
    if pkg is None:
        raise WorkRefused("the angles package is not known here", "no_angles")
    if not entry.pictures:
        raise WorkRefused("the place has no main picture", "no_main_picture")
    angle = elements_mod.Angle.model_validate(item.angle)
    name, values = angle_workflow(angle)
    client = srv._client()
    info = await srv._object_info(client)
    source = elements_server._reference(pkg, entry, None, (0, 0), whole=True)
    # The main picture used now, which may not be the one there when the view was asked.
    item.made_from = entry.pictures[0].file
    values["image"] = source
    values, _notes = workflow_mod.check(pkg, name, values, lookup=srv._lookup,
                                        recent=lambda kind: [],
                                        files=workflow_mod.offered(pkg, info))
    if workflow_mod.missing(pkg, name, info, values):
        raise WorkRefused("the angles package is not installed: install_package adds it",
                          "no_angles")
    if _is_cancelled(item):
        return
    started = time.monotonic()
    gen = await workflow_mod.start(
        client, pkg, name, cfg.generations_dir, values=values,
        media={"image": gen_mod.load_generation(cfg.generations_dir, source)},
        notes=[], operation=PORTRAIT)
    with _lock:
        item.gen_id = gen.id
    _set_pending(item, gen.id)
    await _collect(item, client, gen, None)
    if item.finished:
        _seconds[ANGLES] = round(time.monotonic() - started)


async def _make_audio(item: Item, entry: Entry) -> None:
    """A voice from its description, or a line said in one, by the `voice` package."""
    cfg = _cfg()
    pkg = srv.packages().get(elements_server.VOICES)
    if pkg is None:
        raise WorkRefused("the voice package is not known here", "no_voice")
    client = srv._client()
    info = await srv._object_info(client)
    media: dict[str, gen_mod.Generation] = {}
    if item.kind == VOICE:
        name = elements_server.VOICE_DESIGN
        asked = {"voice": item.voice["about"], "text": item.voice["says"]}
    else:
        name = elements_server.VOICE_SPEAK
        media["sample"] = _voice_of_line(item, entry)
        asked = {"sample": media["sample"].id, "text": item.text}
    if workflow_mod.missing(pkg, name, info, asked):
        raise WorkRefused("the voice package is not installed: install_package adds it",
                          "no_voice")
    try:
        values, _notes = workflow_mod.check(pkg, name, asked, lookup=srv._lookup,
                                            recent=lambda kind: [],
                                            files=workflow_mod.offered(pkg, info))
    except workflow_mod.InputProblems as exc:
        raise WorkRefused("; ".join(exc.problems), "refused") from None
    if _is_cancelled(item):
        return
    gen = await workflow_mod.start(client, pkg, name, cfg.generations_dir, values=values,
                                   media=media, notes=[], operation=item.kind)
    with _lock:
        item.gen_id = gen.id
    _set_pending(item, gen.id)
    await _collect(item, client, gen, None)


def _voice_of_line(item: Item, entry: Entry) -> gen_mod.Generation:
    """The voice a line is said in: the character's, or the one the page's draft has."""
    wanted = item.voice.get("generation_id")
    if entry.voice is not None and entry.voice.from_generation == wanted:
        says = item.voice.get("says")
        if says and says != entry.voice.says:  # corrected on the page, not saved yet
            entry = entry.model_copy(update={"voice": entry.voice.model_copy(
                update={"says": says})})
        return elements_server.voice_reference(entry)
    gen = gen_mod.load_generation(_cfg().generations_dir, str(wanted))
    if gen is None:
        raise WorkRefused("that voice is not there any more", "voice_gone")
    return gen


async def _collect(item: Item, client: Any, gen: gen_mod.Generation,
                   started: float | None) -> None:
    gen = await _wait(client, item, gen)
    if _is_cancelled(item):
        return
    if gen.status != "done" or not gen.images:
        _failed(item, gen.error or ("the audio was not made" if item.kind in (VOICE, LINE)
                                    else "the picture was not made"))
        _drop_generation(gen.id)
        _set_pending(item, None)
        return
    if item.kind == VOICE and gen.duration_seconds is not None and not (
            voices_mod.MIN_SECONDS <= gen.duration_seconds <= voices_mod.MAX_SECONDS):
        # Offered, it would only be refused when saved.
        long = gen.duration_seconds > voices_mod.MAX_SECONDS
        _failed(item, f"the voice came out with {gen.duration_seconds:g} seconds",
                "voice_made_long" if long else "voice_made_short")
        _drop_generation(gen.id)
        _set_pending(item, None)
        return
    if started is not None:
        pkg = srv.image_packages().get(gen.model)
        used = srv.model_file(pkg, gen.params) if pkg is not None else None
        _seconds[f"{gen.model}|{used}"] = round(time.monotonic() - started)
    await _finish(item, gen)


async def _wait(client: Any, item: Item, gen: gen_mod.Generation) -> gen_mod.Generation:
    """The generation once ComfyUI is done with it; stopped when cancelled or when it
    takes longer than PATIENCE (a busy ComfyUI, or one that went away)."""
    cfg = _cfg()
    deadline = time.monotonic() + PATIENCE
    while gen.status == "running":
        if _is_cancelled(item) or time.monotonic() > deadline:
            try:
                await client.cancel(gen.prompt_id)
            except Exception as exc:  # noqa: BLE001  ComfyUI may be gone: dropped anyway
                logger.warning("could not stop %s: %s", gen.id, exc)
            if not _is_cancelled(item):
                gen.status, gen.error = "failed", "it took too long"
            return gen
        if gen.workflow:  # a view made by a package's workflow
            pkg = srv.packages().get(gen.model)
            gen = await srv._finish_workflow_noting(
                client, gen, cfg.generations_dir, cfg.images_dir, timeout=POLL,
                op=pkg.workflows().get(gen.workflow) if pkg is not None else None)
        else:
            gen = await srv._finish_noting(client, gen, cfg.generations_dir, cfg.images_dir,
                                           timeout=POLL)
    return gen


async def _can_follow(pkg: ModelPackage, kind: str | None) -> bool:
    """Whether the model's control `kind` is there to use; without it the picture is
    made from the words alone."""
    spec = pkg.controls.get(kind or "")
    if spec is None:
        return False
    client = srv._client()
    try:
        for folder, file in spec.files():
            if not library.file_installed(await client.model_files(folder), file):
                return False
    except Exception:  # noqa: BLE001  ComfyUI not answering: the render says so
        return True
    return True


def _marked(text: str, entry: Entry) -> str:
    """The text with the entry's name written as a mention where it was written bare."""
    out = text
    if elements_mod.unmarked(out, [entry]):
        out = re.sub(rf"(?<![\w@\[]){re.escape(entry.name)}(?![\w\]])",
                     lambda _: elements_mod.mention(entry), out, flags=re.IGNORECASE)
    return out


async def _finish(item: Item, gen: gen_mod.Generation) -> None:
    cfg = _cfg()
    with _lock:  # from here a cancel changes nothing: the picture is kept
        if item.id in _cancelled:
            return
        item.finished = True
        if item.kind in (TRY, LINE):
            for t in _shown(item):
                if t["id"] == item.id:
                    t.update(status="done", generation_id=gen.id)
            return
    with elements_mod.lock():
        try:
            entry = elements_mod.load(cfg.data_dir, item.entry_id)
        except ElementError:
            _drop_generation(gen.id)
            return
        drafts = candidates(cfg.data_dir, entry.id)
        drafts["pending"] = [p for p in drafts.get("pending", [])
                             if p.get("generation_id") != gen.id]
        if item.kind == VOICE:
            _keep_voice(item, gen, drafts)
            _write_drafts(cfg.data_dir, entry.id, drafts)
            return
        portraits = drafts.setdefault("portraits", [])
        portraits.insert(0, {"generation_id": gen.id, "variant": item.variant,
                             "made_from": item.made_from, "created_at": time.time()})
        same = [c for c in portraits if c.get("variant") == item.variant]
        for old in same[CANDIDATES_MAX:]:
            portraits.remove(old)
            _drop_generation(old.get("generation_id"))
        _write_drafts(cfg.data_dir, entry.id, drafts)
        # The first portrait of an entry with no picture is its picture, when it was
        # drawn from the words the entry has (not from text the user did not save).
        if (item.promote and not item.variant and not entry.pictures
                and item.made_from == words_hash(entry, None)):
            pic = elements_mod.copy_picture(cfg.data_dir, entry, gen.images[0], view="anchor",
                                        from_generation=gen.id)
            entry.pictures = [pic]
            if gen.model in srv.image_packages():
                entry.made_with = gen.model
            elements_mod.touch(entry)
            elements_mod.save(cfg.data_dir, entry)


def _keep_voice(item: Item, gen: gen_mod.Generation, drafts: dict[str, Any]) -> None:
    """Add a voice to the ones the page offers, oldest first. None leaves here: the user
    may have just chosen it on the page (see `prune_voices`)."""
    voices = drafts.setdefault("voices", [])
    drafts["voices_made"] = int(drafts.get("voices_made", 0)) + 1
    voices.append({"generation_id": gen.id, "n": drafts["voices_made"],
                   "about": item.voice.get("about", ""), "choices": item.voice.get("choices")})


def _set_pending(item: Item, gen_id: str | None) -> None:
    """Note (or forget) a portrait or a voice being made, so a restart collects it."""
    if item.kind not in (PORTRAIT, VOICE):
        return
    data_dir = _cfg().data_dir
    with elements_mod.lock():
        drafts = candidates(data_dir, item.entry_id)
        pending = [p for p in drafts.get("pending", []) if p.get("id") != item.id
                   and p.get("generation_id") not in (gen_id, item.gen_id)]
        if gen_id:
            pending.append({"id": item.id, "generation_id": gen_id, "variant": item.variant,
                            "made_from": item.made_from, "promote": item.promote,
                            **({"kind": VOICE, "voice": item.voice}
                               if item.kind == VOICE else {})})
        if pending != drafts.get("pending", []):
            drafts["pending"] = pending
            _write_drafts(data_dir, item.entry_id, drafts)


def _failed(item: Item, error: str, code: str | None = None) -> None:
    with _lock:
        if item.kind in (TRY, LINE):
            for t in _shown(item):
                if t["id"] == item.id:
                    t.update(status="failed", error=error, **({"code": code} if code else {}))
        elif item.kind == VOICE:
            _voice_errors[item.entry_id] = (error, code)
        else:
            _errors[item.entry_id] = error
            if code:
                _error_codes[item.entry_id] = code
            else:
                _error_codes.pop(item.entry_id, None)
    if item.kind in (PORTRAIT, VOICE):
        logger.warning("%s of %s failed: %s", item.kind, item.entry_id, error)
