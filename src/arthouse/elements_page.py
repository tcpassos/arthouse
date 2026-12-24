"""The Elements page: where the user creates and edits the characters, places, things
and styles that pictures and scenes come back to (arthouse.elements keeps them).

`elements_studio` opens the page in the chat, on one entry or on a new one the
assistant filled in. The page reads every entry through a resource (a chat program
asks the user before each tool a page calls, never before a read) and calls
`elements_page` only when the user saves, takes an entry out or puts it back. Nothing
the user types is kept before Save.

A save names the version of the entry the page read: a field someone else (the chat)
changed since is refused with what it is now, so the page can ask which to keep;
fields nobody else changed go through. Renaming writes the new name in every scene
that mentions the old one, and the clips made from those blocks stay current.

Imported at the end of `server`, after `elements_server`.
"""
from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import secrets
import time
from pathlib import Path
from typing import Any

import mcp_media
from mcp.server.mcpserver import Context
from mcp.types import CallToolResult, TextContent
from PIL import Image as PILImage
from pydantic import ValidationError

from arthouse import elements as elements_mod
from arthouse import (
    elements_server,
    images,
    imports,
    modelpkg,
    profiles,
    scene_server,
    scenes,
    voices,
)
from arthouse import elements_work as work
from arthouse import server as srv
from arthouse.elements import ElementError, Entry
from arthouse.render import generate as gen_mod
from arthouse.render import workflow as workflow_mod
from arthouse.scenes import Scene, SceneError

logger = logging.getLogger(__name__)
mcp = srv.mcp

PAGE_URI = "ui://arthouse/elements"
VIEW_URI = "arthouse://elements/view"
MODELS_URI = "arthouse://elements/models"
UPLOAD_URI = "arthouse://elements/upload"
VOICE_UPLOAD_URI = "arthouse://elements/upload-voice"
AUDIO_URI = "arthouse://elements/audio/{generation_id}"
#: Start of the name a file the page sends is taken under (see server._take_upload).
UPLOAD_PREFIX = "elements-"
VOICE_PREFIX = "elements-voice-"
#: How many of the latest images the page offers to take a picture from.
RECENT_MAX = 24
#: The fields of an entry a save may change, as `field_versions` names them.
FIELDS = ("name", "kind", "traits", "look", "portrait_model", "loras", "models",
          "voice")
#: Seconds the list of models and LoRAs is kept before ComfyUI is asked again.
MODELS_TTL = 60.0
#: The most characters of a line said to test a voice.
LINE_MAX = 200
#: The smallest side of a cut, in pixels.
CROP_MIN = 64


def _cfg():
    return srv.settings()


def _told(payload: dict[str, Any], *, error: bool = False, page: bool = False) -> CallToolResult:
    text = json.dumps(payload, ensure_ascii=False, indent=1)
    meta = {"arthouse/elements": {"resource": VIEW_URI}} if page else None
    structured = {k: payload[k] for k in ("open", "draft") if k in payload} if page else None
    return CallToolResult(is_error=error, content=[TextContent(type="text", text=text)],
                          structured_content=structured, meta=meta)


class _Refused(ElementError):
    """A save the page should explain in its own words: `code` says which."""

    def __init__(self, message: str, code: str, **more: Any) -> None:
        super().__init__(message)
        self.code = code
        self.more = more


# --- what the page shows ------------------------------------------------------------------

_thumbs: dict[tuple[str, float], str] = {}


def _data_thumb(path: Path, side: int = 320) -> str | None:
    """A small JPEG of a file arthouse cannot link to, as a data URL (kept per file)."""
    try:
        key = (str(path), path.stat().st_mtime, side)
    except OSError:
        return None
    if key not in _thumbs:
        try:
            with PILImage.open(path) as img:
                img = img.convert("RGB")
                img.thumbnail((side, side))
                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=82)
        except (OSError, ValueError):
            return None
        if len(_thumbs) > 256:
            _thumbs.clear()
        _thumbs[key] = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    return _thumbs[key]


def _photo(data_dir: Path, entry: Entry, pic: elements_mod.Picture | None) -> str | None:
    """Where the page loads a picture of the entry from: the image it was taken from,
    or its own copy when that image is gone."""
    if pic is None:
        return None
    gen = elements_server._gen(pic.from_generation)
    if gen is not None and gen.images and Path(gen.images[0]).is_file():
        url = srv._image_url(gen.images[0])
        if url:
            return url
    return _data_thumb(elements_mod.picture_path(data_dir, entry, pic))


def _in_use(all_scenes: list[Scene], entry: Entry) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """The scenes that use the entry, with the numbers of the blocks that name it; and
    how many start pictures in use were made from it, by variant ("" for none)."""
    used: list[dict[str, Any]] = []
    pictures: dict[str, int] = {}
    for s in all_scenes:
        blocks = []
        for i, b in enumerate(s.blocks, 1):
            texts = (b.prompt, b.start_plan or "")
            if any(elements_mod.fold(n) == elements_mod.fold(entry.name)
                   for t in texts for n, _, _ in elements_mod.mentions(t)):
                blocks.append(i)
            current = next((k for k in b.keyframes if k.generation_id == b.start), None)
            for u in current.used if current else []:
                if u.get("id") == entry.id:
                    key = u.get("variant") or ""
                    pictures[key] = pictures.get(key, 0) + 1
        if entry.id in s.elements or blocks:
            used.append({"id": s.id, "title": s.title, "blocks": blocks})
    return used, pictures


def _entry_view(data_dir: Path, entry: Entry, all_scenes: list[Scene]) -> dict[str, Any]:
    used, pictures = _in_use(all_scenes, entry)
    # Before what it makes is read: a voice that ends in between is not taken as failed.
    doing = _work_state(entry.id)
    return {
        "id": entry.id, "version": entry.version, "field_versions": entry.field_versions,
        "kind": entry.kind, "name": entry.name, "mention": elements_mod.mention(entry),
        "traits": entry.traits, "look": entry.look,
        "photo": _photo(data_dir, entry, elements_mod.anchor(entry)),
        "photo_gen": entry.pictures[0].from_generation if entry.pictures else None,
        "variants": [{"key": k, "name": elements_mod.shown_name(k, v), "look": v.look,
                      "photo": _photo(data_dir, entry, v.pictures[0]) if v.pictures else None,
                      "photo_gen": v.pictures[0].from_generation if v.pictures else None,
                      **({"angle": _angle_view(entry, v)} if v.angle is not None else {})}
                     for k, v in entry.variants.items()],
        "scenes": used, "pictures": pictures,
        "updated_at": entry.updated_at,
        "portrait_model": entry.portrait_model, "made_with": entry.made_with,
        "loras": [lo.model_dump() for lo in entry.loras],
        "models": dict(entry.models),
        "candidates": _candidates(data_dir, entry),
        **(_voices_view(data_dir, entry) if entry.kind == "character" else {}),
        **({"fits": {k or "": elements_server.fits_aspects(entry, k)
                     for k in (None, *entry.variants)}} if entry.kind == "place" else {}),
        **doing,
    }


def _audio_view(gen: gen_mod.Generation | None) -> dict[str, Any]:
    """Where the page plays an audio from (no `url`: it reads `AUDIO_URI`), its length
    and its shape."""
    if gen is None or not gen.images:
        return {}
    return {"audio": gen.id, "url": srv._image_url(gen.images[0]),
            "seconds": gen.duration_seconds, "peaks": voices.shape_of(Path(gen.images[0]))}


def _voice_view(entry: Entry) -> dict[str, Any] | None:
    voice = entry.voice
    if voice is None:
        return None
    out = {"generation_id": voice.from_generation, "says": voice.says, "about": voice.about,
           "choices": voice.choices.model_dump() if voice.choices else None,
           "seconds": voice.seconds, "peaks": voice.peaks}
    try:
        gen = elements_server.voice_reference(entry)
        out |= {"audio": gen.id, "url": srv._image_url(gen.images[0])}
    except ElementError as exc:  # its file is gone: the page still shows there was one
        logger.warning("%s", exc)
    return out


def _voices_view(data_dir: Path, entry: Entry) -> dict[str, Any]:
    """The character's voice, and the ones made for the page to choose from."""
    made = []
    for one in work.candidates(data_dir, entry.id).get("voices", []):
        shown = _audio_view(elements_server._gen(one.get("generation_id")))
        if shown:
            made.append({**one, **shown})
    return {"voice": _voice_view(entry), "voices": made}


def _angle_view(entry: Entry, var: elements_mod.Variant) -> dict[str, Any]:
    """A view made from the main picture: its choices, and whether its picture came
    from a main picture the place has no more."""
    angle = var.angle
    assert angle is not None
    return {"turn": angle.turn, "height": angle.height, "distance": angle.distance,
            "part": angle.part, "made_here": bool(var.pictures and angle.made_from),
            "stale": bool(var.pictures and angle.made_from and entry.pictures
                          and entry.pictures[0].file != angle.made_from)}


#: Candidates are small tiles: read every few seconds, they are kept small when sent as data.
CANDIDATE_SIDE = 160


def _candidates(data_dir: Path, entry: Entry) -> list[dict[str, Any]]:
    out = []
    for c in work.candidates(data_dir, entry.id).get("portraits", []):
        gen = elements_server._gen(c.get("generation_id"))
        url = srv._image_url(gen.images[0]) if gen and gen.images else None
        if url or (gen and gen.images):
            out.append({"generation_id": gen.id, "variant": c.get("variant"),
                        "url": url or _data_thumb(Path(gen.images[0]), CANDIDATE_SIDE
                                                  * (2 if entry.kind == "place" else 1))})
    return out


def _work_state(entry_id: str) -> dict[str, Any]:
    out = work.state(entry_id)
    for t in out["tries"]:
        gen = elements_server._gen(t.get("generation_id"))
        if gen and gen.images:
            t["url"] = srv._image_url(gen.images[0]) or _data_thumb(Path(gen.images[0]))
    for t in out["lines"]:
        t.update(_audio_view(elements_server._gen(t.get("generation_id"))))
    return out


def _recent() -> list[dict[str, Any]]:
    out = []
    for gen_id in srv._recent_media("image")[:RECENT_MAX]:
        gen = elements_server._gen(gen_id)
        url = srv._image_url(gen.images[0]) if gen and gen.images else None
        if url:
            out.append({"generation_id": gen_id, "url": url, "size": [gen.width, gen.height]})
    return out


def view() -> dict[str, Any]:
    """Everything the page shows: each entry, and the images it can take a picture from."""
    data_dir = _cfg().data_dir
    work.collect_after_restart()
    all_scenes = scenes.recent(data_dir, limit=10_000)
    return {"entries": [_entry_view(data_dir, e, all_scenes) for e in elements_mod.entries(data_dir)],
            "recent": _recent(), "kinds": list(elements_mod.KINDS),
            "can_upload": srv._has_public_url()}


@mcp.resource(PAGE_URI, name="elements", title="Elements",
              description="A page where the user creates and edits characters, places, "
                          "things and styles.",
              mime_type=mcp_media.RESOURCE_MIME)
def elements_html() -> str:
    from arthouse import i18n
    return i18n.page("elements.html", "elements")


@mcp.resource(VIEW_URI, name="elements-view", title="Elements", mime_type="application/json",
              description="For the Elements page, not for the assistant: every entry as it is now.")
def elements_view() -> str:
    try:
        return json.dumps(view(), ensure_ascii=False)
    except (ElementError, SceneError, OSError) as exc:
        return json.dumps({"error": str(exc)})


_models: tuple[float, dict[str, Any]] | None = None


@mcp.resource(MODELS_URI, name="elements-models", title="Elements models",
              mime_type="application/json",
              description="For the Elements page, not for the assistant: the image models "
                          "a portrait can be made with, and their LoRAs.")
async def elements_models() -> str:
    global _models
    if _models is not None and time.monotonic() - _models[0] < MODELS_TTL:
        return json.dumps(_models[1], ensure_ascii=False)
    installed = await srv.available()
    out: dict[str, Any] = {"packages": [], "loras": {}}
    for name, pkg in srv.image_packages().items():
        if installed is not None and name not in installed:
            continue
        out["packages"].append({"name": name, "title": pkg.title or name,
                                "follows": "character" in pkg.controls,
                                "follows_place": "place" in modelpkg.follows(pkg),
                                "seconds": work.seconds(name),
                                **await _model_files(pkg)})
        if "lora" in pkg.library:
            try:
                listed = json.loads(await srv.list_library("lora", limit=200, package=name))
            except (TypeError, ValueError):
                listed = {}
            out["loras"][name] = listed.get("files", [])
    angles = srv.packages().get(work.ANGLES)
    if angles is not None:
        # Whether a place's view can be made from its main picture here, and what
        # installing that takes.
        try:
            info = await srv._object_info()
            ready: bool | None = not workflow_mod.missing(angles, work.ANGLE, info)
        except Exception:  # noqa: BLE001  ComfyUI not answering: the page asks again
            ready = None
        out["angles"] = {"ready": ready, "volume_gb": angles.requirements.volume_gb
                         if angles.requirements else None,
                         "seconds": work.seconds_of_angle()}
    speaks = srv.packages().get(elements_server.VOICES)
    if speaks is not None:
        # Whether a voice can be made here.
        try:
            info = await srv._object_info()
            can: bool | None = not any(
                workflow_mod.missing(speaks, name, info) for name in
                (elements_server.VOICE_DESIGN, elements_server.VOICE_SPEAK))
        except Exception:  # noqa: BLE001  ComfyUI not answering: the page asks again
            can = None
        out["voice"] = {"ready": can}
    if installed is not None:
        _models = (time.monotonic(), out)
    return json.dumps(out, ensure_ascii=False)


async def _model_files(pkg: Any) -> dict[str, Any]:
    """The model files a character of the package can be drawn with: the package's own
    first, each with the values kept for it (None: none kept yet, the page asks them),
    whether it keeps a place by its picture, and how long its last portrait took; and
    the values the page asks for a file with none, with the package's defaults."""
    param = srv.model_param(pkg)
    if not param:
        return {}
    try:
        listed = json.loads(await srv.list_library("model", limit=200, package=pkg.name))
    except (TypeError, ValueError):
        listed = {}
    own = pkg.operation(gen_mod.OPERATION).params[param].default
    names = listed.get("files", [])
    if own in names or not names:  # not when it was deleted for another one
        names = [own, *[f for f in names if f != own]]
    follow = modelpkg.follows(pkg).get("place")
    data_dir = _cfg().model_state_dir

    def read() -> list[dict[str, Any]]:  # the weights' headers, off the event loop
        files = []
        for name in names[:60]:
            on = srv.file_controls(pkg, name)
            kept = (profiles.read(data_dir, pkg.name, name) or {}).get("params")
            files.append({"file": name, "title": elements_server._file_title(pkg, name),
                          "own": name == own,
                          "recipe": kept if kept is not None else (
                              {} if srv.has_recipe(pkg, name) else None),
                          "places": follow is not None and (on is None or follow.control in on),
                          "seconds": work.seconds(pkg.name, name)})
        return files

    files = await asyncio.to_thread(read)
    specs = srv._recipe_specs(pkg)
    asks = {k: {"default": specs[k].default, "min": specs[k].min, "max": specs[k].max,
                "type": specs[k].type} for k in ("steps", "cfg") if k in specs}
    return {"files": files, "asks": asks}


@mcp.resource(UPLOAD_URI, name="elements-upload", title="Elements upload",
              mime_type="application/json",
              description="For the Elements page, not for the assistant: where to send a "
                          "picture the user drops.")
def elements_upload() -> str:
    return _upload_url(UPLOAD_PREFIX)


@mcp.resource(VOICE_UPLOAD_URI, name="elements-upload-voice", title="Elements voice upload",
              mime_type="application/json",
              description="For the Elements page, not for the assistant: where to send a "
                          "recording the user gives as a voice.")
def elements_upload_voice() -> str:
    return _upload_url(VOICE_PREFIX)


@mcp.resource(AUDIO_URI, name="elements-audio", title="Elements audio",
              mime_type="application/json",
              description="For the Elements page, not for the assistant: an audio whole, "
                          "where arthouse has no address to play it from.")
def elements_audio(generation_id: str) -> str:
    return json.dumps(_audio_whole(generation_id))


def _audio_whole(gen_id: str | None) -> dict[str, Any]:
    gen = elements_server._gen(gen_id)
    if gen is None or not gen.images or workflow_mod.kind_of(gen) != "audio":
        return {"error": "no such audio"}
    url = srv._full_audio(Path(gen.images[0]))
    return {"url": url} if url else {"error": "the audio cannot be sent"}


def _upload_url(prefix: str) -> str:
    cfg = _cfg()
    if not srv._has_public_url():
        return json.dumps({"error": "this arthouse has no public address to send files to"})
    name = f"{prefix}{secrets.token_hex(6)}.bin"
    return json.dumps({"url": f"{cfg.public_url}{images.PREFIX}{name}?key={srv.uploads.open(name)}"})


def take_upload(name: str, data: bytes) -> dict[str, Any]:
    """Keep a file the user dropped on the page, a picture or a voice, as a finished
    generation."""
    if name.startswith(VOICE_PREFIX):
        out = _recording(data)
        srv.uploads.close(name)
        return out
    cfg = _cfg()
    if len(data) > imports.MAX_BYTES:
        raise images.UploadRefused(f"a picture up to {imports.MAX_BYTES // 2**20} MB")
    try:
        gen = srv._save_import(cfg, "", imports.prepared(data, srv.IMPORT_AREA),
                               gen_mod.new_generation_id())
    except (imports.ImportFailed, OSError) as exc:
        raise images.UploadRefused(str(exc)) from exc
    srv.uploads.close(name)
    return {"generation_id": gen.id, "url": srv._image_url(gen.images[0]),
            "size": [gen.width, gen.height]}


def _recording(data: bytes) -> dict[str, Any]:
    """Keep a recording the user gave, for the page to play before it is a voice. One
    that cannot be a voice is answered with a `code`, for the page to say why."""
    try:
        gen = srv.save_audio(_cfg(), voices.read(data), says=None,
                             operation=elements_server.VOICE_REF)
    except voices.VoiceError as exc:
        return {"error": str(exc), "code": f"voice_{exc.code}", "seconds": exc.seconds}
    except OSError as exc:
        return {"error": f"the recording could not be kept: {exc}"}
    return {"generation_id": gen.id, **_audio_view(gen)}


# --- the tools ----------------------------------------------------------------------------

_STUDIO_DOC = """Open the Elements page in the chat, where the user creates and edits their
characters, places, things and styles by hand: name, words, outfits (variants) and picture.
Use it when the user wants to see or edit them themselves, or to make a new one with
the page (give what you know: name, kind, traits, look; the page shows it as a draft the
user saves). Nothing is kept until the user presses Save on the page; read the result
with `elements` afterwards. To change an entry yourself, use `elements`."""


@mcp.tool(meta={"ui": {"resourceUri": PAGE_URI}, "ui/resourceUri": PAGE_URI},
          description=_STUDIO_DOC, structured_output=False)
def elements_studio(name: str | None = None, kind: str | None = None,
                    traits: str | None = None, look: str | None = None,
                    ctx: Context | None = None) -> CallToolResult:
    cfg = _cfg()
    out: dict[str, Any] = {"status": "open"}
    try:
        if kind is not None and kind not in elements_mod.KINDS:
            raise ElementError(f"kind is one of: {', '.join(elements_mod.KINDS)}")
        found = elements_mod.find(cfg.data_dir, name) if name else None
        if found is not None:
            out["open"] = found.id
            out["entry"] = elements_mod.summary(found)
        elif name or traits or look:
            draft = {"name": elements_mod.check_name(name) if name else "",
                     "kind": kind or "character",
                     "traits": (traits or "").strip()[:elements_mod.TEXT_MAX],
                     "look": (look or "").strip()[:elements_mod.TEXT_MAX]}
            out["draft"] = draft
    except ElementError as exc:
        return _told({"status": "error", "error": str(exc)}, error=True)
    if srv._offers_pages(ctx):
        out["next"] = ("The Elements page is on screen. Say so in one sentence: the user "
                       "edits there and saves with its button; nothing is kept before that."
                       + srv._unless_seen(ctx, srv.ELEMENTS, "use the `elements` tool to add or change "
                                               "the entry with them instead."))
    else:
        out["next"] = ("This chat shows no pages. Use the `elements` tool to add or change "
                       "the entry with the user instead.")
    return _told(out, page=True)


@mcp.tool(meta={"ui": {"visibility": ["app"]}}, structured_output=False)
async def elements_page(action: str, id: str | None = None, seen: int | None = None,
                        fields: dict[str, Any] | None = None,
                        variants: dict[str, Any] | None = None,
                        picture: dict[str, Any] | None = None,
                        keep_mine: list[str] | None = None,
                        removed: str | None = None,
                        scene_ids: list[str] | None = None,
                        portraits: int = 0, variant: str | None = None,
                        text: str | None = None, draft: dict[str, Any] | None = None,
                        generation_id: str | None = None, try_id: int | None = None,
                        keep: bool = False,
                        angle: dict[str, Any] | None = None,
                        voice: dict[str, Any] | None = None, what: str = "portrait",
                        data: str | None = None,
                        ctx: Context | None = None) -> CallToolResult:
    """For the Elements page, not for the assistant. `save` creates (no `id`) or changes
    an entry: `fields` among name, kind, traits, look, voice ({generation_id, says?} or
    null); `variants` by key, each
    {name?, look?, picture?} or null to delete it; `picture` {generation_id, rect?}
    with rect [x, y, w, h] as fractions of the image. `seen` is the entry's version the
    page read; `keep_mine` the fields to save over a change made since. `remove` takes
    the entry out of every scene and aside; `restore` puts back what `removed` names,
    in `scene_ids`. `view` is what the view resource gives, for a chat program that
    lets the page call tools but not read resources.

    Pictures: `portrait` makes `portraits` (1 or 2) busts of the entry or its `variant`,
    from the words in `draft` ({traits, look, variant_look}) and following the image
    `generation_id` (or the part of one: `picture` {generation_id, rect}) when given; `try` makes one picture of `text` with the entry;
    `cancel` stops one kind of the entry's work (`what`: portrait, try, voice, line); `drop_try` takes `try_id` off the list (with
    `keep`, the picture becomes one of the user's images); `forget` deletes the
    candidate portrait `generation_id`. A `save` with `portraits` asks for them too.
    `angle` makes two pictures of a place's view `variant` from its main picture: with
    `angle` {turn, height, distance, part} it creates the view, named `text`, and with
    none it makes the view again as it was made.

    A character's voice: `voice` makes one from `voice` {about, says, choices?} (keeping
    `generation_id`, the one the page's draft has); `line` says `text` in `voice`
    {generation_id, says?}; `recording` keeps a file of the user's (`data`, base64) to
    be a voice; `audio` gives the audio `generation_id` whole."""
    srv.page_ran(ctx, srv.ELEMENTS)
    data_dir = _cfg().data_dir
    try:
        if action == "save":
            if portraits and not 1 <= portraits <= 2:
                raise ElementError("portraits is 1 or 2")
            if portraits and (fields or {}).get("kind", None if id else "character") \
                    not in (None, "character", "place"):
                raise ElementError("portraits are for characters and places")
            fields = dict(fields or {})
            if "models" in fields:
                before = elements_mod.load(data_dir, elements_mod.safe_id(id)) if id else None
                if (fields.get("kind") or (before.kind if before else "character")) != "character":
                    raise ElementError("only a character has a model file of its own")
                fields["models"] = await _models_in(fields["models"],
                                                    before.models if before else {})
            out = _save(data_dir, id, seen, fields, variants or {}, picture,
                        set(keep_mine or []))
            if portraits:
                # Saved already: a portrait that cannot be asked for now is a note.
                try:
                    _portraits(data_dir, out["id"], None, portraits, {}, None)
                except (work.WorkRefused, _Refused, ElementError) as exc:
                    out["portrait_error"] = getattr(exc, "code", None) or str(exc)
                out["entry"] = _entry_view(data_dir, elements_mod.load(data_dir, out["id"]),
                                           scenes.recent(data_dir, limit=10_000))
            return _told(out)
        if action in ("portrait", "try", "cancel", "drop_try", "forget"):
            return _told(await _pictures(data_dir, action, elements_mod.safe_id(id), portraits,
                                         variant, text, draft or {},
                                         picture or generation_id, try_id, keep, what))
        if action in ("voice", "line"):
            return _told(_say(data_dir, action, elements_mod.safe_id(id), voice, text,
                              generation_id))
        if action == "recording":
            try:
                sound = base64.b64decode(data or "", validate=True)
            except ValueError:
                raise ElementError("data is the file in base64") from None
            return _told(await asyncio.to_thread(_recording, sound))
        if action == "audio":
            return _told(_audio_whole(generation_id))
        if action == "angle":
            return _told(_angle(data_dir, elements_mod.safe_id(id), variant, text, angle))
        if action == "view":
            return _told(view())
        if action == "remove":
            return _told(_remove(data_dir, elements_mod.safe_id(id)))
        if action == "restore":
            return _told(_restore(data_dir, removed or "", scene_ids or []))
        raise ElementError("action is view, save, remove, restore, portrait, angle, try, "
                           "cancel, drop_try, forget, voice, line, recording or audio")
    except work.WorkRefused as exc:
        return _told({"status": "error", "error": str(exc), "code": exc.code}, error=True)
    except _Refused as exc:
        return _told({"status": "error", "error": str(exc), "code": exc.code, **exc.more},
                     error=True)
    except voices.VoiceError as exc:
        return _told({"status": "error", "error": str(exc), "code": f"voice_{exc.code}",
                      "seconds": exc.seconds}, error=True)
    except (ElementError, SceneError, OSError) as exc:
        return _told({"status": "error", "error": str(exc)}, error=True)


# --- saving -------------------------------------------------------------------------------

def _text(value: Any, field: str) -> str:
    if not isinstance(value, str):
        raise ElementError(f"{field} is a text")
    value = value.strip()
    if len(value) > elements_mod.TEXT_MAX:
        raise _Refused(f"{field} takes up to {elements_mod.TEXT_MAX} characters", "too_long",
                       field=field)
    return value


def _picture_in(value: Any) -> tuple[gen_mod.Generation, Any]:
    """The image a picture is taken from and the part of it, checked before anything
    is written."""
    if not isinstance(value, dict) or not isinstance(value.get("generation_id"), str):
        raise ElementError("picture is {generation_id, rect?}")
    gen = elements_server._picture_from(value["generation_id"])
    rect = value.get("rect")
    if rect is not None:
        try:
            x, y, w, h = (float(v) for v in rect)
        except (TypeError, ValueError):
            raise ElementError("rect is [x, y, w, h], fractions of the image") from None
        if not (0 <= x < 1 and 0 <= y < 1 and 0 < w <= 1 and 0 < h <= 1):
            raise ElementError("rect is [x, y, w, h], fractions of the image")
        rect = (x, y, w, h)
    return gen, rect


def _cut(gen: gen_mod.Generation, rect: tuple[float, float, float, float] | None
         ) -> gen_mod.Generation:
    """The image to keep as a picture: the generation itself, or the part `rect` marks
    of it, kept as an image of its own (not offered among the user's recent ones)."""
    if rect is None:
        return gen
    x, y, w, h = rect
    try:
        with PILImage.open(gen.images[0]) as img:
            img = img.convert("RGB")
            box = (round(x * img.width), round(y * img.height),
                   min(img.width, round((x + w) * img.width)),
                   min(img.height, round((y + h) * img.height)))
            if box[2] - box[0] < CROP_MIN or box[3] - box[1] < CROP_MIN:
                raise _Refused("the part marked is too small", "cut_too_small")
            if box == (0, 0, img.width, img.height):
                return gen
            part = img.crop(box)
    except OSError as exc:
        raise ElementError(f"the image could not be read: {exc}") from None
    model = gen.model if gen.model in srv.image_packages() else ""
    cut = srv._save_import(_cfg(), model, part, gen_mod.new_generation_id())
    cut.operation = elements_server.CAST_REF
    gen_mod.save_generation(_cfg().generations_dir, cut)
    return cut


def _conflict(entry: Entry, seen: int | None, field: str, keep_mine: set[str]) -> bool:
    """Whether someone else changed `field` after the version the page read."""
    return (seen is not None and field not in keep_mine
            and entry.field_versions.get(field, 0) > seen)


def _drop_tags(entry: Entry, field: str) -> None:
    for kept in entry.tags.values():
        if kept.pop(field, None):
            entry.tags_stale = True


def _mentions_of(all_scenes: list[Scene], entry: Entry, variant: str | None = None
                 ) -> list[str]:
    """The scenes whose blocks name the entry (with that variant, when given)."""
    out = []
    for s in all_scenes:
        if any(elements_mod.fold(n) == elements_mod.fold(entry.name) and (variant is None or v == variant)
               for b in s.blocks for t in (b.prompt, b.start_plan or "")
               for n, v, _ in elements_mod.mentions(t)):
            out.append(s.title or s.id)
    return out


def _save(data_dir: Path, entry_id: str | None, seen: int | None, fields: dict[str, Any],
          variants: dict[str, Any], picture: dict[str, Any] | None,
          keep_mine: set[str]) -> dict[str, Any]:
    if set(fields) - set(FIELDS):
        raise ElementError(f"fields are {', '.join(FIELDS)}")
    with elements_mod.lock(), scenes.lock():
        everyone = elements_mod.entries(data_dir)
        if entry_id:
            entry = elements_mod.load(data_dir, elements_mod.safe_id(entry_id))
        else:
            name = elements_mod.check_name(fields.get("name"))
            entry = Entry(id=elements_mod.new_id(name), name=name)
            seen = None
        old_name = entry.name
        had = elements_mod.same_variant_names(entry)  # older clashes block nothing else
        conflicts: list[dict[str, Any]] = []
        wanted: dict[str, Any] = {}
        sound: bytes | None = None
        for field, value in fields.items():
            if field == "name":
                value = elements_mod.check_name(value)
                other = elements_mod.find(data_dir, value, among=everyone)
                if other is not None and other.id != entry.id:
                    raise _Refused(f"{other.name} is in the elements already", "name_taken")
            elif field == "kind":
                if value not in elements_mod.KINDS:
                    raise ElementError(f"kind is one of: {', '.join(elements_mod.KINDS)}")
            elif field == "portrait_model":
                if value is not None and value not in srv.image_packages():
                    raise ElementError(f"'{value}' makes no images")
            elif field == "loras":
                value = _loras_in(value)
            elif field == "models":
                if not isinstance(value, dict):
                    raise ElementError("models is {package: file}")
            elif field == "voice":
                if value is not None and fields.get("kind", entry.kind) != "character":
                    raise ElementError("only a character has a voice")
                value, sound = _voice_in(data_dir, entry, value)
            else:
                value = _text(value, field)
            now = getattr(entry, field)
            if value == now:
                continue
            if _conflict(entry, seen, field, keep_mine):
                conflicts.append({"field": field, "now": [lo.model_dump() for lo in now]
                                  if field == "loras" else dict(now) if field == "models"
                                  else _voice_view(entry) if field == "voice"
                                  else now})
            wanted[field] = value
        changes: dict[str, dict[str, Any] | None] = {}
        for given, change in variants.items():
            key = elements_mod.check_variant(given)
            if key in changes:
                raise ElementError(f"two variants are '{key}'")
            if change is not None and not isinstance(change, dict):
                raise ElementError("a variant is {name?, look?, picture?, new?} or null")
            var = entry.variants.get(key)
            if change is not None and change.get("new"):
                if var is not None:
                    raise _Refused(f"{entry.name} has the variant '{key}' already",
                                   "variant_taken", variant=key)
            elif (var is None and change is None) or _unchanged(var, key, change):
                continue
            elif _conflict(entry, seen, f"variant:{key}", keep_mine):
                conflicts.append({"field": f"variant:{key}", "now": None if var is None else
                                  {"name": var.name or key, "look": var.look}})
            changes[key] = change
        if conflicts:
            raise _Refused("changed in the chat since the page read it", "conflict",
                           conflicts=conflicts,
                           entry=_entry_view(data_dir, entry,
                                             scenes.recent(data_dir, limit=10_000)))
        all_scenes = scenes.recent(data_dir, limit=10_000)
        # Everything is checked, and the images read, before a file is written.
        pending: list[tuple[str | None, gen_mod.Generation, Any]] = []
        if picture is not None:
            pending.append((None, *_picture_in(picture)))
        for field, value in wanted.items():
            setattr(entry, field, value)
            if field in ("traits", "look"):
                _drop_tags(entry, field)
        for key, change in changes.items():
            pic = _change_variant(entry, key, change, all_scenes, data_dir)
            if pic is not None:
                pending.append((key, *_picture_in(pic)))
        if new := elements_mod.same_variant_names(entry) - had:
            key = max(next(iter(new)))
            raise _Refused(f"two variants would be called "
                           f"{elements_mod.shown_name(key, entry.variants[key])}",
                           "variant_name_taken", variant=key)
        rewrites = [] if entry.name == old_name else [
            r for s in all_scenes
            if (r := _renamed_scene(scenes.load(data_dir, s.id), old_name, entry)) is not None]
        written: list[Path] = []
        if sound is not None and entry.voice is not None:
            entry.voice.file = elements_mod.keep_voice(data_dir, entry, sound)
            written.append(elements_mod.voice_path(data_dir, entry, entry.voice))
        # A recipe's cover is replaced by a cover; a picture the style follows, by one too.
        covered = entry.kind == "style" and entry.recipe is not None and (
            not entry.pictures or entry.pictures[0].view == elements_mod.COVER)
        main = elements_mod.COVER if covered else "anchor"
        try:
            for key, gen, rect in pending:
                source = _cut(gen, rect)
                pic = elements_mod.copy_picture(data_dir, entry, source.images[0],
                                            view=main if key is None else f"{key}-anchor",
                                            from_generation=source.id)
                written.append(elements_mod.picture_path(data_dir, entry, pic))
                if key is None:
                    entry.pictures = [pic, *entry.pictures[1:]]
                    if gen.model in srv.image_packages():
                        entry.made_with = gen.model
                else:
                    var = entry.variants[key]
                    var.pictures = [pic, *var.pictures[1:]]
                    if var.angle is not None:
                        # From the main picture it was made from, if it was made here.
                        var.angle.made_from = next(
                            (c.get("made_from", "") for c in work.candidates(
                                data_dir, entry.id).get("portraits", [])
                             if c.get("generation_id") == gen.id and c.get("variant") == key),
                            "")
            if entry_id:
                elements_mod.touch(entry)
            elements_mod.save(data_dir, entry)
        except BaseException:
            for path in written:
                path.unlink(missing_ok=True)
            raise
        for s in rewrites:
            scenes.save(data_dir, s)
        out: dict[str, Any] = {"status": "done", "id": entry.id,
                               "entry": _entry_view(data_dir, entry,
                                                    scenes.recent(data_dir, limit=10_000))}
    if rewrites:
        out["renamed_in"] = [s.id for s in rewrites]
    return out


async def _models_in(value: Any, now: dict[str, str]) -> dict[str, str]:
    """The model files of a save, {package: file}, from the page's {package: file, or
    {file, params} with the values a file with none kept needs, or null}. Each file
    that changed (`now`: the entry's) is checked against ComfyUI, and its values kept,
    before anything is saved."""
    if not isinstance(value, dict) or len(value) > 8:
        raise ElementError("models is {package: file}")
    out: dict[str, str] = {}
    for package, given in value.items():
        if isinstance(given, str) and given and now.get(package) == given:
            out[package] = given  # unchanged: not asked about again
            continue
        if given is None or given == "":
            continue
        pkg = srv.image_packages().get(package)
        if pkg is None:
            raise ElementError(f"'{package}' makes no images")
        file, params = (given, None) if isinstance(given, str) else (
            given.get("file"), given.get("params")) if isinstance(given, dict) else (None, None)
        if not isinstance(file, str) or not file.strip():
            raise ElementError("a model is {file, params?}")
        file = file.strip()
        try:
            await asyncio.to_thread(elements_server.check_model_file, pkg, file)
        except ElementError as exc:
            raise _Refused(str(exc), "model_file") from None
        why = await srv.model_fits(pkg, file)
        if why:
            raise _Refused(why, "model_file")
        if isinstance(params, dict) and params:
            try:
                srv.keep_recipe(pkg, file, params)
            except ValueError as exc:
                raise _Refused(str(exc), "model_recipe") from None
        elif not srv.has_recipe(pkg, file):
            raise _Refused(f"say the steps and cfg '{file}' needs", "model_recipe", file=file)
        out[package] = file
    return out


def _loras_in(value: Any) -> list[elements_mod.Lora]:
    if not isinstance(value, list) or len(value) > 8:
        raise ElementError("loras is a list of up to 8 {package, name, strength}")
    out = []
    for lo in value:
        if not isinstance(lo, dict) or lo.get("package") not in srv.image_packages() \
                or not isinstance(lo.get("name"), str) or not lo["name"].strip():
            raise ElementError("a LoRA is {package, name, strength}, for an image model")
        try:
            strength = float(lo.get("strength", 1.0))
        except (TypeError, ValueError):
            raise ElementError("a LoRA's strength is a number") from None
        if not 0 < strength <= 2:
            raise ElementError("a LoRA's strength is above 0, up to 2")
        out.append(elements_mod.Lora(package=lo["package"], name=lo["name"].strip(),
                                 strength=round(strength, 2),
                                 trigger=str(lo.get("trigger") or "")[:200]))
    return out


# --- the voice ------------------------------------------------------------------------

def _voice_in(data_dir: Path, entry: Entry, value: Any
              ) -> tuple[elements_mod.Voice | None, bytes | None]:
    """The voice a save asks for, and its sound when it is another one: the entry's own
    comes back as it is, with other words when the user corrected them."""
    if value is None:
        return None, None
    gen_id, says = _voice_asked(value)
    now = entry.voice
    if now is not None and now.from_generation == gen_id:
        return now.model_copy(update={"says": says} if says else {}), None
    made = next((v for v in work.candidates(data_dir, entry.id).get("voices", [])
                 if v.get("generation_id") == gen_id), {})
    return elements_server.voice_from(gen_id, says=says, choices=_choices(made.get("choices")))


def _voice_asked(value: Any) -> tuple[str, str | None]:
    if not isinstance(value, dict) or not isinstance(value.get("generation_id"), str):
        raise ElementError("voice is {generation_id, says?} or null")
    says = " ".join(str(value.get("says") or "").split())
    if len(says) > elements_mod.TEXT_MAX:
        raise _Refused(f"what a voice says has up to {elements_mod.TEXT_MAX} characters",
                       "too_long", field="voice")
    return value["generation_id"], says or None


def _choices(value: Any) -> elements_mod.VoiceChoices | None:
    if not value:
        return None
    try:
        return elements_mod.VoiceChoices.model_validate(value)
    except ValidationError:  # a page of another version: the words are what counts
        return None


def _say(data_dir: Path, action: str, entry_id: str, voice: dict[str, Any] | None,
         text: str | None, keep: str | None) -> dict[str, Any]:
    """Ask for a new voice, or for a line said in the one the page shows."""
    entry = elements_mod.load(data_dir, entry_id)
    if entry.kind != "character":
        raise ElementError("only a character has a voice")
    if action == "voice":
        given = voice or {}
        about, says = _text(given.get("about"), "about"), _text(given.get("says"), "says")
        if not about or not says:
            raise ElementError("voice is {about, says, choices?}")
        choices = _choices(given.get("choices"))
        work.prune_voices(data_dir, entry.id, keep)
        item = work.Item(kind=work.VOICE, entry_id=entry.id, voice={
            "about": about, "says": says, "choices": choices.model_dump() if choices else None})
    else:
        words = " ".join(str(text or "").split())
        if not words:
            raise ElementError("say the line (`text`)")
        if len(words) > LINE_MAX:
            raise ElementError(f"a test line takes up to {LINE_MAX} characters")
        gen_id, says = _voice_asked(voice)
        if says:
            _note_words(gen_id, says)
        item = work.Item(kind=work.LINE, entry_id=entry.id, text=words,
                         voice={"generation_id": gen_id, "says": says})
    work.ask([item])
    return {"status": "done", "id": entry.id,
            "entry": _entry_view(data_dir, entry, scenes.recent(data_dir, limit=10_000))}


def _note_words(gen_id: str, says: str) -> None:
    """Keep what a recording given on the page says, before it is a saved voice."""
    gen = elements_server._gen(gen_id)
    if gen is not None and gen.operation == elements_server.VOICE_REF and gen.transcript != says:
        gen.transcript = says
        gen_mod.save_generation(_cfg().generations_dir, gen)


# --- pictures -----------------------------------------------------------------------------

def _portraits(data_dir: Path, entry_id: str, variant: str | None, count: int,
               draft: dict[str, Any], picture: str | dict[str, Any] | None) -> None:
    entry = elements_mod.load(data_dir, entry_id)
    if entry.kind not in ("character", "place"):
        raise ElementError("portraits are for characters and places")
    if entry.kind == "place" and variant is not None:
        # Words alone would draw another place: a view gets its picture from an image.
        raise _Refused("a view of a place takes its picture from an image",
                       "view_from_an_image")
    asked = (draft or {}).get("traits")
    if entry.kind == "place" and not (asked if isinstance(asked, str) else entry.traits).strip():
        raise _Refused("say what the place is like to make its picture", "needs_words")
    if not 1 <= count <= 2:
        raise ElementError("portraits is 1 or 2")
    _image_model_or_refuse()
    if variant is not None:
        variant = elements_mod.check_variant(variant)
        if variant not in entry.variants:
            raise _Refused("save the look before making its portrait", "variant_unsaved")
    if isinstance(picture, dict):  # the part of an image the user marked
        picture = _cut(*_picture_in(picture)).id
    elif picture is not None:
        picture = elements_server._picture_from(picture).id
    shown = work.with_draft(entry, draft, variant)
    made_from = work.words_hash(shown, variant)
    work.ask([work.Item(kind=work.PORTRAIT, entry_id=entry.id, variant=variant, draft=draft,
                        picture=picture, promote=True, made_from=made_from)
              for _ in range(count)])


def _angle(data_dir: Path, entry_id: str, variant: str | None, name: str | None,
           angle: dict[str, Any] | None) -> dict[str, Any]:
    """Two pictures of a place's view from its main picture: a new view, made with the
    choices in `angle`, or one made that way before, made again."""
    if not variant:
        raise ElementError("give the view's key in `variant`")
    key = elements_mod.check_variant(variant)
    if key.endswith("-"):  # a mention would never reach it
        raise ElementError("a view's key ends with a letter or a digit")
    with elements_mod.lock():
        entry = elements_mod.load(data_dir, entry_id)
        if entry.kind != "place":
            raise ElementError("only a place has views made from its picture")
        if not entry.pictures:
            raise _Refused("the place needs its main picture first", "no_main_picture")
        if angle is None:
            var = entry.variants.get(key)
            if var is None or var.angle is None:
                raise ElementError(f"'{key}' is not a view made from the main picture")
            made = var.angle
        else:
            if key in entry.variants:
                raise _Refused(f"{entry.name} has the view '{key}' already", "variant_taken",
                               variant=key)
            if len(entry.variants) >= elements_mod.MAX_VARIANTS:
                raise _Refused(f"a place has up to {elements_mod.MAX_VARIANTS} views",
                               "too_many_variants")
            if set(angle) - {"turn", "height", "distance", "part"}:
                raise ElementError("angle is {turn?, height?, distance?, part?}")
            try:
                made = elements_mod.Angle.model_validate(
                    {**angle, "part": " ".join(str(angle.get("part") or "").split())})
            except ValidationError as exc:
                raise ElementError(f"angle: {exc.errors()[0]['msg']}") from None
            if not made.changes():
                raise _Refused("change at least one thing: the same picture would come back",
                               "angle_unchanged")
            shown = " ".join(str(name or "").split())
            if len(shown) > elements_mod.NAME_MAX:
                raise ElementError(f"a view's name has up to {elements_mod.NAME_MAX} characters")
            had = elements_mod.same_variant_names(entry)
            entry.variants[key] = elements_mod.Variant(
                name="" if shown in ("", key) else shown, look=made.part[:elements_mod.TEXT_MAX],
                angle=made)
            if elements_mod.same_variant_names(entry) - had:
                raise _Refused(f"two views would be called "
                               f"{elements_mod.shown_name(key, entry.variants[key])}",
                               "variant_name_taken", variant=key)
            elements_mod.touch(entry)
            elements_mod.save(data_dir, entry)
        main = entry.pictures[0].file
    try:
        work.ask([work.Item(kind=work.PORTRAIT, entry_id=entry.id, variant=key,
                            angle=made.model_dump(exclude={"made_from"}), made_from=main)
                  for _ in range(2)])
    except work.WorkRefused:
        if angle is not None:  # nothing will be made: the new view goes again
            with elements_mod.lock():
                entry = elements_mod.load(data_dir, entry.id)
                var = entry.variants.get(key)
                if var is not None and var.angle is not None and not var.pictures:
                    del entry.variants[key]
                    elements_mod.touch(entry)
                    elements_mod.save(data_dir, entry)
        raise
    entry = elements_mod.load(data_dir, entry.id)
    return {"status": "done", "id": entry.id, "variant": key,
            "entry": _entry_view(data_dir, entry, scenes.recent(data_dir, limit=10_000))}


def _image_model_or_refuse() -> None:
    """Refuse a picture at once when ComfyUI, last asked, had no image model."""
    if srv.last_available() == []:
        raise work.WorkRefused("no image model is installed here: install_package adds one "
                               "(get_guide lists them)", "no_image_model")


async def _pictures(data_dir: Path, action: str, entry_id: str, count: int,
                    variant: str | None, text: str | None, draft: dict[str, Any],
                    picture: str | dict[str, Any] | None, try_id: int | None,
                    keep: bool, what: str = "portrait") -> dict[str, Any]:
    generation_id = picture if isinstance(picture, str) else None
    if action == "portrait":
        _portraits(data_dir, entry_id, variant, count or 2, draft, picture)
    elif action == "try":
        _image_model_or_refuse()
        words = " ".join(str(text or "").split())
        if not words:
            raise ElementError("say what the picture shows (`text`)")
        if len(words) > 300:
            raise ElementError("a try takes up to 300 characters")
        entry = elements_mod.load(data_dir, entry_id)
        if variant is not None:
            variant = elements_mod.check_variant(variant)
            if variant not in entry.variants:
                variant = None if not draft.get("variant_look") else variant
        work.ask([work.Item(kind=work.TRY, entry_id=entry.id, variant=variant, text=words,
                            draft=draft)])
    elif action == "cancel":
        if what not in work.CANCELS:
            raise ElementError(f"what is one of: {', '.join(work.CANCELS)}")
        await work.cancel(entry_id, what)
    elif action == "drop_try":
        if try_id is None:
            raise ElementError("give try_id")
        kept = work.drop_try(entry_id, int(try_id), keep=keep)
        if keep and kept:
            return {"status": "done", "generation_id": kept,
                    **_work_state(entry_id)}
    elif action == "forget":
        if not generation_id:
            raise ElementError("give generation_id")
        work.forget_candidate(data_dir, entry_id, generation_id)
    entry = elements_mod.load(data_dir, entry_id)
    return {"status": "done", "id": entry.id,
            "entry": _entry_view(data_dir, entry, scenes.recent(data_dir, limit=10_000))}


def _unchanged(var: elements_mod.Variant | None, key: str, change: dict[str, Any] | None) -> bool:
    """A variant sent as it is: nothing to save, and nothing to ask about."""
    return (var is not None and change is not None and change.get("picture") is None
            and change.get("look", var.look) == var.look
            and change.get("name", var.name or key) == (var.name or key))


def _change_variant(entry: Entry, key: str, change: dict[str, Any] | None,
                    all_scenes: list[Scene], data_dir: Path) -> dict[str, Any] | None:
    """Change the variant's words (or delete it); its new picture, to take later."""
    var = entry.variants.get(key)
    if change is None:
        used = list(dict.fromkeys(elements_server._variant_in_use(data_dir, entry.id, key)
                                  + _mentions_of(all_scenes, entry, key)))
        if used:
            raise _Refused(f"{elements_mod.mention(entry, key)} is used in {', '.join(used)}",
                           "variant_in_use", variant=key, scenes=used[:5])
        del entry.variants[key]
        return None
    if set(change) - {"name", "look", "picture", "new"}:
        raise ElementError("a variant is {name?, look?, picture?, new?}")
    if var is None:
        if len(entry.variants) >= elements_mod.MAX_VARIANTS:
            raise _Refused(f"an entry has up to {elements_mod.MAX_VARIANTS} variants",
                           "too_many_variants")
        var = elements_mod.Variant()
        entry.variants[key] = var
    if "name" in change:
        name = " ".join(str(change["name"] or "").split())
        if len(name) > elements_mod.NAME_MAX:
            raise ElementError(f"a variant's name has up to {elements_mod.NAME_MAX} characters")
        var.name = "" if name == key else name
    if "look" in change:
        look = _text(change["look"], "look")
        if look != var.look:
            var.look = look
            if var.tags_look:
                var.tags_look = ""
                entry.tags_stale = True
    if not var.look and entry.kind != "place":
        raise _Refused("a variant needs its look", "variant_needs_look", variant=key)
    return change.get("picture")


# --- a new name in the scenes -------------------------------------------------------------

def _renamed_scene(scene: Scene, old: str, entry: Entry) -> Scene | None:
    """A copy of the scene with the new name written where the old one was mentioned,
    and the clips made before still current; None when it never names it."""
    copy = scene.model_copy(deep=True)
    touched = False
    for b in copy.blocks:
        prompt = elements_mod.renamed(b.prompt, old, entry)
        plan = elements_mod.renamed(b.start_plan, old, entry) if b.start_plan else b.start_plan
        if prompt != b.prompt or plan != b.start_plan:
            if len(prompt) > scenes.PROMPT_MAX or len(plan or "") > scenes.PROMPT_MAX:
                raise _Refused(f"the new name makes a block of {scene.title or scene.id} "
                               "too long", "name_too_long_for_scene")
            b.prompt, b.start_plan = prompt, plan
            touched = True
        for k in b.keyframes:
            text = elements_mod.renamed(k.text, old, entry)
            if text != k.text:
                k.text = text
                touched = True
    if not touched:
        return None
    _resign(scene, copy)
    scenes.bump(copy, by_user=False)
    return copy


def _resign(before: Scene, after: Scene) -> None:
    """Carry the takes of `before` over to `after`, whose texts say the same with
    another name: what a take was made from has not changed. Block by block, in order:
    a block that continues the one before is signed with that one's chosen take."""
    try:
        pkg = scene_server._pkg(before)
        media = scene_server._media_seconds(before)
        old = scenes.plans(before, pkg, media)
        old_key = scenes.result_key(before, old)
        for i, b in enumerate(after.blocks):
            new = scenes.plans(after, pkg, media)
            was, now = old[i]["sig"], new[i]["sig"]
            if was == now:
                continue
            for take in after.takes.get(b.id, []):
                if take.sig == was:
                    take.sig = now
            if after.running_sig.get(b.id) == was:
                after.running_sig[b.id] = now
        new_key = scenes.result_key(after, scenes.plans(after, pkg, media))
    except (SceneError, ValueError) as exc:
        logger.warning("scene %s not re-signed after a rename: %s", before.id, exc)
        return
    if after.result_key == old_key:
        after.result_key = new_key
    if after.join_error_key == old_key:
        after.join_error_key = new_key


# --- taking out and putting back ----------------------------------------------------------

def _remove(data_dir: Path, entry_id: str) -> dict[str, Any]:
    with elements_mod.lock(), scenes.lock():
        entry = elements_mod.load(data_dir, entry_id)
        all_scenes = scenes.recent(data_dir, limit=10_000)
        named = _mentions_of(all_scenes, entry)
        if named:
            # Its blocks would name no one: the user rewrites them first.
            raise _Refused(f"{elements_mod.mention(entry)} is written in {', '.join(named)}",
                           "mentioned", scenes=named[:5])
        token = elements_mod.move_out(data_dir, entry)
        taken: list[str] = []
        for s in all_scenes:
            scene = scenes.load(data_dir, s.id)
            if entry.id in scene.elements:
                scene.elements.remove(entry.id)
                scenes.bump(scene, by_user=False)
                scenes.save(data_dir, scene)
                taken.append(scene.id)
    return {"status": "done", "removed": token, "scene_ids": taken}


def _restore(data_dir: Path, removed: str, scene_ids: list[str]) -> dict[str, Any]:
    with elements_mod.lock(), scenes.lock():
        entry = elements_mod.restore(data_dir, removed)
        for sid in scene_ids[:200]:
            try:
                scene = scenes.load(data_dir, scenes.safe_id(sid))
            except SceneError:
                continue
            if entry.id not in scene.elements:
                scene.elements.append(entry.id)
                scenes.bump(scene, by_user=False)
                scenes.save(data_dir, scene)
    return {"status": "done", "id": entry.id,
            "entry": _entry_view(data_dir, entry, scenes.recent(data_dir, limit=10_000))}
