"""The elements' tools: `elements` keeps the user's characters, places, things and styles, and
`scene_keyframe` makes a scene block's start picture from the elements.

A keyframe is a `render` with what the elements says: each entry the text names adds its
words (arthouse.elements.describe) and its LoRAs, and the first character with a picture
is followed with the package's `character` control (a style with a picture, with
`style`, when the package takes it alongside). Places and things go in by their words:
no image package here follows a picture of them yet.

Imported at the end of `server`, after `scene_server`.
"""
from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import re
import shutil
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import Context
from PIL import Image as PILImage
from PIL import ImageOps

from arthouse import elements as elements_mod
from arthouse import modelpkg, recipes, scene_server, scenes, voices
from arthouse import server as srv
from arthouse.elements import ElementError, Entry
from arthouse.modelpkg import ModelPackage, References
from arthouse.render import control as control_mod
from arthouse.render import generate as gen_mod
from arthouse.render import library
from arthouse.render import workflow as workflow_mod
from arthouse.scenes import Scene, SceneError

logger = logging.getLogger(__name__)
mcp = srv.mcp

#: `operation` of the padded copy of a element's picture a keyframe follows (not listed).
CAST_REF = "cast_ref"
#: `operation` of the copy of a character's voice a workflow is sent, and of a recording
#: given on the Elements page (neither is listed).
VOICE_REF = "cast_voice_ref"
#: The package that makes voices and says lines in them, and its workflows.
VOICES, VOICE_DESIGN, VOICE_SPEAK = "voice", "design", "speak"
#: `view` of the `elements` tool that names the voice, to take it out.
VOICE_VIEW = "voice"
#: The most keyframes one call makes (about 20 s each on Anima).
KEYFRAMES_MAX = 4
#: The shapes a scene can have, as width / height.
ASPECTS = {"16:9": 16 / 9, "9:16": 9 / 16, "1:1": 1.0, "4:3": 4 / 3, "3:4": 3 / 4}
#: The control kinds that follow a element's picture, by the entry's kind.
#: The kinds of element that keep their picture on a model that says how
#: (`follows` in its model.yaml); an object goes by its words.
_PICTURED = ("character", "place", "style")
#: The order the controls are chosen in, when a picture can hold only some: the
#: character first, then the place, then the style.
_PRIORITY = {"character": 0, "place": 1, "style": 2}
#: How far apart the shapes of a place's picture and of the render may be (width over
#: height, either way round) before the picture is left out: the render crops it to
#: its own shape from the centre, and a wide room in a tall frame keeps a third of it.
_SHAPE_APART = 1.6
#: Why a place with a picture went by its words, by the note `_choose_controls` gives:
#: kept on the keyframe for the editor ("free framing" is the user's choice: no code).
_PLACE_WORDS = {"shape": "not the scene's shape", "control": "control is not installed",
                "model": "keeps a place by its words", "pair": "cannot add it to"}


def fits_aspects(entry: Entry, variant: str | None = None) -> list[str]:
    """The scene shapes a place's picture (or its view's) is near enough to be cropped
    to, by the rule the keyframes follow (`_SHAPE_APART`), against each shape's exact
    ratio: a model's size for it may differ a little (1344x768 is 1.75, not 1.78), so
    right at the limit the page and a keyframe can disagree."""
    pic = own_anchor(entry, variant)
    if pic is None:
        return []
    try:
        with PILImage.open(elements_mod.picture_path(_cfg().data_dir, entry, pic)) as img:
            ratio = img.width / img.height
    except (OSError, ZeroDivisionError):
        return list(ASPECTS)
    return [a for a, r in ASPECTS.items() if 1 / _SHAPE_APART <= ratio / r <= _SHAPE_APART]


def own_anchor(entry: Entry, variant: str | None) -> elements_mod.Picture | None:
    """The picture a keyframe follows for the entry: its anchor, except that a place's
    view (variant) with no picture of its own has none (the main picture shows another
    view), and that a style's cover is only shown: followed, it would change what the
    recipe gives."""
    if entry.kind == "place" and variant is not None and variant in entry.variants \
            and not entry.variants[variant].pictures:
        return None
    pic = elements_mod.anchor(entry, variant)
    return None if pic is not None and entry.kind == "style" \
        and pic.view == elements_mod.COVER else pic


def by_words(block: scenes.Block) -> set[str]:
    """The ids of the block's entries chosen to go by their words (`who` words)."""
    return {w.id for w in block.who if w.words}


def _cfg():
    return srv.settings()


def _json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=1)


def _fail(message: str, **more: Any) -> list[Any]:
    return [_json({"status": "error", "error": message, **more})]


def _gen(gen_id: str | None) -> gen_mod.Generation | None:
    if not gen_id:
        return None
    try:
        return gen_mod.load_generation(_cfg().generations_dir, gen_id)
    except (ValueError, OSError):
        return None


def _vocabulary(package: str | None) -> str | None:
    pkg = srv.image_packages().get(package or "")
    return pkg.vocabulary if pkg else None


def _scenes_using(data_dir: Path, entry_id: str) -> list[Scene]:
    return [s for s in scenes.recent(data_dir, limit=10_000) if entry_id in s.elements]


def _variant_in_use(data_dir: Path, entry_id: str, variant: str) -> list[str]:
    """The scenes whose keyframes were made with that variant, or whose blocks have it."""
    found = []
    for s in scenes.recent(data_dir, limit=10_000):
        if any(u.get("id") == entry_id and u.get("variant") == variant
               for b in s.blocks for k in b.keyframes for u in k.used) or any(
                w.id == entry_id and w.variant == variant for b in s.blocks for w in b.who):
            found.append(s.title or s.id)
    return found


def _picture_from(gen_id: str) -> gen_mod.Generation:
    gen = _gen(gen_id)
    if gen is None or gen.status != "done" or not gen.images:
        raise ElementError(f"'{gen_id}' is not a finished image")
    if workflow_mod.kind_of(gen) != "image":
        raise ElementError(f"'{gen_id}' is not an image")
    return gen


def _is_audio(gen_id: str | None) -> bool:
    gen = _gen(gen_id)
    return gen is not None and bool(gen.images) and workflow_mod.kind_of(gen) == "audio"


def _said_with(gen: gen_mod.Generation) -> str | None:
    """The voice an audio was said with, when it is a line and not a voice of its own."""
    pkg = srv.packages().get(gen.model)
    if pkg is None or gen.workflow not in pkg.workflows():
        return None
    return next((str(gen.params[key]) for key, spec
                 in workflow_mod.inputs_of(pkg, gen.workflow).items()
                 if spec.voice_sample and gen.params.get(key)), None)


def voice_from(gen_id: str, *, says: str | None = None,
               choices: elements_mod.VoiceChoices | None = None
               ) -> tuple[elements_mod.Voice, bytes]:
    """A character's voice from a finished audio: the voice, with no `file` yet, and the
    sound to keep (see `elements.keep_voice`). `says` is what a recording says, when
    the audio does not know. Raises ElementError, or VoiceError with a code."""
    gen = _gen(gen_id)
    if gen is None or gen.status != "done" or not gen.images:
        raise ElementError(f"'{gen_id}' is not a finished audio")
    if workflow_mod.kind_of(gen) != "audio":
        raise ElementError(f"'{gen_id}' is not an audio")
    if (sample := _said_with(gen)) is not None:
        raise ElementError(f"'{gen_id}' is a line said in the voice {sample}: give that one, "
                           "a copy of a copy drifts from the voice")
    words = " ".join((says or gen.transcript or "").split())
    if not words:
        raise ElementError(f"arthouse does not know the words '{gen_id}' says, and a voice "
                           "needs them: bring the recording in with import_audio and `says`")
    if len(words) > elements_mod.TEXT_MAX:
        raise ElementError(f"what a voice says has up to {elements_mod.TEXT_MAX} characters")
    try:
        sound = voices.read(Path(gen.images[0]).read_bytes())
    except OSError:
        raise ElementError(f"the audio of '{gen_id}' is not on the disk any more") from None
    about = str(gen.params.get("voice") or "") if (
        gen.model == VOICES and gen.workflow == VOICE_DESIGN) else ""
    return elements_mod.Voice(
        file="", says=words, seconds=sound.seconds, about=about[:elements_mod.TEXT_MAX],
        choices=choices, from_generation=gen.id, peaks=voices.peaks(sound)), voices.flac(sound)


def _give_voice(data_dir: Path, entry: Entry, given: tuple[elements_mod.Voice, bytes]) -> str:
    """Put a voice on the entry, not saved yet; what to tell."""
    voice, sound = given
    voice.file = elements_mod.keep_voice(data_dir, entry, sound)
    entry.voice = voice
    return f"has a voice: voice.speak takes `sample` \"{elements_mod.mention(entry)}\""


def voice_reference(entry: Entry) -> gen_mod.Generation:
    """The character's voice as a generation a workflow can take."""
    voice = entry.voice
    if voice is None or entry.kind != "character":
        raise ElementError(f"{entry.name} has no voice yet: make one with voice.design (or "
                           "bring a recording in with import_audio), and give it with "
                           "elements update and its generation_id")
    cfg = _cfg()
    # One copy per voice, found again after a restart.
    gen_id = f"voice-{elements_mod.voice_mark(entry)}"
    known = _gen(gen_id)
    if known is not None and Path(known.images[0]).is_file():
        return known
    cfg.images_dir.mkdir(parents=True, exist_ok=True)
    out = cfg.images_dir / f"{gen_id}.flac"
    try:
        shutil.copyfile(elements_mod.voice_path(cfg.data_dir, entry, voice), out)
    except OSError as exc:
        raise ElementError(f"the voice of {entry.name} cannot be read ({exc}): give it again "
                           "with elements update") from None
    gen = gen_mod.Generation(id=gen_id, model="", operation=VOICE_REF, status="done",
                             prompt_id="", prompt="", seed=0, size="", width=0, height=0,
                             images=[str(out)], duration_seconds=voice.seconds,
                             transcript=voice.says)
    gen_mod.save_generation(cfg.generations_dir, gen)
    return gen


def voice_named(mention: str) -> gen_mod.Generation:
    """The voice of the character a mention names ("@Mira", "@[Mira Sol]"); a look in it
    changes nothing, a character has one voice."""
    everyone = elements_mod.entries(_cfg().data_dir)
    # All of it is one name, brackets or not: "@Mira Sol" is not Mira.
    name = mention.strip().lstrip("@").strip("[] ")
    entry = elements_mod.find(Path("."), name, among=everyone)
    if entry is None:
        found = elements_mod.mentions(mention)
        if found and found[0][2] == (0, len(mention.strip())):
            name = found[0][0]
            entry = elements_mod.find(Path("."), name, among=everyone)
    if entry is None:
        speaking = [elements_mod.mention(e) for e in everyone
                    if e.voice is not None and e.kind == "character"]
        raise ElementError(f"no one called {name} in the elements" + (
            f" (with a voice: {', '.join(speaking[:8])})" if speaking else
            " (no character there has a voice)"))
    return voice_reference(entry)


def _tags(value: Any) -> dict[str, str]:
    if value is None:
        return {}
    if not isinstance(value, dict) or set(value) - {"traits", "look"} \
            or not all(isinstance(v, str) for v in value.values()):
        raise ElementError('tags is {"traits": "...", "look": "..."}, in the model\'s tags')
    return {k: v.strip() for k, v in value.items()}


def _lora(value: Any, package: str | None) -> elements_mod.Lora:
    if not isinstance(value, dict) or not isinstance(value.get("name"), str):
        raise ElementError("lora is {name, strength?, trigger?, package?}")
    pkg = value.get("package") or package
    if not pkg:
        raise ElementError("say which image package the LoRA is for (`package` in lora)")
    try:
        return elements_mod.Lora(package=pkg, name=value["name"],
                             strength=float(value.get("strength", 1.0)),
                             trigger=str(value.get("trigger") or ""))
    except (TypeError, ValueError) as exc:
        raise ElementError(f"lora: {exc}") from None


def _set_lora(loras: list[elements_mod.Lora], lora: elements_mod.Lora) -> list[elements_mod.Lora]:
    """In place of one of the same package and file; strength 0 takes it off."""
    kept = [lo for lo in loras if (lo.package, lo.name) != (lora.package, lora.name)]
    return kept if lora.strength == 0 else [*kept, lora]


def _join_scene(data_dir: Path, scene_id: str, entry: Entry) -> None:
    with scenes.lock():
        scene = scenes.load(data_dir, scene_id)
        if entry.id not in scene.elements:
            # Not a change the editor could conflict with: the version stays.
            scene.elements.append(entry.id)
            scenes.save(data_dir, scene)


def _by_name(word: str, everyone: list[Entry]) -> tuple[Entry, str | None]:
    """The entry (and look) `word` names: an id, a name, or "Name:look"."""
    name, _, look = str(word).strip().lstrip("@").partition(":")
    entry = elements_mod.find(Path("."), name.strip(" []"), among=everyone)
    if entry is None:
        raise SceneError(f"no one called '{name}' in the elements"
                         + (f" (there is {', '.join(elements_mod.close_names(name, everyone))})"
                            if everyone else " (it is empty)"))
    look = look.strip() or None
    if look is not None and look not in entry.variants:
        raise SceneError(f"{entry.name} has no look '{look}'"
                         + (f" (looks: {', '.join(entry.variants)})" if entry.variants else ""))
    return entry, look


def scene_cast(names: Any) -> list[tuple[Entry, str | None]]:
    """The entries plan_scene's `elements` names (one name or a list), each once."""
    if names is None:
        return []
    if isinstance(names, str):
        names = [names]
    if not isinstance(names, list):
        raise SceneError("elements is a list of names from the elements, e.g. [\"Mira\"]")
    everyone = elements_mod.entries(_cfg().data_dir)
    out: list[tuple[Entry, str | None]] = []
    for word in names:
        entry, look = _by_name(word, everyone)
        if all(e.id != entry.id for e, _ in out):
            out.append((entry, look))
    return out


def portraits(everyone: list[Entry]) -> dict[str, tuple[Entry, str | None]]:
    """The generations the characters' pictures were copied from, and whose they are."""
    out: dict[str, tuple[Entry, str | None]] = {}
    for entry in everyone:
        if entry.kind != "character":
            continue
        for pic in entry.pictures:
            if pic.from_generation:
                out.setdefault(pic.from_generation, (entry, None))
        for key, variant in entry.variants.items():
            for pic in variant.pictures:
                if pic.from_generation:
                    out.setdefault(pic.from_generation, (entry, key))
    return out


def fix_blocks(scene: Scene, blocks: Any) -> list[str]:
    """The assistant's blocks made right before they are merged (in place): `who` given
    by name becomes {id, variant}, and a character's portrait given as a block's
    `start` becomes a picture made from the block's text with that character in it (a
    portrait is never a shot's first frame). What was changed, in words."""
    if not isinstance(blocks, list):
        return []
    everyone = elements_mod.entries(_cfg().data_dir)
    found = portraits(everyone)
    # The scene's own pictures (a frame the user later put in the elements) stay as they are.
    own = {b.start for b in scene.blocks} | {k.generation_id for b in scene.blocks
                                               for k in b.keyframes}
    by_id = {b.id: b for b in scene.blocks}
    said: list[str] = []
    for n, item in enumerate(blocks, 1):
        if not isinstance(item, dict):
            continue
        who = item.get("who")
        if isinstance(who, (str, dict)):
            who = [who]
        if isinstance(who, list):
            kept_block = by_id.get(str(item.get("id")))
            places = {e.id: e.kind == "place" for e in everyone}
            had_words = {x.id for x in kept_block.who if x.words} if kept_block else set()
            fixed = []
            for w in who:
                if isinstance(w, dict) and (any(e.id == w.get("id") for e in everyone)
                                            or w.get("id") in {x.id for b in scene.blocks
                                                               for x in b.who}):
                    fixed.append(w)  # an id (one taken out of the elements since goes on)
                else:
                    word = w.get("id") if isinstance(w, dict) else w
                    if isinstance(w, dict) and w.get("variant"):
                        word = f"{word}:{w['variant']}"
                    entry, look = _by_name(str(word), everyone)
                    fixed.append({"id": entry.id, "variant": look,
                                  **({"words": w["words"]} if isinstance(w, dict)
                                     and "words" in w else {})})
                last = fixed[-1]
                if "words" not in last and last["id"] in had_words and not last.get("variant"):
                    # Sent again without it (and no view asked for): it keeps its free framing.
                    fixed[-1] = last = {**last, "words": True}
                if last.get("words") and places.get(last["id"]):
                    fixed[-1] = {**last, "variant": None}  # by its words: no view
            item["who"] = fixed
        speech = item.get("speech")
        if isinstance(speech, dict) and isinstance(speech.get("who"), str):
            # (One taken out of the elements since goes on: the scene says what is wrong.)
            if all(e.id != speech["who"] for e in everyone) and all(
                    b.speech is None or b.speech.who != speech["who"] for b in scene.blocks):
                speaker, _ = _by_name(speech["who"], everyone)
                item["speech"] = speech = {**speech, "who": speaker.id}
            # Who speaks is in the block: put there when the call left them out.
            seen = item.get("who")
            if not isinstance(seen, list):
                kept = by_id.get(str(item.get("id")))
                seen = [w.model_dump() for w in kept.who] if kept is not None else []
            if all(w.get("id") != speech["who"] for w in seen):
                item["who"] = [*seen, {"id": speech["who"], "variant": None}]
        start = item.get("start")
        if isinstance(start, str) and start in found and start not in own:
            entry, look = found[start]
            item["start"] = None
            item["picture"] = "elements"
            item["joined"] = False
            who = item.get("who")
            if not isinstance(who, list):
                kept = by_id.get(item.get("id"))
                who = [w.model_dump() for w in kept.who] if kept is not None else []
            if all(w.get("id") != entry.id for w in who):
                who = [*who, {"id": entry.id, "variant": look}]
            item["who"] = who
            if entry.id not in scene.elements:
                scene.elements.append(entry.id)
            said.append(f"block {n}: {entry.name}'s portrait is not a first frame; the "
                        f"block's start picture is made from its text with {entry.name} in it")
    return said


def join_who(scene: Scene, before: Scene) -> None:
    """Put in the scene's elements whoever was newly put in a block (the editor offers the
    all the elements). Someone already in a block before is not put back after `elements remove`."""
    had = {w.id for b in before.blocks for w in b.who}
    known = {e.id for e in elements_mod.entries(_cfg().data_dir)}
    for b in scene.blocks:
        for w in b.who:
            if w.id not in scene.elements and w.id not in had and w.id in known:
                scene.elements.append(w.id)


def _previews(data_dir: Path, pairs: list[tuple[Entry, str | None]]) -> list[Any]:
    out = []
    for entry, variant in pairs[:8]:
        pic = elements_mod.anchor(entry, variant)
        if pic is not None:
            preview = srv._preview(str(elements_mod.picture_path(data_dir, entry, pic)))
            if preview is not None:
                out.append(preview)
    return out


# --- the elements tool --------------------------------------------------------------------

_ELEMENTS_DOC = """Keep the user's characters, places, things and styles (the elements), to use in
any picture or scene by name (elements_studio opens the page where the user edits them by
hand): a `render` prompt, a video workflow that follows their pictures, a prompt of
scene_keyframe or a block's start_plan writes @Name
(@[Name With Spaces]), or @Name:variant. Keeping one is offered, never done unasked.

Args:
    action: "list" (all, or one by `name`), "add", "update" or "remove".
    name: The entry. In "update", `new_name` renames it.
    kind: "character" (default), "place", "object" or "style".
    traits: What never changes, in plain English words (they go into every prompt
        with it): face, eyes, hair colour, marks, build.
    look: What can change, in English: clothes, hairstyle, what they carry.
    tags: {"traits", "look"} in the image model's tags, when its guide uses tags.
    generation_id: An image of it, or the audio of a character's voice (voice.design, or
        import_audio): every line of theirs is then said in it. For a character: a square bust portrait on a
        plain background, which is what keeps them alike (make it with render first).
        For a place: the place empty (no people), in the scene's shape; on a model
        that keeps places by their image, every block with it shares that place and
        that view (another view: a variant with its own image).
    variant: A look that comes back in several scenes ("winter"), with its own `look`
        and image: add/update/remove it under the entry. A change for one picture only
        is not a variant: write it in that picture's text. A known character in another
        character's outfit: their canon look in `look`, that outfit as a variant.
    view: With generation_id in "update": "anchor" replaces the main image; another
        word ("side", "full_body") adds one. With "remove", "voice" takes only their
        voice out.
    lora: {name, strength, trigger, package}: a LoRA of the image model it is drawn
        with. strength 0 takes it off.
    model: {file, package?, params?}: a character's own image model file (a version
        or fine-tune of the package's model, as list_library('model') names it), only
        when the user asks. Its portraits use it, and so do the scenes it is the first
        character of (a scene's pictures all use one file). `params` are the values
        the file needs, such as {"steps": 28, "cfg": 5}, kept with the file; a file
        with none kept is refused until the user says them. file "" takes it off.
    recipe_from: For a style: the generation_id of an image whose recipe the user wants
        to keep ("save this combination as Night Watercolour"). The model file, LoRAs,
        steps, cfg and negative are copied from it, the image becomes the cover, and
        `traits` (and tags) are only the words of its prompt that say how it is drawn,
        none of its subject. In "update" it replaces the recipe. "list" with the name
        gives `recipe.repeat`: the render arguments of that same image.
    scene_id: Also put the entry in this scene (with "remove": only take it out of it).
    show: With "list": show the pictures too."""


@mcp.tool(description=_ELEMENTS_DOC, structured_output=False)
def elements(action: str = "list", name: str | None = None, kind: str | None = None,
         traits: str | None = None, look: str | None = None,
         tags: dict[str, str] | None = None, generation_id: str | None = None,
         variant: str | None = None, view: str | None = None,
         lora: dict[str, Any] | None = None, new_name: str | None = None,
         scene_id: str | None = None, show: bool = False,
         model: dict[str, Any] | None = None, recipe_from: str | None = None,
         ctx: Context | None = None) -> list[Any]:
    cfg = _cfg()
    try:
        with elements_mod.lock():
            everyone = elements_mod.entries(cfg.data_dir)
            if action == "list":
                return _list(cfg.data_dir, everyone, name, show)
            if action not in ("add", "update", "remove"):
                raise ElementError("action is one of: list, add, update, remove")
            name = elements_mod.check_name(name)
            if scene_id:
                scenes.load(cfg.data_dir, scene_id)  # a wrong scene, before anything changes
            found = elements_mod.find(cfg.data_dir, name, among=everyone)
            taken = None
            if recipe_from is not None and action != "remove":
                if (kind or (found.kind if found else "style")) != "style" or variant is not None:
                    raise ElementError("only a style keeps a recipe, on the entry itself")
                kind = "style"
                taken = recipes.take(_picture_from(recipe_from), everyone)
            if action == "add" and variant is None:
                if found is not None:
                    raise ElementError(f"{found.name} is in the elements already: use update")
                # Checked before anything is saved: a refused file leaves no entry.
                change = _model_change(None, kind, model, None) if model is not None else None
                voice = _voice_asked(generation_id, kind or "character", variant)
                entry, said = _add(cfg.data_dir, name, kind, traits, look, tags,
                                   None if voice else generation_id, lora, taken, voice)
                if change is not None:
                    said.append(_set_model(cfg.data_dir, entry, change))
            else:
                if found is None:
                    raise ElementError(f"no one called {name} in the elements"
                                    + (f" (there is {', '.join(elements_mod.close_names(name, everyone))})"
                                       if everyone else ""))
                entry = found
                if action == "remove" and view == VOICE_VIEW and not scene_id:
                    return _remove_voice(cfg.data_dir, entry)
                if action == "remove":
                    return _remove(cfg.data_dir, entry, variant, scene_id)
                change = _model_change(entry, kind, model, variant) if model is not None \
                    else None
                voice = _voice_asked(generation_id, kind or entry.kind, variant)
                said = _change(cfg.data_dir, entry, everyone, action, kind, traits, look,
                               tags, None if voice else generation_id, variant, view, lora,
                               new_name, taken, voice)
                if change is not None:
                    said.append(_set_model(cfg.data_dir, entry, change))
            if scene_id:
                _join_scene(cfg.data_dir, scene_id, entry)
                said.append("put in the scene")
        out: dict[str, Any] = {"status": "done", "entry": elements_mod.summary(entry, long=True)}
        if said:
            out["changed"] = said
        out["next"] = _cast_next(entry, variant)
        if voice:
            out["next"] = ("Say their lines with voice.speak and `sample` "
                           f"\"{elements_mod.mention(entry)}\". " + out["next"])
        if scene_id and scene_server._editor_shown(ctx):
            # The editor the user works in is up the chat, under the new messages: show
            # it again below, with the entry in its elements strip.
            out["next"] += (f" Then call show_scene with scene_id {scene_id}: the editor "
                            "comes back below with them in its elements, and the user puts "
                            "them in a block there.")
        return [_json(out), *_previews(cfg.data_dir, [(entry, variant)])]
    except (ElementError, SceneError, voices.VoiceError) as exc:
        return _fail(str(exc))


def _voice_asked(generation_id: str | None, kind: str, variant: str | None
                 ) -> tuple[elements_mod.Voice, bytes] | None:
    """The voice a call gives, when its `generation_id` is an audio."""
    if not _is_audio(generation_id):
        return None
    if kind != "character":
        raise ElementError("only a character has a voice")
    if variant is not None:
        raise ElementError("a character has one voice for all looks: give it without `variant`")
    return voice_from(str(generation_id))


def _remove_voice(data_dir: Path, entry: Entry) -> list[Any]:
    if entry.voice is None:
        raise ElementError(f"{entry.name} has no voice")
    entry.voice = None
    elements_mod.touch(entry)
    elements_mod.save(data_dir, entry)
    return [_json({"status": "done", "removed": f"the voice of {entry.name}"})]


def _list(data_dir: Path, everyone: list[Entry], name: str | None, show: bool) -> list[Any]:
    if name:
        entry = elements_mod.find(data_dir, name, among=everyone)
        if entry is None:
            raise ElementError(f"no one called {name} in the elements"
                            + (f" (there is {', '.join(elements_mod.close_names(name, everyone))})"
                               if everyone else " (it is empty)"))
        return [_json({"entry": elements_mod.summary(entry, long=True)}),
                *(_previews(data_dir, [(entry, None)] + [(entry, v) for v in entry.variants])
                  if show else [])]
    out: dict[str, Any] = {"count": len(everyone),
                           "elements": [elements_mod.summary(e) for e in everyone]}
    if not everyone:
        out["next"] = ("There are no elements yet. When the user wants someone or somewhere to come "
                       "back in several pictures or scenes, add them.")
    return [_json(out), *(_previews(data_dir, [(e, None) for e in everyone]) if show else [])]


def _add(data_dir: Path, name: str, kind: str | None, traits: str | None, look: str | None,
         tags: Any, generation_id: str | None, lora: Any,
         taken: recipes.Taken | None = None,
         voice: tuple[elements_mod.Voice, bytes] | None = None) -> tuple[Entry, list[str]]:
    kind = kind or "character"
    if kind not in elements_mod.KINDS:
        raise ElementError(f"kind is one of: {', '.join(elements_mod.KINDS)}")
    if not (traits or "").strip() and not (look or "").strip() and not generation_id \
            and taken is None:
        raise ElementError("describe it: `traits` (what never changes) and `look` (clothes, "
                        "hairstyle), or give its image (`generation_id`)")
    said: list[str] = []
    gen = _picture_from(generation_id) if generation_id else None
    made_with = taken.recipe.package if taken else \
        gen.model if gen and gen.model in srv.image_packages() else None
    for field, text in (("traits", traits), ("look", look)):
        if len((text or "").strip()) > elements_mod.TEXT_MAX:
            raise ElementError(f"{field} takes up to {elements_mod.TEXT_MAX} characters")
    entry = Entry(id=elements_mod.new_id(name), kind=kind, name=name,  # type: ignore[arg-type]
                  traits=(traits or "").strip(), look=(look or "").strip(),
                  made_with=made_with)
    vocab = _vocabulary(made_with)
    if tags:
        if not vocab:
            raise ElementError("tags are for a model that reads tags: give the image it was "
                            "made with (generation_id), or leave tags out")
        entry.tags[vocab] = _tags(tags)
    if taken is not None:
        said += _keep_recipe(entry, taken)
    if lora:
        entry.loras = _set_lora(entry.loras, _lora(lora, made_with))
    if gen is not None:
        entry.pictures.append(elements_mod.copy_picture(data_dir, entry, gen.images[0],
                                                    view="anchor", from_generation=gen.id))
        if kind == "character" and gen.width != gen.height:
            said.append("the image is not square: a square bust portrait on a plain "
                        "background keeps a character best")
    elif taken is not None:
        _show_cover(data_dir, entry, taken.image)
    elif kind in _PICTURED:
        said.append("no image: it comes back by its words only")
    if voice is not None:
        said.append(_give_voice(data_dir, entry, voice))
    elements_mod.save(data_dir, entry)
    return entry, said


def _change(data_dir: Path, entry: Entry, everyone: list[Entry], action: str,
            kind: str | None, traits: str | None, look: str | None, tags: Any,
            generation_id: str | None, variant: str | None, view: str | None, lora: Any,
            new_name: str | None, taken: recipes.Taken | None = None,
            voice: tuple[elements_mod.Voice, bytes] | None = None) -> list[str]:
    said: list[str] = []
    had = elements_mod.same_variant_names(entry)  # older clashes block nothing else
    gen = _picture_from(generation_id) if generation_id else None
    if taken is not None:
        entry.made_with = taken.recipe.package
    vocab = _vocabulary(entry.made_with)
    if variant is not None:
        key = elements_mod.check_variant(variant)
        var = entry.variants.get(key)
        if action == "add":
            if var is not None:
                raise ElementError(f"{entry.name} has the variant '{key}' already: use update")
            if len(entry.variants) >= elements_mod.MAX_VARIANTS:
                raise ElementError(f"an entry has up to {elements_mod.MAX_VARIANTS} variants")
            if not (look or "").strip() and entry.kind != "place":
                # A place's view may go by its picture alone (what it shows is in it).
                raise ElementError("a variant needs its `look`: the clothes and hairstyle that "
                                "replace the entry's own")
            var = elements_mod.Variant()
            entry.variants[key] = var
            # Before any file is written: a refused variant leaves nothing behind.
            if clash := elements_mod.same_variant_names(entry) - had:
                other = next(k for k in next(iter(clash)) if k != key)
                raise ElementError(f"the variant '{key}' would show under the name of "
                                   f"'{other}' ({elements_mod.shown_name(other, entry.variants[other])}): "
                                   "pick another variant word, one name per variant")
            said.append(f"variant {key} added: {elements_mod.mention(entry, key)}")
        elif var is None:
            raise ElementError(f"{entry.name} has no variant '{key}' "
                            f"(variants: {', '.join(entry.variants) or 'none'})")
        if traits is not None or kind is not None or new_name is not None:
            raise ElementError("a variant changes only its look, tags, image and LoRA "
                            "strengths: change traits on the entry itself")
        if look is not None:
            var.look = look.strip()
            if not (tags and "look" in tags):
                var.tags_look = ""
        if tags:
            var.tags_look = _tags(tags).get("look", "")
        if gen is not None:
            pic = elements_mod.copy_picture(data_dir, entry, gen.images[0], view=f"{key}-anchor",
                                        from_generation=gen.id)
            var.pictures = [pic, *var.pictures[1:]]
            if var.angle is not None:  # not made from the main picture here
                var.angle.made_from = ""
        elif not var.pictures and entry.pictures:
            said.append("no image of the variant: the entry's own is followed, which brings "
                        "back its hairstyle; give one when the hair changes")
        if lora:
            var.loras = _set_lora(var.loras, _lora(lora, entry.made_with))
    else:
        if action == "add":
            raise ElementError(f"{entry.name} is in the elements already: use update")
        if new_name is not None:
            new_name = elements_mod.check_name(new_name)
            other = elements_mod.find(data_dir, new_name, among=everyone)
            if other is not None and other.id != entry.id:
                raise ElementError(f"{other.name} is in the elements already")
            entry.name = new_name
            said.append(f"now {elements_mod.mention(entry)}")
        if kind is not None:
            if kind not in elements_mod.KINDS:
                raise ElementError(f"kind is one of: {', '.join(elements_mod.KINDS)}")
            entry.kind = kind  # type: ignore[assignment]
        if traits is not None:
            entry.traits = traits.strip()
        if look is not None:
            entry.look = look.strip()
        for field, text in (("traits", traits), ("look", look)):
            # New words and no new tags: tags of the old ones would still be drawn.
            if text is not None and not (tags and field in tags):
                for vocab_name, kept in entry.tags.items():
                    if kept.pop(field, None):
                        said.append(f"the {vocab_name} tags for {field} were dropped: send "
                                    "new ones in tags, or the words are used")
        if tags:
            if gen is not None and gen.model in srv.image_packages():
                vocab = _vocabulary(gen.model)
            if not vocab:
                raise ElementError("tags are for a model that reads tags, and this entry's "
                                "image was not made with one")
            entry.tags[vocab] = {**entry.tags.get(vocab, {}), **_tags(tags)}
        if gen is not None:
            as_view = view or ("anchor" if not entry.pictures else "view")
            replaces = as_view == "anchor" or not entry.pictures
            if not replaces and len(entry.pictures) >= elements_mod.MAX_IMAGES:
                raise ElementError(f"an entry keeps up to {elements_mod.MAX_IMAGES} images")
            pic = elements_mod.copy_picture(data_dir, entry, gen.images[0], view=as_view,
                                        from_generation=gen.id)
            if replaces:
                entry.pictures = [pic, *entry.pictures[1:]] if entry.pictures else [pic]
                if gen.model in srv.image_packages():
                    entry.made_with = gen.model
            else:
                entry.pictures.append(pic)
        if taken is not None:
            said += _keep_recipe(entry, taken)
        if lora:
            entry.loras = _set_lora(entry.loras, _lora(lora, entry.made_with))
    if len(entry.traits) > elements_mod.TEXT_MAX or len(entry.look) > elements_mod.TEXT_MAX:
        raise ElementError(f"traits and look take up to {elements_mod.TEXT_MAX} characters")
    if taken is not None:
        _show_cover(data_dir, entry, taken.image)
    if voice is not None:
        said.append(_give_voice(data_dir, entry, voice))
    elements_mod.touch(entry)
    elements_mod.save(data_dir, entry)
    return said


def _keep_recipe(entry: Entry, taken: recipes.Taken) -> list[str]:
    """Put a recipe on a style, in place of the one it had: its LoRAs for that package
    are the recipe's, and a variant's strengths stay only for these."""
    package = taken.recipe.package
    entry.recipe = taken.recipe
    entry.loras = [lo for lo in entry.loras if lo.package != package] + taken.loras
    names = {lo.name for lo in taken.loras}
    for var in entry.variants.values():
        var.loras = [lo for lo in var.loras if lo.package != package or lo.name in names]
    return ["recipe kept", *taken.notes]


def _show_cover(data_dir: Path, entry: Entry, gen: gen_mod.Generation) -> None:
    """The recipe's image as the style's cover. A picture the style follows stays."""
    if entry.pictures and entry.pictures[0].view != elements_mod.COVER:
        return
    entry.pictures[:1] = [elements_mod.copy_picture(data_dir, entry, gen.images[0],
                                                    view=elements_mod.COVER,
                                                    from_generation=gen.id)]


def model_package(entry: Entry, package: str | None) -> ModelPackage:
    """The image package a character's own model file is for: the one named, else its
    portraits' or its picture's, else the first that keeps a character by its image."""
    known = srv.image_packages()
    if package:
        if package not in known:
            raise ElementError(f"'{package}' makes no images. These do: {', '.join(known)}")
        return known[package]
    follows = [n for n, p in known.items() if "character" in modelpkg.follows(p)]
    for name in (entry.portrait_model, entry.made_with, *follows, *known):
        if name in known:
            return known[name]
    raise ElementError("no image model package here")


def check_model_file(pkg: ModelPackage, file: str) -> None:
    """Refuse a file that is plainly not one of the package's model files, where
    arthouse can read ComfyUI's disk; elsewhere the render says it."""
    if not srv.model_param(pkg):
        raise ElementError(f"{pkg.name} has no model files to choose from")
    if any(c in file for c in "\n\r") or file.startswith(("/", "\\")) or ".." in file.split("/"):
        raise ElementError("give the file name as list_library('model') names it")
    entry = next(e for e in pkg.library.values() if e.param == srv.model_param(pkg))
    root = srv._models_dir()
    if root is not None and srv._model_file(root, entry.folder, file) is None:
        raise ElementError(f"'{file}' is not in ComfyUI's {entry.folder} folder; "
                           "list_library('model') names the installed ones")
    if srv._fits_on_disk(pkg, entry, file) == "no":
        raise ElementError(f"'{file}' is not a {pkg.name} model: its weights say another one")


def _model_change(entry: Entry | None, kind: str | None, model: Any,
                  variant: str | None) -> tuple[ModelPackage, str | None, dict[str, Any] | None]:
    """Check a character's own model file before anything is saved: (package, file or
    None to take it off, the values to keep with the file or None)."""
    if variant is not None:
        raise ElementError("a model file is the entry's, not a variant's")
    if not isinstance(model, dict) or not isinstance(model.get("file", ""), str) \
            or not isinstance(model.get("package") or "", str):
        raise ElementError("model is {file, package?, params?}")
    if (kind or (entry.kind if entry else "character")) != "character":
        raise ElementError("only a character has a model file of its own (a style takes it "
                           "from an image, with recipe_from)")
    pkg = model_package(entry or Entry(id="x", name="x"), model.get("package"))
    file = model.get("file", "").strip()
    if not file:
        return pkg, None, None
    check_model_file(pkg, file)
    params = model.get("params")
    if params is not None:
        if not isinstance(params, dict):
            raise ElementError("model params are {name: value}, such as {\"steps\": 28}")
        specs = srv._recipe_specs(pkg)
        bad = [k for k in params if k not in specs]
        if bad:
            raise ElementError(f"model params has no value named {', '.join(bad)}. The values: "
                               + ", ".join(specs))
        for key, value in params.items():
            try:
                specs[key].coerce(value)
            except ValueError as exc:
                raise ElementError(f"{key}: {exc}") from None
    elif not srv.has_recipe(pkg, file):
        raise ElementError(f"no values are kept for '{file}': ask the user the steps and cfg "
                           f"it needs (its page may say; {pkg.name}'s own file takes "
                           "different ones) and send them in model.params")
    return pkg, file, params


def _set_model(data_dir: Path, entry: Entry,
               change: tuple[ModelPackage, str | None, dict[str, Any] | None]) -> str:
    """Apply a checked `_model_change` and save the entry."""
    pkg, file, params = change
    if file is None:
        entry.models.pop(pkg.name, None)
        said = f"no model file of its own for {pkg.name}"
    else:
        if params:
            try:
                srv.keep_recipe(pkg, file, params)
            except ValueError as exc:
                raise ElementError(str(exc)) from None
        entry.models[pkg.name] = file
        said = f"drawn with {file} on {pkg.name}"
    elements_mod.touch(entry)
    elements_mod.save(data_dir, entry)
    return said


def _remove(data_dir: Path, entry: Entry, variant: str | None, scene_id: str | None) -> list[Any]:
    if scene_id:
        with scenes.lock():
            scene = scenes.load(data_dir, scene_id)
            if entry.id in scene.elements:
                scene.elements.remove(entry.id)
                scenes.save(data_dir, scene)
        return [_json({"status": "done", "removed": f"{entry.name} from the scene; still in "
                       "the elements"})]
    if variant is not None:
        key = elements_mod.check_variant(variant)
        if key not in entry.variants:
            raise ElementError(f"{entry.name} has no variant '{key}'")
        used = _variant_in_use(data_dir, entry.id, key)
        if used:
            raise ElementError(f"{', '.join(used[:5])} use "
                            f"{elements_mod.mention(entry, key)} (a picture made with it, or a "
                            "block that has it): it stays")
        del entry.variants[key]
        elements_mod.touch(entry)
        elements_mod.save(data_dir, entry)
        return [_json({"status": "done", "removed": f"variant {key} of {entry.name}"})]
    using = _scenes_using(data_dir, entry.id)
    if using:
        raise ElementError(f"{entry.name} is in {len(using)} scene(s) "
                        f"({', '.join(s.title or s.id for s in using[:5])}): take them out "
                        "of those first (remove with scene_id), or keep the entry")
    elements_mod.move_out(data_dir, entry)
    return [_json({"status": "done", "removed": f"{entry.name} (kept aside in the elements "
                   "folder, under _removed)"})]


def _cast_next(entry: Entry, variant: str | None) -> str:
    if entry.kind == "character" and not elements_mod.anchor(entry, variant):
        return ("Kept by its words. For a character to look the same each time, make a "
                "square bust portrait on a plain background (render), show it, and when the "
                "user says it is them, add it with update and generation_id.")
    mention = elements_mod.mention(entry, variant)
    if recipes.of(entry) is not None:
        words = ("" if entry.traits or entry.look or entry.tags else
                 "It has no words yet: when the prompt in recipe.repeat has words of how the "
                 "picture is drawn, send them with update and traits. ")
        return (f"{words}Tell the user in one line what the recipe has: the model file and "
                f"the LoRAs with their strengths. To use it: write {mention} in the render "
                "prompt, with no steps, cfg or LoRAs of your own. In a video scene only its "
                "words and LoRAs go in.")
    scene = ("" if "plan_scene" in srv.hidden_tools() else
             f"For a scene: plan_scene with elements [\"{entry.name}\"] (and no `start`: the "
             "first picture is made from the elements, never from this portrait); in a "
             f"block's start_plan, write {mention}. ")
    follows = next((f"{pkg.name}.{name}" for pkg in srv.packages().values()
                    for name, op in pkg.workflows().items() if op.references is not None
                    and entry.kind in op.references.keep), None)
    clip = (f"For one clip with no start image: write {mention} in the prompt of `{follows}`, "
            "when get_guide lists it as ready. "
            if follows and own_anchor(entry, variant) is not None else "")
    return (f"For a picture with {entry.name}: write {mention} in the render prompt. "
            f"{clip}{scene}Its words, image and LoRAs go in by themselves.")


# --- keyframes ---------------------------------------------------------------------------

def _image_package(scene: Scene, package: str | None, wanted: list[tuple[Entry, str | None]],
                   installed: list[str] | None) -> ModelPackage:
    known = srv.image_packages()
    if package:
        if package not in known:
            raise SceneError(f"'{package}' makes no images. These do: {', '.join(known)}")
        return known[package]
    order = [scene.image_model, *[e.made_with for e, _ in wanted]]
    order += installed or []
    order += list(known)
    for name in order:
        if name and name in known and (installed is None or name in installed):
            return known[name]
    raise SceneError("no image model is installed here: a keyframe needs one "
                     "(get_guide says how to install one)")


def _aspect(scene: Scene, asked: str | None) -> str:
    if asked:
        if asked not in ASPECTS:
            raise SceneError(f"aspect is one of: {', '.join(ASPECTS)}")
        return asked
    if scene.aspect:
        return scene.aspect
    for b in scene.blocks:
        gen = _gen(b.start or b.media)
        if gen and gen.width and gen.height:
            ratio = gen.width / gen.height
            return min(ASPECTS, key=lambda k: abs(ASPECTS[k] - ratio))
    return "16:9"


def _settle_model(scene: Scene, aspect: str | None, package: str | None,
                  wanted: list[tuple[Entry, str | None]], installed: list[str] | None
                  ) -> tuple[ModelPackage, str]:
    """The image package and shape of the scene's pictures, kept on the scene (held
    under scenes.lock()) for the next ones."""
    new_aspect = _aspect(scene, aspect)
    pkg = _image_package(scene, package, wanted, installed)
    if scene.aspect != new_aspect or scene.image_model != pkg.name:
        scene.aspect, scene.image_model = new_aspect, pkg.name
        scenes.save(_cfg().data_dir, scene)
    return pkg, new_aspect


def _file_title(pkg: ModelPackage, file: str | None) -> str:
    """How a model file is shown: the package's title for its own file, else the
    file's name without folder and extension."""
    param = srv.model_param(pkg)
    spec = pkg.operation(gen_mod.OPERATION).params.get(param) if param else None
    if not file or (spec is not None and spec.default == file):
        return pkg.title or pkg.name
    stem = file.replace("\\", "/").rsplit("/", 1)[-1]
    return stem.rsplit(".", 1)[0] if "." in stem else stem


def _characters_in_order(scene: Scene, everyone: list[Entry]) -> list[Entry]:
    """The scene's characters in the order the scene meets them: each block's (who it
    puts in, then whom its picture text names), then the rest of the scene's elements."""
    by_id = {e.id: e for e in everyone}
    seen: list[Entry] = []
    for b in scene.blocks:
        if b.kind != "gen":
            continue
        ids = [w.id for w in b.who]
        named, _ = elements_mod.resolve(scenes.picture_text(b), everyone)
        ids += [e.id for e, _ in named]
        for i in ids:
            e = by_id.get(i)
            if e is not None and e.kind == "character" and e not in seen:
                seen.append(e)
    for i in scene.elements:
        e = by_id.get(i)
        if e is not None and e.kind == "character" and e not in seen:
            seen.append(e)
    return seen


def scene_file(scene: Scene, pkg: ModelPackage, everyone: list[Entry] | None = None
               ) -> dict[str, Any]:
    """The image model file of the scene's pictures: the one the user chose for the
    scene, else the one of its first character (in the order of the blocks) that has
    its own, else None (the file every render uses). One file for every block, so the
    look does not jump at a cut. {"file", "by" (the character whose file it is, or None),
    "chosen" (the user chose it for the scene), "choices" ([{name, file}] of each
    character with a file of its own, first ones first)}."""
    if everyone is None:
        everyone = elements_mod.entries(_cfg().data_dir)
    choices = [{"name": e.name, "id": e.id, "file": e.models[pkg.name]}
               for e in _characters_in_order(scene, everyone) if e.models.get(pkg.name)]
    if scene.image_file and scene.image_model in (None, pkg.name):
        by = next((c["name"] for c in choices if c["file"] == scene.image_file), None)
        # Only while one of its characters still has it: a character that changed its
        # file (or left the scene) sends the scene back to the rule below.
        if by is not None:
            return {"file": scene.image_file, "by": by, "chosen": True, "choices": choices}
    if choices:
        return {"file": choices[0]["file"], "by": choices[0]["name"], "chosen": False,
                "choices": choices}
    return {"file": None, "by": None, "chosen": False, "choices": []}


async def installed_file(pkg: ModelPackage, file: str | None) -> str | None:
    """`file` when ComfyUI has it (or cannot say), else None: a character's file taken
    out of ComfyUI leaves its pictures to the file every render uses, not failing."""
    param = srv.model_param(pkg)
    entry = next((e for e in pkg.library.values() if e.param == param), None) if param else None
    if not file or entry is None:
        return file
    try:
        files = await srv._entry_files(entry)
    except Exception:  # noqa: BLE001  ComfyUI not there: the render says it
        return file
    return file if library.file_installed(files, file) else None


def _picture_params(pkg: ModelPackage, file: str | None,
                    loras: list[dict[str, Any]]) -> dict[str, Any] | None:
    """A picture's render params: its model file (the render adds the file's recipe)
    and its LoRAs."""
    params: dict[str, Any] = {}
    param = srv.model_param(pkg)
    if file and param:
        params[param] = file
    if loras:
        params["loras"] = loras
    return params or None


def file_conflict(found: dict[str, Any]) -> list[str]:
    """The characters of the scene whose own file is not the one its pictures use."""
    return [c["name"] for c in found["choices"] if c["file"] != found["file"]]


def _size_name(pkg: ModelPackage, aspect: str) -> str:
    sizes = pkg.operation(gen_mod.OPERATION).sizes
    ratio = ASPECTS[aspect]
    return min(sizes, key=lambda n: abs(sizes[n][0] / sizes[n][1] - ratio))


def _reference(pkg: ModelPackage, entry: Entry, variant: str | None,
               size: tuple[int, int], whole: bool | None = None) -> str:
    """The entry's picture kept as a generation the control can follow. A character's
    is padded (not cropped) to the render's shape: cropping a bust to a wide frame cuts
    the head. A place's goes whole, and the render crops it to its shape from the
    centre: padding would add a hard edge the lines would draw as a wall. `whole`
    overrides that: a character's picture read as a second image goes whole too, for
    the control to fit it as it was trained."""
    cfg = _cfg()
    pic = elements_mod.anchor(entry, variant)
    path = elements_mod.picture_path(cfg.data_dir, entry, pic)  # type: ignore[arg-type]
    if whole is None:
        whole = entry.kind == "place"
    key = f"{entry.id}|{pic.file}|" + ("whole" if whole else f"{size[0]}x{size[1]}")  # type: ignore[union-attr]
    known = _references.get(key)
    if known and _gen(known) is not None:
        return known
    try:
        with PILImage.open(path) as img:
            kept = img.convert("RGB") if whole else ImageOps.pad(
                img.convert("RGB"), size, PILImage.Resampling.LANCZOS, color=(255, 255, 255))
    except OSError as exc:
        raise ElementError(f"the image of {entry.name} cannot be read ({exc}): give it again "
                        "with elements update") from None
    gen_id = gen_mod.new_generation_id()
    cfg.images_dir.mkdir(parents=True, exist_ok=True)
    out = cfg.images_dir / f"{gen_id}.png"
    kept.save(out, format="PNG")
    _references[key] = gen_id
    gen = gen_mod.Generation(id=gen_id, model=pkg.name, operation=CAST_REF, status="done",
                             prompt_id="", prompt="", seed=0, size=f"{kept.width}x{kept.height}",
                             width=kept.width, height=kept.height, images=[str(out)])
    gen_mod.save_generation(cfg.generations_dir, gen)
    return gen_id


def _shape_fits(entry: Entry, variant: str | None, size: tuple[int, int]) -> bool:
    """Whether a place's picture is near enough the render's shape to be cropped to it.
    A picture that cannot be read is let through: `_reference` says so."""
    pic = elements_mod.anchor(entry, variant)
    try:
        with PILImage.open(elements_mod.picture_path(_cfg().data_dir, entry, pic)) as img:  # type: ignore[arg-type]
            ratio = (img.width / img.height) / (size[0] / size[1])
    except (OSError, ZeroDivisionError):
        return True
    return 1 / _SHAPE_APART <= ratio <= _SHAPE_APART


async def usable_controls(pkg: ModelPackage,
                          wanted: list[tuple[Entry, str | None]] | None = None
                          ) -> set[str] | None:
    """The controls the elements follow (`follows`) whose files ComfyUI has, so that a
    picture whose control is missing goes by its words instead of failing the render.
    A folder ComfyUI cannot list (a node pack it lacks) counts as missing. None: no
    folder answered (ComfyUI is not there, and the render says so), or nothing in
    `wanted` has a picture to follow."""
    if wanted is not None and not any(e.kind in _PICTURED and own_anchor(e, v)
                                      for e, v in wanted):
        return None
    client = srv._client()
    names = {f.control for f in modelpkg.follows(pkg).values()}
    listed: dict[str, list[str] | None] = {}
    out: set[str] = set()
    for kind in sorted(names):
        ok = True
        for folder, file in pkg.controls[kind].files():
            if folder not in listed:
                try:
                    listed[folder] = await client.model_files(folder)
                except Exception:  # noqa: BLE001  told below: all failed, or this one
                    listed[folder] = None
            files = listed[folder]
            if files is None or not library.file_installed(files, file):
                ok = False
                break
        if ok:
            out.add(kind)
    if listed and all(v is None for v in listed.values()):
        return None
    return out


#: How an entry's words are introduced when the names are left out of the prompt.
_STAND_IN_LABEL = {"character": "the character", "place": "the place",
                   "object": "the object", "style": "style"}
#: The padded copies made in this run, by entry, picture and size.
_references: dict[str, str] = {}
#: Keyframes still rendering when their call ended, by (scene, block): the generation
#: and what it was made from, attached by the next call.
_rendering: dict[tuple[str, str],
                 tuple[str, str, list[tuple[str, str | None]], str, str | None,
                       str | None, set[str], str | None]] = {}


def _compose(text: str, wanted: list[tuple[Entry, str | None]], pkg: ModelPackage,
             style: str, size: tuple[int, int], usable: set[str] | None = None,
             words_only: set[str] | None = None, file: str | None = None,
             taken: list[str] | None = None
             ) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """The prompt, the controls, the LoRAs and what was said about how each entry went
    in: one way for a scene's picture and for a `render` that names elements. `style`:
    the scene's style ("" outside a scene); `usable`: the controls whose files are there
    (None: take them all as there); `words_only`: the places chosen to go by their words
    (free framing); `file`: the image model file it is drawn with (None: the one every
    render uses), whose size may leave some controls out; `taken`: the kinds of the
    controls the caller gave, which the elements' are added to only where the package
    takes them together.

    The entries that follow a picture are chosen by kind, the first character, then the
    first place, then the first style, each only where it makes a pair the model takes
    with those already chosen; the controls go in that order."""
    vocab = pkg.vocabulary
    words = [elements_mod.plain_text(mark_names(text, wanted), wanted).strip()]
    loras: list[dict[str, Any]] = []
    triggers: list[str] = []
    names = elements_mod.named(wanted)
    distinct = {e.id for e, _ in wanted}
    described: set[str] = set()
    for entry, variant in wanted:
        about = elements_mod.describe(entry, variant, vocab)
        if about and entry.id not in described:
            described.add(entry.id)
            label = entry.name if entry.kind in names else _STAND_IN_LABEL[entry.kind]
            words.append(f"{label}: {about}" if len(distinct) > 1 else about)
        for lo in elements_mod.loras_for(entry, pkg.name, variant):
            loras.append({"name": lo.name, "strength": lo.strength})
            if lo.trigger:
                triggers.append(lo.trigger)
    for trigger in triggers:  # one the words have already, whoever wrote it, goes in once
        there = "\n".join([*words, style]).casefold()
        if not re.search(rf"(?<!\w){re.escape(trigger.strip(' ,.').casefold())}(?!\w)", there):
            words.insert(1, trigger)
    controls, why = _choose_controls(wanted, pkg, size, usable, words_only, file, taken)
    said = [f"{e.name}{':' + v if v else ''} {why.get((e.id, v), 'by its words')}"
            for e, v in wanted]
    if style.strip():
        words.append(style.strip())
    prompt = ". ".join(w.strip().rstrip(".") for w in words if w and w.strip())
    return prompt, controls, loras, said


def _choose_controls(wanted: list[tuple[Entry, str | None]], pkg: ModelPackage,
                     size: tuple[int, int], usable: set[str] | None,
                     words_only: set[str] | None = None, file: str | None = None,
                     taken: list[str] | None = None
                     ) -> tuple[list[dict[str, Any]], dict[tuple[str, str | None], str]]:
    """The controls of the picture and how each entry with a picture went in, by
    (entry id, variant). A place chosen to go by its words (or a view of it with no
    picture) still counts as the block's place: a second place does not take its
    picture's place and lock the frame. A place whose control reads a second image
    (`$second_image`) takes the chosen character's picture as that image, in place of
    the character's own control. The controls are settled first and the pictures made
    after, so that none is made for a control dropped on the way. `taken`: the kinds of
    the controls the caller gave, which come first; an entry's is added only where the
    package takes it with them."""
    follows = modelpkg.follows(pkg)
    picks: list[dict[str, Any]] = []
    why: dict[tuple[str, str | None], str] = {}
    first: set[str] = set()
    used = file or srv.model_file(pkg)
    on_file = srv.file_controls(pkg, used)
    for e, v in wanted:
        if e.kind != "place":
            continue
        # Only the block's first place is looked at here: one with a picture is chosen below.
        if e.id in (words_only or set()):
            first.add("place")
            why[(e.id, v)] = "by its words (free framing)"
        elif v is not None and own_anchor(e, v) is None and e.pictures:
            first.add("place")
            why[(e.id, v)] = "by its words (this view has no image of its own)"
        break
    pictured = [(e, v) for e, v in wanted
                if e.kind in _PICTURED and (e.id, v) not in why
                and own_anchor(e, v) is not None]

    def fits(kinds: set[str], control: str) -> bool:
        return not kinds or any(set(p) == kinds | {control} for p in pkg.control_pairs)

    for entry, variant in sorted(pictured, key=lambda ev: _PRIORITY[ev[0].kind]):
        key = (entry.id, variant)
        follow = follows.get(entry.kind)
        if entry.kind in first:
            why[key] = f"by its words (only the first {entry.kind} follows an image)"
            continue
        first.add(entry.kind)
        if follow is None:
            why[key] = f"by its words ({pkg.name} keeps a {entry.kind} by its words)"
            continue
        if on_file is not None and follow.control not in on_file:
            # Measured: a control made for a smaller model changes nothing on a larger
            # one, with no error (see `controls` under block_maps).
            why[key] = (f"by its words ({_file_title(pkg, used)} keeps a {entry.kind} by "
                        "its words)")
            continue
        if usable is not None and follow.control not in usable:
            why[key] = f"by its words (the {follow.control} control is not installed)"
            continue
        joins = control_mod.second(pkg.controls[follow.control])
        held = next((p for p in picks if p["of"] == ["character"]), None) if joins else None
        if joins and held is None:
            why[key] = (f"by its words (on {pkg.name} a place follows its image only with a "
                        "character that has one)" if "character" not in first else
                        f"by its words (on {pkg.name} a place follows its image only with a "
                        "character that follows theirs)")
            continue
        others = [p for p in picks if p is not held]
        kinds = {p["kind"] for p in others} | set(taken or [])
        if follow.control in kinds or not fits(kinds, follow.control):
            holds = " and the ".join([*(f"{k} control given" for k in taken or []),
                                      *(k for p in picks for k in p["of"])])
            why[key] = f"by its words ({pkg.name} cannot add it to the {holds})"
            continue
        if entry.kind == "place" and not _shape_fits(entry, variant, size):
            why[key] = ("by its words (its image is not the scene's shape: give one "
                        "nearer the scene's shape)")
            continue
        pick = {"kind": follow.control, "entry": entry, "variant": variant,
                "strength": follow.strength, "of": [entry.kind], "second": None}
        if held is not None:
            pick["of"] = ["character", "place"]
            pick["second"] = (held["entry"], held["variant"])
            picks[picks.index(held)] = pick
        else:
            picks.append(pick)
        why[key] = "by its image"
    controls: list[dict[str, Any]] = []
    for pick in picks:
        control: dict[str, Any] = {
            "generation_id": _reference(pkg, pick["entry"], pick["variant"], size),
            "kind": pick["kind"]}
        if pick["second"] is not None:
            person, look = pick["second"]
            control["second_generation_id"] = _reference(pkg, person, look, size, whole=True)
        if pick["strength"] is not None:
            control["strength"] = pick["strength"]
        controls.append(control)
    return controls, why


@dataclasses.dataclass
class ForRender:
    """What `render` sends for a prompt that names elements."""
    prompt: str
    package: str
    size: str
    params: dict[str, Any]
    control: dict[str, Any] | list[dict[str, Any]] | None
    scene: str
    notes: list[str]
    elements: list[str]
    #: The negative prompt of a recipe, for a call that gives none.
    negative: str | None = None
    #: The LoRAs each element has for the package (see `Generation.brought`).
    brought: list[dict[str, Any]] = dataclasses.field(default_factory=list)


async def for_render(prompt: str, *, package: str | None, size: str | None,
                     params: dict[str, Any] | None,
                     control: dict[str, Any] | list[dict[str, Any]] | None,
                     scene: str | None) -> ForRender | None:
    """A `render` whose prompt names elements (@Name), put together as a scene's picture
    is (`_compose`): each entry's words, its LoRAs for the package, its picture followed
    where the package can, and a character's own model file. None when the prompt names
    no entry: it goes as written (an @ that names no one and is near no name is the
    text's own, such as a handle on a sign).

    The package is the one asked, else the first recipe's (a style's, see
    `arthouse.recipes`), else the first entry's own (`made_with`), when installed, else the
    one `render` would choose. The controls the caller gave come first; an entry's picture is added only where the package takes the two together,
    otherwise the entry goes by its words and a note says so. The caller's LoRAs and
    model file win over the entries', and a recipe's model file over a character's. A LoRA
    the caller gives at strength 0 is left out, whoever brings it."""
    if not elements_mod.mentions(prompt):
        return None
    everyone = elements_mod.entries(_cfg().data_dir)
    if not everyone:
        return None
    wanted, wrong = elements_mod.resolve(prompt, everyone, strict=False)
    if wrong:
        raise ElementError("; ".join(wrong))
    if not wanted:
        return None
    # A LoRA the caller takes off leaves with its trigger, as if the entry had none.
    off = [str(lo.get("name")) for lo in (params or {}).get("loras") or []
           if isinstance(lo, dict) and lo.get("strength") == 0]
    if off:
        wanted = [(_without(e, off), v) for e, v in wanted]
    notes: list[str] = []
    known = srv.image_packages()
    if package is None and len(known) > 1:
        installed = await srv.available()
        own = [r.package for r in (recipes.of(e) for e, _ in wanted) if r is not None]
        package = next((name for name in [*own, *(e.made_with for e, _ in wanted)]
                        if name in known and (installed is None or name in installed)), None)
    base = await srv.resolve(package)
    used = recipes.use(wanted, base, dict(params or {}))
    asked = used.params
    notes += used.notes
    param = srv.model_param(base)
    if param and not asked.get(param):
        own = next((e.models[base.name] for e, _ in wanted
                    if e.kind == "character" and e.models.get(base.name)), None)
        if own and await installed_file(base, own) is None:
            notes.append(f"{own} is not installed in ComfyUI any more: the picture uses the "
                         "default model file")
        elif own:
            asked[param] = own
    # The file decides the variant too, where a package's variants are by file (krea2).
    pkg, _ = await srv.active_package(asked, package=base.name)
    kinds, size = srv.given_controls(pkg, control_mod.parse_all(control, pkg.controls), size)
    # Each with its kind: two controls must name theirs, and an entry's may join it.
    given = [{**c, "kind": k} for c, k in zip(
        [control] if isinstance(control, dict) else list(control or []), kinds, strict=True)]
    dims = pkg.operation(gen_mod.OPERATION).sizes[size]
    if len({e.id for e, v in wanted if e.kind == "character"
            and elements_mod.anchor(e, v) is not None}) > 1:
        notes.append("only the first character with an image follows it; the others come "
                     "by their words and may look like the first")
    text, controls, loras, said = _compose(prompt, wanted, pkg, "", dims,
                                           await usable_controls(pkg, wanted), None,
                                           asked.get(param) if param else None, kinds)
    mine = list(asked.get("loras") or [])
    have = {srv.lora_stem(str(lo.get("name", ""))) for lo in mine if isinstance(lo, dict)}
    for lo in loras:  # one that two entries share is loaded once, as the first has it
        if srv.lora_stem(lo["name"]) not in have:
            have.add(srv.lora_stem(lo["name"]))
            mine.append(lo)
    mine = [lo for lo in mine if not isinstance(lo, dict) or lo.get("strength") != 0]
    if mine:
        asked["loras"] = mine
    else:
        asked.pop("loras", None)
    await recipes.check_files(wanted, base, asked)
    every = [*given, *controls]
    return ForRender(prompt=text, package=base.name, size=size, params=asked,
                     control=every[0] if len(every) == 1 else every or None,
                     scene=scene or prompt, notes=[*notes, *said],
                     elements=[elements_mod.mention(e, v) for e, v in wanted],
                     negative=used.negative,
                     brought=brought(wanted, base.name))


#: The order the elements take a workflow's pictures in, when it has room for only some.
_FOLLOW_ORDER = {"character": 0, "place": 1, "object": 2}


def _reference_problems(text: str, wanted: list[tuple[Entry, str | None]],
                        everyone: list[Entry], refs: References, fields: list[str]) -> list[str]:
    """What is wrong with a prompt for a workflow that follows the elements' pictures, all of
    it before anything runs: such a clip takes minutes, and one with someone missing is lost.
    `text` is without its speech."""
    # A handle or a name on a sign (in quotes) is the text's own.
    text = re.sub(r'"[^"\n]*"', '""', text)
    wrong = elements_mod.resolve(text, everyone)[1]
    bare = elements_mod.without_mentions(text)
    wrong += [f"{e.name} is written without @: write {elements_mod.mention(e)} every time, or "
              "another word if it is not the element" for e in everyone if written(bare, e.name)]
    ids = [e.id for e, _ in wanted]
    wrong += [f"{e.name} is named with two looks: a clip takes one look of each"
              for e in {e.id: e for e, _ in wanted if ids.count(e.id) > 1}.values()]
    wrong += [f"{elements_mod.mention(e, v)} has no picture of its own, and the main one of "
              f"{e.name} shows another look: make its picture and give it with elements update "
              f"(variant \"{v}\"), or write {elements_mod.mention(e)}"
              for e, v in wanted if v is not None and e.kind in refs.keep
              and not e.variants[v].pictures and own_anchor(e, v) is not None]
    wrong += [f"the prompt has `{one}`: arthouse writes who is in each picture, and the clip is "
              "one shot. Write each element as its @Name, in the form of the guide"
              for one in refs.reserved if one.casefold() in text.casefold()]
    wrong += [f"the prompt lacks `{mark}`" for mark in
              dict.fromkeys([*(t.mark for t in refs.text), *refs.needs]) if mark not in text]
    at = [text.find(f"{field}:") for field in fields]
    if at != sorted(at):
        wrong.append("the fields go in this order: " + ", ".join(f"`{f}:`" for f in fields))
    return wrong


def for_references(prompt: str, refs: References, fields: list[str]) -> workflow_mod.Followed:
    """A prompt that names elements (@Name) as a workflow that follows their pictures reads
    it: each one with a picture becomes a numbered subject, up to `refs.max`, people first,
    then places, then objects; the others go by their words, and a note says which. The
    server writes who is in which picture (`refs.text`). What is said inside <d>...</d> keeps
    the names. `fields` are the package's `prompt_fields`. ElementError when the prompt
    cannot go as it is (`_reference_problems`) or no picture can be followed."""
    cfg = _cfg()
    everyone = elements_mod.entries(cfg.data_dir)
    spoken = iter([elements_mod.said(s) for s in _SPOKEN.findall(prompt)])
    text = _SPOKEN.sub("<d></d>", prompt)
    # A field written as a Markdown title or in bold is the field.
    text = re.sub(rf"(?m)^[ \t#*]*({'|'.join(map(re.escape, fields))}):\**", r"\1:", text)
    wanted, _ = elements_mod.resolve(text, everyone, strict=False)
    if wrong := _reference_problems(text, wanted, everyone, refs, fields):
        raise ElementError("; ".join(wrong))
    able = [(e, v, own_anchor(e, v)) for e, v in wanted if e.kind in refs.keep]
    able = sorted(((e, v, pic) for e, v, pic in able if pic is not None),
                  key=lambda one: _FOLLOW_ORDER[one[0].kind])
    if not able:
        have = [elements_mod.mention(e) for e in everyone
                if e.kind in refs.keep and own_anchor(e, None) is not None]
        raise ElementError(
            "this workflow makes the clip from the pictures of the elements its prompt names, "
            "and this prompt names none with a picture. "
            + (f"With one: {', '.join(have[:8])}. " if have else "No element has one yet. ")
            + "Name one as @Name, or use a workflow that starts from an image or the prompt")
    shown = able[:refs.max]
    pictures = []
    for e, v, pic in shown:
        path = elements_mod.picture_path(cfg.data_dir, e, pic)
        if not path.is_file():
            raise ElementError(f"the picture of {e.name} cannot be read: give it again with "
                               "elements update")
        pictures.append((path, {"name": elements_mod.mention(e, v), "id": e.id,
                                "file": pic.file, "from_generation": pic.from_generation}))
    subject = {e.id: refs.name.replace("{n}", str(n)) for n, (e, _, _) in enumerate(shown, 1)}

    def look(e: Entry, v: str | None) -> str:
        about = elements_mod.describe(e, v).rstrip(".")
        if not about:
            return _STAND_IN_LABEL[e.kind]
        a_noun = re.match(r"(an?|the)\s", e.traits or about, re.IGNORECASE)
        return about if a_noun else refs.listed.get(e.kind, "{look}").replace("{look}", about)

    def lines(of: Callable[[Entry], str]) -> str:
        return "\n".join(of(e).replace("{n}", str(n)).replace("{look}", look(e, v))
                         for n, (e, v, _) in enumerate(shown, 1))

    rest = [(e, v) for e, v in wanted if e.id not in subject]
    names = elements_mod.named(wanted)
    words = [f"{e.name if e.kind in names else _STAND_IN_LABEL[e.kind]}: {about}"
             for e, v in rest if (about := elements_mod.describe(e, v).rstrip("."))]
    text = elements_mod.plain_text(text, wanted, subject).strip()
    if words:
        text = scenes.with_words(text, ". ".join(words) + ".", refs.words_before)
    for one in refs.text:
        put = (one.put.replace("{define}", lines(lambda _e: refs.define))
               .replace("{keep}", lines(lambda e: refs.keep[e.kind])))
        at = text.index(one.mark)
        if one.after is None:
            text = text[:at] + put + text[at:]
        else:
            text = text[:at + len(one.mark)] + put + text[at + len(one.mark):].lstrip()
    notes = ["by their pictures: " + ", ".join(about["name"] for _, about in pictures)]
    if rest:
        late = {e.id for e, _, _ in able[refs.max:]}
        notes.append("by their words: " + ", ".join(
            f"{elements_mod.mention(e, v)} ("
            + (f"only {refs.max} pictures fit" if e.id in late else
               "a style" if e.kind == "style" else "no picture") + ")" for e, v in rest))
    return workflow_mod.Followed(
        prompt=_SPOKEN.sub(lambda _m: next(spoken), text), pictures=pictures, notes=notes,
        elements=[elements_mod.mention(e, v) for e, v in wanted])


def _without(entry: Entry, names: list[str]) -> Entry:
    """The entry with none of the LoRAs named (for one render: nothing is saved)."""
    stems = {srv.lora_stem(name) for name in names}

    def left(loras: list[elements_mod.Lora]) -> list[elements_mod.Lora]:
        return [lo for lo in loras if srv.lora_stem(lo.name) not in stems]

    return entry.model_copy(update={
        "loras": left(entry.loras),
        "variants": {k: v.model_copy(update={"loras": left(v.loras)})
                     for k, v in entry.variants.items()}})


def brought(wanted: list[tuple[Entry, str | None]], package: str) -> list[dict[str, Any]]:
    """The LoRAs each element has for the package, as a picture keeps them (`Generation.brought`)."""
    return [{"name": e.name, "kind": e.kind, "loras": [lo.name for lo in own]}
            for e, v in wanted if (own := elements_mod.loras_for(e, package, v))]


def place_reason(wanted: list[tuple[Entry, str | None]], how: list[str]) -> str | None:
    """Why the picture's place went by its words though it has a picture, as a code
    (`_PLACE_WORDS`), when the user did not choose so; None otherwise."""
    for (entry, variant), said in zip(wanted, how):
        if entry.kind != "place" or own_anchor(entry, variant) is None:
            continue
        for code, mark in _PLACE_WORDS.items():
            if mark in said:
                return code
        return None  # the first place with a picture is the block's
    return None


def written(text: str, name: str) -> bool:
    """Whether `text` names `name` as written (case and all): "Rose" is the character,
    "a rose garden" is not."""
    return re.search(r"(?<![@\w\[])" + re.escape(name) + r"(?![\w\]])", text or "") is not None


def who_in(text: str, block: scenes.Block, everyone: list[Entry],
           in_scene: list[str] | None = None
           ) -> tuple[list[tuple[Entry, str | None]], list[str], list[str]]:
    """Who goes in the block's picture: the block's `who` (as the editor sets it), then
    the entries its text names with @, then (`in_scene`, the scene's elements) the scene's
    entries its text names as written, without @; what is wrong; and element names written
    without @ that are in none of these (probably meant as mentions)."""
    by_id = {e.id: e for e in everyone}
    found: list[tuple[Entry, str | None]] = []
    for w in block.who:
        entry = by_id.get(w.id)
        if entry is None:
            continue  # taken out of the elements since: the block goes on without them
        variant = w.variant if w.variant in entry.variants and not (
            w.words and entry.kind == "place") else None
        if all(e.id != entry.id for e, _ in found):
            found.append((entry, variant))
    named, wrong = elements_mod.resolve(text, everyone)
    for entry, variant in named:
        if all(e.id != entry.id for e, _ in found):
            found.append((entry, variant))
    for entry in everyone:
        if in_scene and entry.id in in_scene and written(text, entry.name) \
                and all(e.id != entry.id for e, _ in found):
            found.append((entry, None))
    ids = {e.id for e, _ in found}
    loose = [name for name in elements_mod.unmarked(text, everyone)
             if all(e.name != name or e.id not in ids for e in everyone)]
    return found, wrong, loose


def mark_names(text: str, wanted: list[tuple[Entry, str | None]]) -> str:
    """The text with the plain names of the entries in the picture written as mentions,
    so the model reads "the character" (or the name, where it tells two apart) either
    way: the editor's text says "Mira lifts the mug", not "@Mira"."""
    marked = {elements_mod.fold(n) for n, _, _ in elements_mod.mentions(text)}
    for entry, variant in wanted:
        if elements_mod.fold(entry.name) in marked:
            continue
        pattern = r"(?<![@\w\[])" + re.escape(entry.name) + r"(?![\w\]])"  # as `written`
        # As the name is written: "Rose" is the character, "a rose garden" is not.
        text = re.sub(pattern, lambda _m, e=entry, v=variant: elements_mod.mention(e, v), text)
    return text


#: Speech as MiniMax H3 takes it.
_SPOKEN = re.compile(r"<d>.*?</d>", re.DOTALL)


def video_text(scene: Scene, block: scenes.Block, start: str, before: str | None = None) -> str:
    """The block's text as the video model reads it: each element it names (`@Mira`, or
    a scene element's name as written) put in the same words as its start picture ("the
    character", or the name where it tells two apart). A block that starts from the text
    alone (`start` "text") also gets each named entry's traits and look, as its picture
    would; one that starts from a picture or a clip has the look there already, and the
    words would only crowd the movement. A mention of no one stays as it is, and so do the
    names said inside <d>...</d> (less their `@`). `before`: see scenes.with_words."""
    text = block.prompt.strip()
    if "@" not in text and not scene.elements:
        return text
    everyone = elements_mod.entries(_cfg().data_dir)
    if not everyone:
        return text
    # Who is only spoken of is not in the shot: speech is set aside, then put back.
    spoken = iter([elements_mod.said(s) for s in _SPOKEN.findall(text)])
    whole, text = text, _SPOKEN.sub("<d></d>", text)
    wanted, _ = elements_mod.resolve(text, everyone, strict=False)
    for entry in everyone:
        if entry.id in scene.elements and written(text, entry.name) \
                and all(e.id != entry.id for e, _ in wanted):
            wanted.append((entry, None))
    if not wanted:
        return whole
    # The look a mention without one goes in with: the start picture's, else the block's.
    kf = next((k for k in reversed(block.keyframes) if k.generation_id == block.start), None)
    shown = {u.get("id"): u.get("variant") for u in (kf.used if kf else [])}
    chosen = {w.id: w.variant for w in block.who}
    wanted = [(e, v if v is not None else shown[e.id] if e.id in shown else chosen.get(e.id))
              for e, v in wanted]
    wanted = [(e, v if v in e.variants else None) for e, v in wanted]
    # Who is in the picture decides "the character" or the name, as it did for the picture.
    by_id = {e.id: e for e in everyone}
    beside = [(by_id[i], None) for i in [*shown, *chosen]
              if i in by_id and all(e.id != i for e, _ in wanted)]
    together = wanted + list({e.id: (e, v) for e, v in beside}.values())
    text = elements_mod.plain_text(mark_names(text, wanted), together).strip()
    words = []
    if start == "text":
        names = elements_mod.named(together)
        many = len({e.id for e, _ in together}) > 1
        described: set[str] = set()
        for entry, variant in wanted:
            about = elements_mod.describe(entry, variant)
            if about and entry.id not in described:
                described.add(entry.id)
                label = entry.name if entry.kind in names else _STAND_IN_LABEL[entry.kind]
                words.append(f"{label}: {about}" if many else about)
    about = ". ".join(w.strip().rstrip(".") for w in words if w and w.strip())
    text = scenes.with_words(text, about, before) if about else text.rstrip(".")
    return _SPOKEN.sub(lambda _m: next(spoken), text)


def spoken_text(scene: Scene, block: scenes.Block, start: str, timeline: Any) -> str:
    """`video_text` of a block with its line of speech in it, said by whoever says it.
    Beside someone else, who speaks is also described: a name alone does not tell the
    model which of the people in the picture it is."""
    if block.speech is None or not timeline.speech:
        return video_text(scene, block, start, timeline.words_before)
    entry = elements_mod.load(_cfg().data_dir, block.speech.who)
    name = first = elements_mod.mention(entry)
    others = {w.id for w in block.who} - {entry.id}
    if others and start != "text" and any(
            e.id in others and e.kind == "character" for e in elements_mod.entries(_cfg().data_dir)):
        look = next((w.variant for w in block.who if w.id == entry.id), None)
        about = elements_mod.describe(entry, look)
        first = f"{name} ({about})" if about else name
    said = (timeline.speech.replace("{who}", first, 1).replace("{who}", name)
            .replace("{text}", block.speech.text))
    return video_text(scene, block.model_copy(update={
        "prompt": scenes.with_words(block.prompt.strip(), said, timeline.words_before)}),
        start, timeline.words_before)


def _targets(scene: Scene, block: str | None, prompt: str | None) -> list[scenes.Block]:
    pl = scene_server._plans(scene)
    busy = set(drawing(scene.id))
    if block is None:
        return [b for b, p in zip(scene.blocks, pl) if p["state"] == "needs_keyframe"
                and (scene.id, b.id) not in _rendering and b.id not in busy]
    by_n = {str(n): b for n, b in enumerate(scene.blocks, 1)}
    found = next((b for b in scene.blocks if b.id == block), None) or by_n.get(str(block))
    if found is None or found.kind != "gen":
        raise SceneError(f"no block '{block}' to make a picture for")
    i = scene.blocks.index(found)
    if found.id in busy:
        raise SceneError(f"block {i + 1}'s picture is being drawn now (in the editor): wait "
                         "for it, then make another if the user wants")
    plan = pl[i]
    if plan.get("start") == "continue":
        raise SceneError(f"block {i + 1} continues the block before: it starts from that "
                         "clip, not from a picture. Cut the seam first (scene_update with "
                         "joined false) to start it from a new one")
    if found.start and not found.keyframes and prompt is None:
        raise SceneError(f"block {i + 1} starts at a picture the user gave: say what the new "
                         "one shows (`prompt`) to make it from the elements instead")
    return [found]


_KEYFRAME_DOC = """Make the start picture of scene blocks from the elements: the pending ones (blocks
with a `start_plan` and no `start`), or the block `block` (again, with a new seed, when
it has one). Its words, image and LoRAs come from each element the text names
(@Name, @[Name With Spaces], @Name:variant); you write only what the picture shows.

Args:
    scene_id: The scene.
    block: One block (its id or number). Omit for every pending block (up to 4).
    prompt: What the picture shows, in English, with the elements as @Name: replaces that block's
        start_plan. Omit to use the start_plan.
    package: The image model, when not the scene's or the elements's.
    aspect: The scene's shape: "16:9", "9:16", "1:1", "4:3" or "3:4". Kept for the
        scene's next pictures; give it with the first."""


@mcp.tool(description=_KEYFRAME_DOC, structured_output=False)
async def scene_keyframe(scene_id: str, block: str | None = None, prompt: str | None = None,
                         package: str | None = None, aspect: str | None = None,
                         ctx: Context | None = None) -> list[Any]:
    cfg = _cfg()
    try:
        if prompt is not None and block is None:
            raise SceneError("`prompt` is for one block: give `block` too")
        installed = await srv.available()  # asks ComfyUI: never while a scene is held
        made: list[dict[str, Any]] = []
        previews: list[Any] = []
        await _collect_rendering(scene_id, made, previews)
        with scenes.lock():
            scene = scenes.load(cfg.data_dir, scene_id)
            targets = _targets(scene, block, prompt)
            if not targets and not made:
                raise SceneError("no block waits for a picture: give a block a start_plan "
                                 "(scene_update), or name the `block` to make again")
            everyone = elements_mod.entries(cfg.data_dir)
            jobs: list[tuple[str, str, list[tuple[Entry, str | None]], str | None,
                             set[str]]] = []
            problems: list[str] = []
            warnings: list[str] = []
            for b in targets[:KEYFRAMES_MAX]:
                n = scene.blocks.index(b) + 1
                text = (prompt if prompt is not None else scenes.picture_text(b)).strip()
                if not text:
                    problems.append(f"block {n}: say what its picture shows (`prompt`)")
                    continue
                wanted, wrong, loose = who_in(text, b, everyone, scene.elements)
                problems += [f"block {n}: {w}" for w in wrong]
                if loose:
                    warnings.append(f"block {n}: {', '.join(loose)} written without @, so not "
                                    "taken from the elements")
                if len({e.id for e, v in wanted if e.kind == "character"
                        and elements_mod.anchor(e, v) is not None}) > 1:
                    warnings.append(f"block {n}: only the first character with an image follows it; "
                                    "the others come by their words and may look like the "
                                    "first. One character a picture holds best")
                jobs.append((b.id, text, wanted, b.start, by_words(b)))
            if problems:
                raise SceneError("; ".join(problems))
            pkg, new_aspect = _settle_model(scene, aspect, package,
                                            [w for _, _, ws, _, _ in jobs for w in ws],
                                            installed)
            found = scene_file(scene, pkg, everyone)
            file = found["file"]
            if other := file_conflict(found):
                warnings.append(f"{', '.join(other)} {'has' if len(other) == 1 else 'have'} "
                                "an image model file of their own, but a scene's pictures "
                                f"use one: {_file_title(pkg, file)}"
                                + (f" ({found['by']}'s)" if found["by"] else "")
                                + ". The user can pick another in the editor")
        if file and await installed_file(pkg, file) is None:
            warnings.append(f"{file} is not installed in ComfyUI any more: the pictures use "
                            "the default model file")
            file = None
        size = _size_name(pkg, new_aspect)
        dims = pkg.operation(gen_mod.OPERATION).sizes[size]
        usable = await usable_controls(pkg, [w for _, _, ws, _, _ in jobs for w in ws])
        for bid, text, wanted, start_before, words in jobs:
            full, controls, loras, how = _compose(text, wanted, pkg, scene.style, dims, usable,
                                                  words, file)
            reason = place_reason(wanted, how)
            if reason == "shape":
                warnings.append(f"block {_number(scene_id, bid)}: the place goes by its words: "
                                "its image is not the scene's shape (give one nearer the "
                                "scene's shape, or a view of the place that fits)")
            params = _picture_params(pkg, file, loras)
            result = await srv.render_prompt(full, size=size, package=pkg.name,
                                      control=(controls[0] if len(controls) == 1 else
                                               controls or None),
                                      params=params, scene=text,
                                      brought=brought(wanted, pkg.name))
            try:
                summary = json.loads(result[0])
            except (TypeError, ValueError, IndexError):
                summary = {"status": "failed", "error": "the render gave no answer"}
            if summary.get("status") == "running" and summary.get("generation_id"):
                _rendering[(scene_id, bid)] = (summary["generation_id"], text,
                                               [(e.id, v) for e, v in wanted], pkg.name,
                                               start_before, text if prompt is None else None,
                                               words, reason)
            if summary.get("status") != "done":
                made.append({"block": _number(scene_id, bid), "status": summary.get("status"),
                             **({"error": summary["error"]} if summary.get("error") else {}),
                             **({"generation_id": summary["generation_id"]}
                                if summary.get("generation_id") else {})})
                continue
            made.append(_attach(scene_id, bid, summary["generation_id"], text,
                                [(e.id, v) for e, v in wanted], pkg.name, how,
                                start_before=start_before, told=prompt is not None,
                                words=words, reason=reason))
            previews += result[1:2]
        with scenes.lock():
            scene = scenes.load(cfg.data_dir, scene_id)
            left = len(_targets(scene, None, None))
        out: dict[str, Any] = {"status": "done" if any(m["status"] == "done" for m in made)
                               else "running" if any(m["status"] == "running" for m in made)
                               else "failed", "scene_id": scene_id, "model": pkg.name,
                               "size": size, "aspect": new_aspect, "made": made}
        if warnings:
            out["warnings"] = warnings
        if len(targets) > KEYFRAMES_MAX:
            out["more"] = f"{len(targets) - KEYFRAMES_MAX} more wait: call again"
        out["next"] = _keyframe_next(scene, left, made, ctx)
        return [_json(out), *previews]
    except (SceneError, ElementError) as exc:
        return _fail(str(exc))


def _number(scene_id: str, bid: str) -> int | None:
    try:
        scene = scenes.load(_cfg().data_dir, scene_id)
    except SceneError:
        return None
    return next((k for k, b in enumerate(scene.blocks, 1) if b.id == bid), None)


def _attach(scene_id: str, bid: str, gen_id: str, text: str,
            used: list[tuple[str, str | None]], package: str, how: list[str], *,
            start_before: str | None | bool = False,
            plan: str | None = None, wanted_only: bool = False,
            told: bool = False, words: set[str] | None = None,
            reason: str | None = None) -> dict[str, Any]:
    """Put a finished keyframe on its block, unless the block changed meanwhile."""
    cfg = _cfg()
    with elements_mod.lock(), scenes.lock():
        scene = scenes.load(cfg.data_dir, scene_id)
        target = next((b for b in scene.blocks if b.id == bid), None)
        if target is None or target.kind != "gen":
            return {"block": None, "status": "dropped", "generation_id": gen_id,
                    "note": "the block was taken out meanwhile"}
        if wanted_only and not scenes.wants_picture(target):
            return {"block": scene.blocks.index(target) + 1, "status": "dropped",
                    "generation_id": gen_id,
                    "note": "the block got a picture of the user's meanwhile; this one is "
                            "kept aside"}
        if start_before is not False and target.start != start_before or (
                plan is not None and scenes.picture_text(target) != plan.strip()):
            return {"block": scene.blocks.index(target) + 1, "status": "dropped",
                    "generation_id": gen_id,
                    "note": "the block got another start picture meanwhile; this one is kept "
                            "aside"}
        records = []
        for entry_id, variant in used:
            try:
                entry = elements_mod.load(cfg.data_dir, entry_id)
            except ElementError:
                continue
            records.append({"id": entry_id, "variant": variant,
                            "hash": elements_mod.used_hash(cfg.data_dir, entry, variant, package),
                            **({"words": True} if entry_id in (words or set())
                               and entry.kind == "place" else {})})
            if entry_id not in scene.elements:
                scene.elements.append(entry_id)
        target.start = gen_id
        if target.picture != "elements" or (target.start_plan or "").strip() or told:
            # The assistant's plan (or a prompt given for this picture) is what it shows.
            # A picture made from the block's own text leaves the text where it is.
            target.start_plan = text
        target.keyframes = [*target.keyframes[-7:], scenes.Keyframe(
            generation_id=gen_id, text=text, package=package, used=records,
            place_words=reason)]
        # Made by the server, not a change the editor could conflict with: the version
        # stays, so a page with edits not yet saved keeps them (it takes the picture in).
        scenes.save(cfg.data_dir, scene)
        n = scene.blocks.index(target) + 1
    return {"block": n, "status": "done", "generation_id": gen_id, "elements": how}


async def _collect_rendering(scene_id: str, made: list[dict[str, Any]],
                             previews: list[Any]) -> None:
    """Keyframes of this scene that were still rendering when an earlier call ended:
    the finished ones go on their blocks."""
    for (sid, bid), (gen_id, text, used, package, start_before, plan, words, reason) in list(
            _rendering.items()):
        if sid != scene_id:
            continue
        result = await srv.get_generation(gen_id)
        try:
            told = json.loads(result[0])
        except (TypeError, ValueError, IndexError):
            told = {"status": "error", "error": "no answer"}
        status = told.get("status")
        if status not in ("done", "failed"):
            # Still rendering, or ComfyUI did not answer this time: asked again later.
            made.append({"block": _number(scene_id, bid), "status": "running",
                         "generation_id": gen_id,
                         **({"error": told["error"]} if told.get("error") else {})})
            continue
        _rendering.pop((sid, bid), None)
        if status == "done":
            made.append(_attach(scene_id, bid, gen_id, text, used, package,
                                ["made in the earlier call"], start_before=start_before,
                                plan=plan, told=plan is None, words=words, reason=reason))
            previews += result[1:2]
        else:
            made.append({"block": _number(scene_id, bid), "status": "failed",
                         "generation_id": gen_id, "error": told.get("error")})


def _keyframe_next(scene: Scene, left: int, made: list[dict[str, Any]],
                   ctx: Context | None) -> str:
    if any(m["status"] == "running" for m in made):
        return ("A picture is still rendering: tell the user and stop. The next "
                "scene_keyframe call (no block) puts it on its block when it is done.")
    if left:
        return (f"{left} block(s) still wait for a picture: call scene_keyframe again "
                "(no block) for them.")
    starts = [b.start for b in scene.blocks if b.kind == "gen" and b.keyframes and b.start]
    if scene_server._editor_shown(ctx):
        return ("The pictures are in the editor, on their blocks: say so in a sentence. The "
                "user changes one there or asks you (scene_keyframe with that block); "
                "generating the video is as get_scene says.")
    if starts and srv._offers_pages(ctx):
        return (f"Call show_images with {json.dumps(starts)}, labelled with the block "
                "numbers, and ask whether to generate the video or change a picture "
                "(scene_keyframe with that block).")
    if len(starts) >= 2:
        return (f"Show them with make_board {starts}, labelled with the block numbers, "
                "and ask whether to generate the video or change a picture "
                "(scene_keyframe with that block).")
    return "Show the picture and ask whether to generate the video or change it."


def keyframe_stale(scene: Scene, block: scenes.Block) -> str | None:
    """Why the block's start picture no longer matches the elements, if it does not."""
    why = stale_reasons(block, scene.elements, scene_model(scene))
    return "; ".join(text for _, _, text in why) or None


def scene_model(scene: Scene, everyone: list[Entry] | None = None
                ) -> tuple[str, str, str] | None:
    """(package, file, how it is shown) the scene's next picture would be drawn with,
    for telling a picture made with another file; None before its first picture."""
    pkg = srv.image_packages().get(scene.image_model or "")
    if pkg is None:
        return None
    file = scene_file(scene, pkg, everyone)["file"] or srv.model_file(pkg)
    return (pkg.name, file, _file_title(pkg, file)) if file else None


def stale_reasons(block: scenes.Block, in_scene: list[str] | None = None,
                  model_now: tuple[str, str, str] | None = None
                  ) -> list[tuple[str, str | None, str]]:
    """Why the block's start picture no longer matches what it is made from: (code,
    entry name or None, in words). Codes: "changed" (an element was changed), "gone"
    (taken out of the elements), "who" (someone put in or taken out of the block, or wearing
    another look), "where" (a place now goes by its words, or by its picture again),
    "text" (what the picture shows changed), "model" (made with another image model
    file than the scene's pictures use now: `model_now`, from scene_model)."""
    if not block.keyframes or not block.start:
        return []
    kf = next((k for k in reversed(block.keyframes) if k.generation_id == block.start), None)
    if kf is None:
        return []
    data_dir = _cfg().data_dir
    out: list[tuple[str, str | None, str]] = []
    if model_now is not None and kf.package == model_now[0]:
        gen = _gen(kf.generation_id)
        # A picture made with the package's own file has no `model` in its params.
        used = srv._render_model(srv.image_packages()[model_now[0]], gen.params) \
            if gen is not None else None
        made = used[1] if used else None
        if made and made != model_now[1]:
            said = f"made with another image model (the scene's pictures now use {model_now[2]})"
            out.append(("model", model_now[2], said))
    used_ids = {u.get("id"): u.get("variant") for u in kf.used}
    used_words = {u.get("id") for u in kf.used if u.get("words")}
    names: dict[str, str] = {}
    kinds: dict[str, str] = {}
    for used in kf.used:
        try:
            entry = elements_mod.load(data_dir, used["id"])
        except ElementError:
            out.append(("gone", None, "an entry it used is gone from the elements"))
            continue
        names[entry.id] = entry.name
        kinds[entry.id] = entry.kind
        if elements_mod.used_hash(data_dir, entry, used.get("variant"), kf.package) != used.get("hash"):
            out.append(("changed", entry.name, f"{entry.name} changed"))
    if scenes.picture_text(block) != kf.text.strip():
        out.append(("text", None, "its text changed" if block.picture == "elements"
                    and not (block.start_plan or "").strip() else "its start_plan changed"))
    else:
        # Who the editor put in, against who the picture was made with. Someone the
        # text names with @ is in either way (the text did not change).
        mentioned = {elements_mod.fold(n) for n, _, _ in elements_mod.mentions(kf.text)}
        for w in block.who:
            try:
                entry = elements_mod.load(data_dir, w.id)
            except ElementError:
                continue
            # A look taken off the entry since is its usual look, as the picture takes it.
            variant = w.variant if w.variant in entry.variants else None
            if entry.kind == "place" and w.words:
                variant = None
            if entry.kind == "place" and w.id in used_ids and (
                    (used_ids[w.id] or None) != variant or w.words != (w.id in used_words)):
                out.append(("where", entry.name, f"{entry.name}'s view or framing changed"))
            elif w.id not in used_ids or (used_ids[w.id] or None) != variant:
                out.append(("where" if entry.kind == "place" else "who", entry.name,
                            f"{entry.name} was put in or changed look"))
        who_ids = {w.id for w in block.who}
        for uid in used_ids:
            if uid not in who_ids and uid in names and elements_mod.fold(names[uid]) not in mentioned \
                    and not (in_scene and uid in in_scene and written(kf.text, names[uid])):
                out.append(("where" if kinds.get(str(uid)) == "place" else "who", names[uid],
                            f"{names[uid]} was taken out"))
    return out


# --- pictures the editor asks for --------------------------------------------------------
# The editor's "Generate image" (scene_edit action "picture") puts a block here; a thread
# per scene makes them one at a time, waits for each and puts it on its block. What is
# waiting or being drawn is in memory only: after a restart the button is pressed again.

_pic_lock = threading.Lock()
_pic_queue: dict[str, list[str]] = {}
_pic_busy: set[str] = set()
#: (scene, block) whose picture is being made now, by the editor's thread or the
#: scene's generation: one at a time, so two never race to the block's start.
_pic_inflight: set[tuple[str, str]] = set()
_pic_errors: dict[tuple[str, str], str] = {}
#: How long one picture is waited for, in seconds, and how often it is asked about.
PICTURE_WAIT = 900.0
PICTURE_STEP = 2.0


def drawing(scene_id: str) -> list[str]:
    """The blocks of the scene whose picture is waiting or being drawn."""
    with _pic_lock:
        now = [bid for sid, bid in _pic_inflight if sid == scene_id]
        return now + [bid for bid in _pic_queue.get(scene_id, []) if bid not in now]


def picture_error(scene_id: str, block_id: str) -> str | None:
    return _pic_errors.get((scene_id, block_id))


def ask_picture(scene_id: str, block_id: str) -> None:
    """Draw the block's start picture in the background (again, with a new seed, when it
    has one). Asking for a block already waiting or being drawn does nothing."""
    with _pic_lock:
        _pic_errors.pop((scene_id, block_id), None)
        queue = _pic_queue.setdefault(scene_id, [])
        if block_id not in queue and (scene_id, block_id) not in _pic_inflight:
            queue.append(block_id)
        if scene_id in _pic_busy:
            return
        _pic_busy.add(scene_id)
    threading.Thread(target=_pic_worker, args=(scene_id,), daemon=True,
                     name=f"pictures {scene_id}").start()


def _pic_worker(scene_id: str) -> None:
    while True:
        with _pic_lock:
            queue = _pic_queue.get(scene_id) or []
            if not queue:
                _pic_queue.pop(scene_id, None)
                _pic_busy.discard(scene_id)
                return
            # Left at the head of the queue until it is drawn: asked again meanwhile (a
            # second click before the page knows), it is not drawn twice.
            bid = queue[0]
        try:
            out = asyncio.run(make_picture(scene_id, bid))
            if out.get("status") == "failed":
                _pic_errors[(scene_id, bid)] = out.get("error") or "the picture failed"
        except Exception as exc:  # one block's failure does not stop the others
            if not isinstance(exc, (SceneError, ElementError)):
                logger.exception("picture of block %s of %s", bid, scene_id)
            _pic_errors[(scene_id, bid)] = str(exc) or type(exc).__name__
        finally:
            with _pic_lock:
                left = _pic_queue.get(scene_id) or []
                if left and left[0] == bid:
                    left.pop(0)


async def make_picture(scene_id: str, bid: str,
                       stop: Callable[[], bool] | None = None) -> dict[str, Any]:
    """Make one block's start picture from its text, who is in it and the scene's style,
    wait for it and put it on the block. Never holds the scene while ComfyUI works.
    "busy" when it is being made already; `stop` is asked while it is waited for."""
    key = (scene_id, bid)
    with _pic_lock:
        if key in _pic_inflight:
            return {"status": "busy"}
        _pic_inflight.add(key)
    try:
        return await _make_picture(scene_id, bid, stop)
    finally:
        with _pic_lock:
            _pic_inflight.discard(key)


async def _make_picture(scene_id: str, bid: str,
                        stop: Callable[[], bool] | None) -> dict[str, Any]:
    cfg = _cfg()
    installed = await srv.available()
    with scenes.lock():
        scene = scenes.load(cfg.data_dir, scene_id)
        b = next((x for x in scene.blocks if x.id == bid), None)
        if b is None or b.kind != "gen":
            return {"status": "dropped", "note": "the block was taken out"}
        n = scene.blocks.index(b) + 1
        if not scenes.wants_picture(b):
            return {"status": "dropped", "note": "the block starts at another picture"}
        if b.joined and n > 1:
            raise SceneError(f"block {n} continues the block before: cut the seam to start "
                             "it from a picture")
        text = scenes.picture_text(b)
        if not text:
            raise SceneError(f"block {n}: write what happens first")
        everyone = elements_mod.entries(cfg.data_dir)
        wanted, wrong, _ = who_in(text, b, everyone, scene.elements)
        if wrong:
            raise SceneError("; ".join(wrong))
        words = by_words(b)
        pkg, aspect = _settle_model(scene, None, None, wanted, installed)
        file = scene_file(scene, pkg, everyone)["file"]
    file = await installed_file(pkg, file)
    size = _size_name(pkg, aspect)
    dims = pkg.operation(gen_mod.OPERATION).sizes[size]
    full, controls, loras, how = _compose(text, wanted, pkg, scene.style, dims,
                                          await usable_controls(pkg, wanted), words, file)
    result = await srv.render_prompt(full, size=size, package=pkg.name,
                              control=(controls[0] if len(controls) == 1 else controls or None),
                              params=_picture_params(pkg, file, loras), scene=text,
                              brought=brought(wanted, pkg.name))
    summary = _summary(result)
    gen_id = summary.get("generation_id")
    deadline = time.monotonic() + PICTURE_WAIT
    while summary.get("status") == "running" and gen_id and time.monotonic() < deadline:
        if stop is not None and stop():
            return {"status": "stopped"}
        await asyncio.sleep(PICTURE_STEP)
        summary = _summary(await srv.get_generation(gen_id))
        summary.setdefault("generation_id", gen_id)
    if summary.get("status") != "done" or not gen_id:
        return {"status": "failed", "error": summary.get("error") or "the picture is not done"}
    return _attach(scene_id, bid, gen_id, text, [(e.id, v) for e, v in wanted], pkg.name, how,
                   wanted_only=True, words=words, reason=place_reason(wanted, how))


def _summary(result: list[Any]) -> dict[str, Any]:
    try:
        out = json.loads(result[0])
    except (TypeError, ValueError, IndexError):
        return {"status": "failed", "error": "the render gave no answer"}
    return out if isinstance(out, dict) else {"status": "failed", "error": "no answer"}


def shown_package(scene: Scene, everyone: list[Entry] | None = None) -> ModelPackage | None:
    """The image package the scene's next picture would most likely take, without asking
    ComfyUI: the scene's, else its elements', else the first installed, as last told."""
    known = srv.image_packages()
    installed = srv.last_available()
    if installed is not None:
        known = {n: p for n, p in known.items() if n in installed}
    by_id = {e.id: e for e in everyone} if everyone is not None else None
    order = [scene.image_model]
    for entry_id in scene.elements:
        if by_id is not None:
            order.append(by_id[entry_id].made_with if entry_id in by_id else None)
            continue
        try:
            order.append(elements_mod.load(_cfg().data_dir, entry_id).made_with)
        except ElementError:
            continue
    return next((known[n] for n in order if n and n in known), None) \
        or next(iter(known.values()), None)


def picture_with(scene: Scene, everyone: list[Entry] | None = None) -> dict[str, Any] | None:
    """The image model and size the scene's next picture is made with, for the editor
    to say under its button, without asking ComfyUI: the scene's model, else the first
    image package (what a first picture would most likely take). {"none": True} when
    ComfyUI, last asked, had no image model: the editor offers no picture to draw."""
    known = srv.image_packages()
    installed = srv.last_available()
    if installed is not None and not any(n in installed for n in known):
        return {"none": True}
    pkg = shown_package(scene, everyone)
    if pkg is None:
        return None
    try:
        dims = pkg.operation(gen_mod.OPERATION).sizes[_size_name(pkg, _aspect(scene, None))]
    except (KeyError, SceneError):
        return None
    found = scene_file(scene, pkg, everyone)
    used = found["file"] or srv.model_file(pkg)
    follow = modelpkg.follows(pkg).get("place")
    on_file = srv.file_controls(pkg, used)
    out: dict[str, Any] = {
        "model": _file_title(pkg, used),
        "size": f"{dims[0]} \u00d7 {dims[1]}",
        "follows_place": follow is not None and (on_file is None or follow.control in on_file),
        # On such a model (krea2) the place follows its picture only with a
        # character that follows theirs: the page says so on a block without one.
        "place_needs_character": modelpkg.place_needs_character(pkg)}
    if found["by"]:
        out["by"] = found["by"]
    if found["chosen"]:
        out["chosen"] = True
    if file_conflict(found) or (found["chosen"] and found["choices"]):
        # Who has a file of their own, for the editor to offer each one in a click.
        seen: set[str] = set()
        out["choices"] = []
        for c in found["choices"]:
            if c["file"] not in seen:
                seen.add(c["file"])
                out["choices"].append({"name": c["name"], "file": c["file"],
                                       "title": _file_title(pkg, c["file"])})
        out["file"] = found["file"]
    return out
