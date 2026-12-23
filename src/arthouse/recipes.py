"""A style's recipe: the image model file, the LoRAs and the values a picture that came out
well was made with, kept to make other pictures the same way.

The recipe is a style of the elements (`arthouse.elements.Recipe`) and goes into a
`render` by its @Name. `take` reads it from a picture arthouse made; `Use` decides what
of it a render takes. The values belong to the model file: with another file the
recipe's steps and cfg would be wrong, so they go in together or not at all.

Not the values kept with one model file for every render (`arthouse.profiles`).
"""
from __future__ import annotations

import dataclasses
import json
from typing import Any

from arthouse import elements as elements_mod
from arthouse import pages
from arthouse import server as srv
from arthouse.elements import ElementError, Entry, Lora, Recipe
from arthouse.modelpkg import ModelPackage
from arthouse.render import generate as gen_mod
from arthouse.render import library
from arthouse.render.client import ComfyError

#: The render param that holds a picture's LoRAs.
LORAS = "loras"


# --- taken from a picture ----------------------------------------------------------------

@dataclasses.dataclass
class Taken:
    recipe: Recipe
    loras: list[Lora]
    notes: list[str]
    #: The image it was taken from: the style's cover.
    image: gen_mod.Generation


def _same(one: str, other: str) -> bool:
    """Whether two names are of one file, whatever the case and the slashes."""
    return srv._plain(one) == srv._plain(other)


def _made_by_model(gen: gen_mod.Generation) -> gen_mod.Generation:
    """The render an image comes from: itself, or the one at the start of its edits."""
    seen: set[str] = set()
    one: gen_mod.Generation | None = gen
    while one is not None and one.id not in seen:
        if one.operation == gen_mod.OPERATION and not one.workflow:
            return one
        seen.add(one.id)
        one = gen_mod.load_generation(srv.settings().generations_dir, one.source_id) \
            if one.source_id else None
    raise ElementError(f"'{gen.id}' has no recipe to keep: arthouse did not make it with an "
                       "image model, so it does not know its LoRAs and values")


def _with_lora(everyone: list[Entry], package: str, name: str) -> list[Entry]:
    """The characters, places and things that have the LoRA."""
    return [e for e in everyone if e.kind != "style" and any(
        lo.package == package and _same(lo.name, name)
        for lo in [*e.loras, *(x for v in e.variants.values() for x in v.loras)])]


def _owner(made: gen_mod.Generation, name: str, everyone: list[Entry]) -> str | None:
    """Whose LoRA it is, when a character, a place or a thing brought it to the picture:
    as the render noted it, else (a picture made before renders did) from who was in it."""
    if made.brought is not None:
        by = [one for one in made.brought
              if any(_same(lora, name) for lora in one.get("loras") or [])]
        return None if any(one.get("kind") == "style" for one in by) else \
            next((str(one.get("name")) for one in by), None)
    there, _ = elements_mod.resolve(" ".join(made.elements or []), everyone, strict=False)
    return next((e.name for e in _with_lora([e for e, _ in there], made.model, name)), None)


def _trigger(pkg: ModelPackage, name: str, prompt: str, everyone: list[Entry]
             ) -> tuple[str, bool]:
    """The words that call a LoRA up, as the picture's prompt had them, and whether its
    page says it is of a character: from a style that has it, else from its page."""
    text = prompt.casefold()
    for e in everyone:
        for lo in e.loras if e.kind == "style" else ():
            if lo.package == pkg.name and _same(lo.name, name) \
                    and lo.trigger and lo.trigger.casefold() in text:
                return lo.trigger, False
    folder = _lora_folder(pkg)
    key = srv._page_key(folder, name) if folder else None
    page = (pages.kept(srv.settings().data_dir, key) if key else None) or {}
    words = [w for w in pages.fields(page.get("trained_words") or [])
             if len(w.split()) <= 4 and w.casefold() in text]
    return ", ".join(words), "character" in {str(t).casefold() for t in page.get("tags") or []}


def _lora_folder(pkg: ModelPackage) -> str | None:
    return next((e.folder for e in pkg.library.values()
                 if e.insert is not None and e.param == LORAS), None)


def take(gen: gen_mod.Generation, everyone: list[Entry]) -> Taken:
    """The recipe of a finished image. The LoRAs of the characters, places and things in
    it stay with them: they would come back in every picture made with the recipe."""
    made = _made_by_model(gen)
    pkg = srv.image_packages().get(made.model)
    if pkg is None:
        raise ElementError(f"'{made.model}', which made this image, is not here any more")
    notes: list[str] = []
    if made.id != gen.id:
        notes.append("the image was changed after it was made: the recipe has how the first "
                     "one was made, not the changes")
    param = srv.model_param(pkg)
    params = pkg.operation(gen_mod.OPERATION).params
    file = made.params.get(param) if param else None
    if param and not isinstance(file, str):
        raise ElementError(f"'{made.id}' does not say which model file made it (an old "
                           "image): make it again, and keep the recipe of the new one")
    values = {k: v for k, v in made.params.items() if k in params and k != param}
    loras: list[Lora] = []
    links: dict[str, str] = {}
    folder = _lora_folder(pkg)
    for item in made.params.get(LORAS) or []:
        name, strength = item["name"], float(item.get("strength", 1.0))
        if strength == 0:
            continue
        if owner := _owner(made, name, everyone):
            notes.append(f"left out: LoRA {name}, which is {owner}'s")
            continue
        trigger, of_character = _trigger(pkg, name, made.prompt, everyone)
        whose = [e.name for e in _with_lora(everyone, pkg.name, name)]
        if of_character or whose:
            why = f"is also {whose[0]}'s" if whose else "is of a character, says its page"
            notes.append(f"LoRA {name} {why}: it will be in every "
                         "picture made with the recipe. Ask the user whether it should; "
                         "update with lora strength 0 takes it off")
        loras.append(Lora(package=pkg.name, name=name, strength=strength, trigger=trigger))
        if folder and (link := srv._link_of(pkg, folder, name)):
            links[name] = link
    if isinstance(file, str):
        model = next(e for e in pkg.library.values() if e.param == param)
        if link := srv._link_of(pkg, model.folder, file):
            links[file] = link
    # At cfg 1 the model does not read the negative prompt.
    cfg = values.get("cfg")
    reads = pkg.negative and not (isinstance(cfg, (int, float)) and cfg <= 1)
    if made.control:
        notes.append("the image also followed another image, which is not in the recipe")
    repeat = {"prompt": made.prompt, "negative_prompt": made.negative_prompt or None,
              "seed": made.seed, "size": made.size, "package": made.model,
              "params": made.params, "control": made.control}
    return Taken(Recipe(package=pkg.name, file=file, params=values,
                        negative=(made.negative_prompt or "").strip() if reads else "",
                        links=links, repeat={k: v for k, v in repeat.items() if v is not None}),
                 loras, notes, gen)


# --- in a render -------------------------------------------------------------------------

def of(entry: Entry) -> Recipe | None:
    return entry.recipe if entry.kind == "style" else None


@dataclasses.dataclass
class Use:
    """What a render takes from the recipes its prompt names."""
    params: dict[str, Any]
    negative: str | None
    notes: list[str]


def use(wanted: list[tuple[Entry, str | None]], pkg: ModelPackage, asked: dict[str, Any]
        ) -> Use:
    """The model file and values of one recipe, under what the call asked for: the first
    for this package, or with a model file in the call the first made with that file (none
    is: no recipe's values go in)."""
    notes: list[str] = []
    param = srv.model_param(pkg)
    named = asked.get(param) if param else None
    here: list[tuple[Entry, Recipe]] = []
    for entry, _ in wanted:
        recipe = of(entry)
        if recipe is None:
            continue
        if recipe.package == pkg.name:
            here.append((entry, recipe))
        else:
            notes.append(f"{entry.name} is a recipe for {recipe.package}: on {pkg.name} only "
                         "its words go in")
    lead = next(((e, r) for e, r in here if not named or _same(r.file or "", str(named))), None)
    if lead is None:
        notes += [f"with {named} the steps, cfg and such of {e.name} stay out: they are for "
                  f"{r.file}" for e, r in here]
        return Use(dict(asked), None, notes)
    entry, recipe = lead
    notes += [f"{e.name} brings its words and LoRAs; the model file and the values are "
              f"{entry.name}'s" for e, _ in here if e.id != entry.id]
    known = pkg.operation(gen_mod.OPERATION).params
    if gone := [k for k in recipe.params if k not in known]:
        notes.append(f"{pkg.name} has no {', '.join(gone)} any more: left out of {entry.name}")
    params = {**{k: v for k, v in recipe.params.items() if k in known}, **asked}
    if param and recipe.file:
        params[param] = named or recipe.file
        for other, _ in wanted:
            own = other.models.get(pkg.name) if other.kind == "character" else None
            if own and not _same(own, str(params[param])):
                notes.append(f"{other.name}'s own model file ({own}) is not used: the "
                             "recipe's is")
    return Use(params, recipe.negative or None, notes)


async def check_files(wanted: list[tuple[Entry, str | None]], pkg: ModelPackage,
                      params: dict[str, Any]) -> None:
    """Refuse a render whose elements bring a file ComfyUI does not have, with what the
    user can do: ComfyUI's own error says neither whose file it is nor how to go on. A
    folder that cannot be listed is let through."""
    param = srv.model_param(pkg)
    lacking: list[str] = []
    linked: list[bool] = []
    names: list[str] = []
    instead: list[str] = []     # what to send to go on without them
    off: list[dict[str, Any]] = []

    def note(entry: Entry, what: str, file: str) -> None:
        recipe = of(entry)
        link = recipe.links.get(file) if recipe else None
        lacking.append(f"{what} {file} ({link or 'no download link is known'})")
        linked.append(bool(link))
        if entry.name not in names:
            names.append(entry.name)

    for kind in pkg.library.values():
        if kind.param not in (param, LORAS):
            continue
        try:
            files = await srv._entry_files(kind)
        except (ComfyError, ValueError, OSError):  # not there, or no such folder
            continue
        if kind.param == param:
            using = str(params.get(param) or "")
            if library.file_installed(files, using):
                continue
            for entry, _ in wanted:
                recipe = of(entry)
                if recipe and recipe.package == pkg.name and _same(recipe.file or "", using):
                    note(entry, "the model file", using)
                    usual = srv.model_file((await srv.active_package(package=pkg.name))[0])
                    there = usual and library.file_installed(files, usual)
                    instead.append(f"params.model {json.dumps(usual)}" if there else
                                   "an installed file (list_library) in params.model")
                    instead[-1] += ", and the recipe's steps and cfg then stay out"
                    break
            continue
        used = [str(lo.get("name")) for lo in params.get(LORAS) or [] if isinstance(lo, dict)]
        for entry, variant in wanted:
            for lo in elements_mod.loras_for(entry, pkg.name, variant):
                if any(_same(lo.name, name) for name in used) \
                        and not library.file_installed(files, lo.name):
                    used = [name for name in used if not _same(lo.name, name)]
                    note(entry, "the LoRA", lo.name)
                    off.append({"name": lo.name, "strength": 0})
    if off:
        instead.append(f"{json.dumps(off, ensure_ascii=False)} in params.loras")
    if lacking:
        install = ("with install_file and its link" if all(linked) else
                   "with install_file and its link; for one with no link, ask where it came from")
        raise ElementError(
            f"nothing was rendered: {' and '.join(names)} needs files that are not installed in "
            f"ComfyUI any more: {'; '.join(lacking)}. Tell the user, and ask which: install "
            f"them again ({install}), or make this picture without them (render again with "
            f"{'; and '.join(instead)}). Do not choose for them.")
