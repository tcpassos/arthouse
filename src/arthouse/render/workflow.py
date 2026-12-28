"""A workflow run by name: check the inputs, fill the graph, submit, collect the file.

`generate.py` runs the image workflow the image tools are built on. This module runs
the other workflows a package declares (the ones with an `output`), for `run_workflow`.
The caller sends a flat map of inputs; everything wrong with it is found before
ComfyUI hears of the call and is reported at once, with the corrected call when the
server can write it.
"""
from __future__ import annotations

import asyncio
import copy
import json
import logging
import math
import re
import secrets
import time
from collections.abc import Awaitable, Callable, Collection, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image
from pydantic import ValidationError

from arthouse import video
from arthouse.modelpkg import (
    MEDIA,
    ModelPackage,
    Operation,
    PackageError,
    ParamSpec,
    targets,
)
from arthouse.render import library, runinfo, slots, technique
from arthouse.render.client import (
    ComfyClient,
    ComfyExecutionFailed,
    ComfyLost,
    ComfyTimeout,
)
from arthouse.render.generate import (
    AUDIO_TYPES,
    POSE,
    VIDEO_TYPES,
    Generation,
    RenderInputError,
    kind_of,
    kind_of_file,
    load_generation,
    new_generation_id,
    random_seed,
    replace_file,
    save_generation,
)

logger = logging.getLogger(__name__)

TOOL = "run_workflow"
#: A kind of file as a message names it.
A_KIND = {"image": "an image", "video": "a video", "audio": "an audio"}
#: A model file among a run's values: what the time one run took is compared by.
_MODEL_SUFFIXES = (".safetensors", ".gguf")
#: The inputs a workflow takes through its `slots`, by the name the caller uses.
_SLOT_INPUTS = {"prompt": "positive", "negative_prompt": "negative", "seed": "seed"}


class InputProblems(RenderInputError):
    """Everything wrong with one call, and the call to send in its place."""

    def __init__(self, problems: list[str], send: dict[str, Any] | None = None) -> None:
        super().__init__("; ".join(problems))
        self.problems = problems
        self.send = send


def inputs_of(pkg: ModelPackage, name: str) -> dict[str, ParamSpec]:
    """Every input one workflow takes, by the name the caller uses: the ones its slots
    give it (prompt, seed, size), the package's params that apply, then its own."""
    op = pkg.workflows()[name]
    found: dict[str, ParamSpec] = {}
    if "positive" in op.slots:
        found["prompt"] = ParamSpec(type="text", required=True)
    if "negative" in op.slots:
        found["negative_prompt"] = ParamSpec(type="text")
    if "seed" in op.slots:
        found["seed"] = ParamSpec(type="int", min=0, help="Omit for a random one.")
    if op.sizes:
        found["size"] = ParamSpec(default=next(iter(op.sizes)), allowed=list(op.sizes))
    return {**found, **pkg.workflow_params(name)}


#: How many files one call may stack on a workflow.
MAX_STACK = 4


def stacks_of(pkg: ModelPackage) -> dict[str, Any]:
    """The list inputs every workflow of a package takes (its LoRAs), by input name."""
    return {entry.param: entry for entry in pkg.library.values() if entry.insert is not None}


def describe_stack(name: str, entry: Any) -> str:
    return (f'{name}: a list of up to {MAX_STACK} {{"name", "strength"}}, names from '
            f"`list_library`. Strength defaults to {entry.strength_default:g}. Omit to use none.")


def offered(pkg: ModelPackage, object_info: dict[str, Any]) -> dict[str, list[str]]:
    """The files ComfyUI offers for each list input, as its loader node lists them."""
    found: dict[str, list[str]] = {}
    for name, entry in stacks_of(pkg).items():
        declared = (object_info.get(entry.insert.class_type) or {}).get("input") or {}
        options = _options({**(declared.get("required") or {}),
                            **(declared.get("optional") or {})}.get(entry.insert.name_input))
        if options is not None:
            found[name] = [str(option) for option in options]
    return found


def describe(name: str, spec: ParamSpec, preferred: Any = None) -> str:
    """One line on an input: its type, its limits, its default (`preferred`, the value
    a call that leaves it out gets where it can run, in place of the default)."""
    if spec.voice_sample:
        what = ("@Name of a character of the elements who has a voice, or the generation_id "
                "of the audio that is the voice")
    elif spec.type in MEDIA:
        what = f"the generation_id of {A_KIND[spec.type]}"
    elif spec.allowed:
        what = "one of " + ", ".join(str(one) for one in spec.allowed)
    elif spec.min is not None and spec.max is not None:
        what = f"{spec.type} from {spec.min:g} to {spec.max:g}"
    elif spec.min is not None:
        what = f"{spec.type}, {spec.min:g} or more"
    elif spec.max is not None:
        what = f"{spec.type}, {spec.max:g} or less"
    else:
        what = str(spec.type)
    line = f"{name}: {what}"
    if spec.required:
        line += ", required"
    elif preferred is not None:
        line += f", default {preferred} where it can run, else {spec.default}"
    elif spec.default is not None:
        line += f", default {spec.default}"
    return f"{line}. {spec.help}" if spec.help else line


def _number(spec: ParamSpec, value: Any) -> int | float:
    if isinstance(value, str):
        try:
            value = float(value)
        except ValueError:
            value = None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("it takes a number")
    if spec.type == "int":
        if value != int(value):
            raise ValueError("it takes a whole number")
        return int(value)
    return float(value)


def value_of(name: str, spec: ParamSpec, value: Any) -> tuple[Any, str | None]:
    """The value as the workflow takes it, and a note when it had to be changed.
    Raises ValueError with the reason it cannot be used."""
    if spec.type == "bool":
        if not isinstance(value, bool):
            raise ValueError("it takes true or false")
        return value, None
    if spec.type in ("int", "float"):
        number = _number(spec, value)
        if spec.allowed:
            if number not in spec.allowed:
                raise ValueError("it takes one of " + ", ".join(str(one) for one in spec.allowed))
            return number, None
        limit = (spec.min if spec.min is not None and number < spec.min
                 else spec.max if spec.max is not None and number > spec.max else None)
        if limit is None:
            return number, None
        limit = int(limit) if spec.type == "int" else float(limit)
        note = f"{name}: {number:g} is outside its range, used {limit:g}."
        return limit, f"{note} {spec.help}" if spec.help else note
    if not isinstance(value, str):
        raise ValueError("it takes text")
    text = value.strip()
    if spec.allowed:
        match = next((one for one in spec.allowed if one.casefold() == text.casefold()), None)
        if match is None:
            raise ValueError("it takes one of " + ", ".join(spec.allowed))
        return match, None
    if not text or text == "..." or text.startswith("<"):
        raise ValueError("it takes the real text, not a placeholder")
    return value, None


def _over_limit(spec: ParamSpec, gen: Generation) -> str | None:
    """Why a video or an audio is not one this input takes, going by the limits it
    declares."""
    if spec.type not in ("video", "audio"):
        return None
    if gen.duration_seconds is None and spec.type == "audio" and (
            spec.min_seconds or spec.max_seconds or spec.within):
        return "has no length arthouse could read, and this input needs it"
    if spec.min_seconds and gen.duration_seconds and gen.duration_seconds < spec.min_seconds:
        return (f"is {gen.duration_seconds:g} seconds long, and this input takes "
                f"{spec.min_seconds:g} or more")
    if spec.max_seconds and (gen.duration_seconds or 0) > spec.max_seconds:
        return (f"is {gen.duration_seconds:g} seconds long, and this input takes up to "
                f"{spec.max_seconds:g}")
    if spec.fps and gen.fps and abs(gen.fps - spec.fps) > 0.01:
        return f"runs at {gen.fps:g} frames a second, and this input takes {spec.fps:g}"
    if spec.max_side and max(gen.width, gen.height) > spec.max_side:
        return (f"is {gen.width}x{gen.height}, and this input takes up to "
                f"{spec.max_side} on the longer side")
    if spec.transcript_slot is not None and not gen.transcript:
        return "comes with no record of the words it says, and this input needs them"
    return None


def check(pkg: ModelPackage, name: str, inputs: dict[str, Any] | None, *,
          lookup: Callable[[str], Generation | None],
          recent: Callable[[str], list[str]],
          files: dict[str, list[str]] | None = None) -> tuple[dict[str, Any], list[str]]:
    """The inputs of one call, checked: (values to run with, notes for the caller).

    `lookup` finds a generation by id, and the voice of a character by its mention
    (raising ValueError with why it has none); `recent` lists the ids of the finished media of
    one kind, newest first; `files` holds what ComfyUI offers for each list input,
    when it is known. Raises InputProblems naming every problem at once."""
    specs = inputs_of(pkg, name)
    workflow = f"{pkg.name}.{name}"
    if not isinstance(inputs, dict):
        inputs = {}
    problems: list[str] = []
    values: dict[str, Any] = {}
    notes: list[str] = []
    waiting: str | None = None
    #: Set when no corrected call can be written: without a refused optional input, say, it
    #: would run and make something else.
    unsendable = False

    stacks = stacks_of(pkg)
    # A video made by this package is continued with what made it, unless the call
    # says otherwise: its LoRAs and the values of its recipe.
    source = next((gen for key, spec in specs.items()
                   if spec.type == "video" and isinstance(inputs.get(key), str)
                   and not inputs[key].startswith("@") and (gen := lookup(inputs[key])) is not None
                   and gen.workflow and gen.model == pkg.name), None)
    files_of = {param for entry in pkg.library.values() if entry.insert is None
                for param in (entry.param, entry.pair) if param}
    kept: list[str] = []
    #: The inputs given as a character's mention: a corrected call says it that way.
    mentioned: dict[str, str] = {}
    unknown = sorted(set(inputs) - set(specs) - set(stacks))
    if unknown:
        problems.append(f"{workflow} has no input named {', '.join(unknown)}. Its inputs: "
                        + "; ".join([describe(key, spec) for key, spec in specs.items()]
                                    + [describe_stack(key, entry)
                                       for key, entry in stacks.items()]))
    for key, entry in stacks.items():
        paired = isinstance(entry.insert.into, list)
        try:
            given = inputs.get(key)
            if key not in inputs and source is not None and source.params.get(key):
                given = source.params[key]
                kept.append(key)
            items = library.parse_stack(given, paired=paired,
                                        strength_default=entry.strength_default)
            if len(items) > MAX_STACK:
                raise ValueError(f"at most {MAX_STACK} in one call")
        except ValueError as exc:
            problems.append(f"{key}: {exc} ({describe_stack(key, entry)})")
            continue
        if paired and files and key in files:
            items, more, wrong = library.pair(items, files[key])
            notes += more
            problems += [f"{key}: {line}" for line in wrong]
        if items:
            values[key] = items
    for key, spec in specs.items():
        given = inputs.get(key)
        if spec.type in MEDIA:
            if given is None and spec.voice_sample:
                # The only recent audio may be another character's line: never offered.
                if spec.required:
                    problems.append(f"{key} is required: {describe(key, spec)}")
                continue
            if given is None and spec.required:
                # An image another input of this call already takes is not offered
                # again: each image input asks for a picture of its own. (The same
                # video twice is fine: join can repeat one.)
                taken = {v for other, o in specs.items() if other != key and o.type == "image"
                         for v in (inputs.get(other), values.get(other))}
                if spec.type != "image":
                    taken = set()
                found = [g for g in recent(spec.type) if g not in taken
                         and ((one := lookup(g)) is None or _over_limit(spec, one) is None)]
                if len(found) == 1:
                    values[key] = found[0]
                    problems.append(f"{key} is required: {describe(key, spec)}")
                else:
                    problems.append(
                        f"{key} is required: {describe(key, spec)}. "
                        + ("Ask the person which one." if found else
                           f"It takes a {spec.type} of its own: make or import one first."
                           if taken & set(recent(spec.type)) else
                           f"There is no {spec.type} yet: make or import one first."))
                continue
            if given is None:
                continue
            named = isinstance(given, str) and given.strip().startswith("@")
            try:
                gen = lookup(given.strip()) if isinstance(given, str) and (
                    spec.voice_sample or not named) else None
            except ValueError as exc:
                problems.append(f"{key}: {exc}")
                unsendable = True
                continue
            if gen is not None and named:
                mentioned[key] = given.strip()
                notes.append(f"{key}: the voice of {mentioned[key]}")
            if gen is None and named:
                problems.append(f"{key}: it takes {A_KIND[spec.type]}, by its generation_id, "
                                f"not {given.strip()}")
            elif gen is None:
                problems.append(f"{key}: no generation with id {given!r}")
            elif gen.operation == POSE:
                problems.append(f"{key}: {given!r} is a pose on a mannequin, not a picture: "
                                "make the picture with it first (`render` or `edit`)")
            elif gen.status == "running":
                waiting = waiting or gen.id
                problems.append(f"{key}: {gen.id} is still rendering; collect it first")
            elif gen.status != "done" or not gen.images:
                problems.append(f"{key}: {gen.id} failed and has no file")
            elif kind_of(gen) != spec.type:
                problems.append(f"{key}: {gen.id} is {A_KIND[kind_of(gen)]}; "
                                f"this input takes {A_KIND[spec.type]}")
            elif (limit := _over_limit(spec, gen)):
                problems.append(f"{key}: {gen.id} {limit}")
            else:
                values[key] = gen.id
            unsendable = unsendable or key not in values and not spec.required
            continue
        if given is None and source is not None and (key in pkg.params or spec.sets) \
                and key in source.params and source.params[key] != spec.default:
            if key in files_of:
                notes.append(f"{source.id} was made with {source.params[key]}; the file in "
                             f"use now is {spec.default}, and this part is made with it")
            else:
                given = source.params[key]
                kept.append(f"{key} {given}")
        if given is None:
            if spec.required:
                problems.append(f"{key} is required: {describe(key, spec)}")
            elif spec.default is not None:
                values[key] = spec.default
            continue
        try:
            values[key], note = value_of(key, spec, given)
        except ValueError as exc:
            problems.append(f"{key}: {exc} ({describe(key, spec)})")
            continue
        if note:
            notes.append(note)

    images_given = [key for key, spec in specs.items() if spec.type == "image" and key in values]
    for i, key in enumerate(images_given):
        for other in images_given[i + 1:]:
            if values[key] == values[other]:
                problems.append(f"{key} and {other} are the same image, {values[key]}: "
                                "this workflow takes two different ones")
    for key, spec in specs.items():
        if spec.like and key in values and spec.like in values:
            mine, other = lookup(values[key]), lookup(values[spec.like])
            if mine and other and ((mine.width, mine.height) != (other.width, other.height)
                                   or abs((mine.fps or 0) - (other.fps or 0)) > 0.01):
                problems.append(
                    f"{key}: {mine.id} is {mine.width}x{mine.height} at {mine.fps:g} frames a "
                    f"second and {spec.like} ({other.id}) is {other.width}x{other.height} at "
                    f"{other.fps:g}. They must match: do this before making either one "
                    "larger or smoother.")
    if pkg.form == "single":
        for key, entry in stacks.items():
            if key in values and isinstance(entry.insert.into, list):
                keep = [item for item in values[key] if library.sides(item)[1]]
                for item in values[key]:
                    if item not in keep:
                        notes.append(f"'{item['name']}' is a high-noise LoRA; the single-file "
                                     "checkpoint in use takes only low-noise ones. Left out.")
                values[key] = keep
    raised: dict[str, Any] = {}
    for key, spec in specs.items():
        if spec.type == "audio" and key in values:
            wrong, more = _check_speech(key, spec, specs, values, lookup(values[key]))
            problems += wrong
            unsendable = unsendable or len(wrong) > len(more)
            raised |= more
    values |= raised
    problems += _preset_problems(pkg, name, specs, inputs, values)
    # What a chosen preset sets in full is not the call's: not run, not kept.
    covered = _covered(specs, values)
    for key in covered:
        values.pop(key, None)
    kept = [item for item in kept if item.split()[0] not in covered]
    for key, spec in specs.items():
        cap = spec.cap
        if (cap is not None and isinstance(values.get(key), (int, float))
                and values[key] > cap.max and cap.param in values
                and values[cap.param] != cap.value):
            problems.append(f"{key}: {values[key]:g} is more than {cap.max:g} while "
                            f"{cap.param} is not {cap.value}. " + (cap.help or ""))
    if kept:
        notes.append(f"continues with what made {source.id}: {', '.join(kept)}. "
                     "Pass a value to change it for this part.")
    if problems:
        if waiting:
            send = {"tool": "get_generation", "arguments": {"generation_id": waiting}}
        elif unsendable:
            send = None
        else:
            kept = {key: mentioned.get(key, value) for key, value in values.items()
                    if key in inputs or key in raised
                    or key in specs and specs[key].type in MEDIA}
            send = {"tool": TOOL, "arguments": {"workflow": workflow, "inputs": kept}}
        raise InputProblems(problems, send)
    return values, notes


def _check_speech(key: str, spec: ParamSpec, specs: dict[str, ParamSpec],
                  values: dict[str, Any], gen: Generation) -> tuple[list[str], dict[str, Any]]:
    """What an audio asks of the rest of the call: a clip long enough for it, and its words
    in the prompt. (the problems, the length that solves one of them when there is one)"""
    problems: list[str] = []
    raised: dict[str, Any] = {}
    if spec.within is not None:
        length, most = spec.within.param, specs[spec.within.param].max
        needs = spec.within.needs(gen.duration_seconds)
        if length in values and values[length] < needs:
            line = f"{key}: {gen.id} lasts {gen.duration_seconds:g} seconds"
            if most is not None and needs > most:
                problems.append(f"{line}, more than this workflow holds ({length} goes up to "
                                f"{most:g}). Make the line in two audios, one for each clip.")
            else:
                problems.append(f"{line}: {length} must be {needs} or more")
                raised[length] = needs
    if spec.quoted_in is not None:
        start, end = spec.quoted_in
        quoted = _words(" ".join(part.partition(end)[0] for part in
                                 str(values.get("prompt", "")).split(start)[1:] if end in part))
        if not quoted or gen.transcript and quoted != _words(gen.transcript):
            problems.append(f"{key}: the prompt must say who speaks and have, between {start} "
                            f"and {end}, only the words of {gen.id}"
                            + (f", as they are: {gen.transcript}" if gen.transcript else ""))
    return problems, raised


def _words(text: str) -> list[str]:
    """The words of a line, without case, punctuation or a model's marks ([Portuguese],
    <cutoff>)."""
    return re.findall(r"\w+", re.sub(r"\[[^\]]*\]|<[^>]*>", " ", text).casefold())


def _slots_of(spec: ParamSpec) -> set[str]:
    one = spec.slot
    return set() if one is None else {str(s) for s in (one if isinstance(one, list) else [one])}


def preset_of(spec: ParamSpec, value: Any) -> Any:
    """The Preset one value of a param puts in the workflow, if any."""
    return (spec.sets or {}).get(str(value))


def _covered(specs: dict[str, ParamSpec], values: dict[str, Any]) -> set[str]:
    """The params every slot of which a chosen preset sets (steps, under motion
    natural, say)."""
    found: set[str] = set()
    for key, spec in specs.items():
        preset = preset_of(spec, values.get(key))
        if preset is not None:
            found |= {other for other, o in specs.items() if other != key
                      and (mine := _slots_of(o)) and mine <= set(preset.slots)}
    return found


def runs_with(pkg: ModelPackage, name: str, key: str, value: Any) -> bool:
    """Whether one value of a param (a pace, say) can run in this workflow as the
    package is now (its file's profile and form): its preset goes with the defaults and
    finds its slots."""
    specs = inputs_of(pkg, name)
    if key not in specs:
        return False
    values = {k: s.default for k, s in specs.items() if s.default is not None}
    values[key] = value
    return not _preset_problems(pkg, name, specs, {}, values)


def _preset_problems(pkg: ModelPackage, name: str, specs: dict[str, ParamSpec],
                     inputs: dict[str, Any], values: dict[str, Any]) -> list[str]:
    """Why a chosen preset cannot run: a value the call gives for one of its slots, a
    value it does not go with, or a workflow (a single-file form) without its slots."""
    problems: list[str] = []
    graph = pkg.graph(name)
    for key, spec in specs.items():
        preset = preset_of(spec, values.get(key))
        if preset is None:
            continue
        mine = set(preset.slots)
        # A value the call gives that the preset would overwrite; the default (as
        # a failed call sent again carries it) is no clash.
        clash = sorted(other for other, o in specs.items()
                       if other != key and other in inputs and _slots_of(o) & mine
                       and inputs[other] != o.default)
        if clash:
            problems.append(f"{key} {values[key]} sets {', '.join(clash)} itself: leave "
                            f"{'it' if len(clash) == 1 else 'them'} out, or choose another {key}")
        unless = preset.unless
        if unless is not None and values.get(unless.param) == unless.value:
            line = f"{key} {values[key]} does not go with {unless.param} {unless.value}"
            problems.append(f"{line}. {unless.help}" if unless.help else line)
        try:
            for one in preset.slots:
                targets(graph, f"params.{key}", one)
        except slots.SlotError:
            problems.append(f"{key} {values[key]} is not available with the checkpoint in "
                            f"use. Choose {spec.default}.")
    return problems


def build(pkg: ModelPackage, name: str, values: dict[str, Any],
          files: dict[str, str], *, transcripts: dict[str, str] | None = None,
          pictures: Sequence[str] = (), whole: bool = False) -> dict:
    """A ready-to-submit copy of the workflow, with every checked value in its slot.
    `files` holds, for each image, video or audio input, the name ComfyUI knows the file
    by; `transcripts`, the words an audio says; `pictures`, the names of the elements'
    pictures a workflow with `references` follows, in order. `whole` keeps the nodes that wait for an
    input this call does not give."""
    op = pkg.workflows()[name]
    specs = inputs_of(pkg, name)
    graph = pkg.graph(name)
    partial = pkg.form == "single"
    placed: dict[str, tuple[Any, Any]] = {}
    for key, value in values.items():
        if key in _SLOT_INPUTS:
            placed[_SLOT_INPUTS[key]] = (op.slots[_SLOT_INPUTS[key]], value)
        elif key == "size":
            width, height = op.sizes[value]
            placed["width"] = (op.slots["width"], width)
            placed["height"] = (op.slots["height"], height)
        elif key in specs and specs[key].slot is not None:
            placed[f"params.{key}"] = (specs[key].slot, files.get(key, value))
    try:
        found: dict[str, tuple[list[slots.Target], Any]] = {}
        for label, (spec, value) in placed.items():
            where = targets(graph, label, spec, partial=partial)
            slots.apply(graph, where, value)
            found[label.removeprefix("params.")] = (where, value)
        for key, value in values.items():
            preset = preset_of(specs[key], value) if key in specs else None
            for one, set_to in (preset.slots if preset else {}).items():
                slots.apply(graph, targets(graph, f"params.{key}", one), set_to)
        for key, entry in stacks_of(pkg).items():
            library.apply_stack(graph, entry.insert, values.get(key) or [], partial=partial)
        library.apply_loaders(graph, found, [e for e in pkg.library.values() if e.loaders])
        for key, spec in specs.items():
            if spec.bypass is None or spec.slot is None:
                continue
            value = found[key][1] if key in found else spec.default
            if value == spec.bypass.value:
                where = targets(graph, key, spec.slot, partial=True)
                _bypass(graph, [node for node, _ in where], spec.bypass.input)
        for key, text in (transcripts or {}).items():
            slots.apply(graph, targets(graph, key, specs[key].transcript_slot), text)
        if pictures:
            _add_pictures(graph, op, pictures)
        if any(spec.wires for spec in specs.values()):
            for key, spec in specs.items():
                if spec.wires and key in files:
                    slots.wire(graph, spec.wires)
            if not whole:
                kept = slots.reached(graph, op.output.node)
                graph = {node: about for node, about in graph.items() if node in kept}
    except slots.SlotError as exc:  # unreachable for a loaded package; kept as a guard
        raise PackageError(str(exc)) from None
    return graph


def _add_pictures(graph: dict, op: Operation, pictures: Sequence[str]) -> None:
    """Add one loader node for each picture, linked to the node that follows them."""
    refs = op.references
    if refs is None or len(pictures) > refs.max:
        raise slots.SlotError(f"this workflow follows up to {refs.max if refs else 0} pictures")
    [reader] = slots.find_nodes(graph, refs.into.class_type)
    for i, name in enumerate(pictures):
        new_id = library.fresh_id(graph)
        graph[new_id] = {"class_type": refs.loader.class_type,
                         "_meta": {"title": f"reference {i + 1}"},
                         "inputs": {refs.loader.input: name}}
        graph[reader]["inputs"][refs.into.input.replace("{i}", str(i))] = [
            new_id, refs.loader.output]


@dataclass(frozen=True)
class Followed:
    """What a workflow with `references` is sent for the elements its prompt names (see
    `elements_server.for_references`)."""
    #: The prompt as the model reads it.
    prompt: str
    #: The elements named, as mentioned.
    elements: list[str]
    #: Each picture followed, in order: its file on the disk, and what is kept of it
    #: (`Generation.references`).
    pictures: list[tuple[Path, dict[str, Any]]]
    notes: list[str]


async def start(client: ComfyClient, pkg: ModelPackage, name: str, generations_dir: Path, *,
                values: dict[str, Any], media: dict[str, Generation],
                notes: list[str], operation: str | None = None,
                followed: Followed | None = None) -> Generation:
    """Upload the files the inputs name, submit the workflow and persist it as "running".
    `followed` is what the elements bring to a workflow that follows their pictures.
    `operation` labels it, when arthouse makes it for itself (the workflow's name else)."""
    values = dict(values)
    op = pkg.workflows()[name]
    if "seed" in op.slots and "seed" not in values:
        values["seed"] = random_seed()
    files: dict[str, str] = {}
    for key, source in media.items():
        path = Path(source.images[0])
        suffix = path.suffix.lower()
        files[key] = await client.upload_image(
            f"{source.id}{suffix}", path.read_bytes(),
            content_type={**VIDEO_TYPES, **AUDIO_TYPES}.get(suffix, "image/png"))
    pictures = [await client.upload_image(f"{path.parent.name}-{path.name}", path.read_bytes())
                for path, _ in (followed.pictures if followed else [])]
    specs = inputs_of(pkg, name)
    sent = {**values, "prompt": followed.prompt} if followed else values
    graph = build(pkg, name, sent, files, pictures=pictures, transcripts={
        key: source.transcript for key, source in media.items()
        if specs[key].transcript_slot is not None and source.transcript})
    ui_workflow = pkg.ui_workflows.get(name)
    prompt_id = await client.submit(
        graph, extra_pnginfo={"workflow": ui_workflow} if ui_workflow else None)
    makes_video = op.output is not None and op.output.type == "video"
    size = values.get("size", "")
    width, height = op.sizes.get(size, (0, 0))
    gen = Generation(
        id=new_generation_id(), model=pkg.name, operation=operation or name, workflow=name,
        status="running", prompt_id=prompt_id, prompt=values.get("prompt", ""),
        negative_prompt=values.get("negative_prompt"), seed=values.get("seed", 0),
        size=size, width=width, height=height,
        params={key: value for key, value in values.items()
                if key not in ("prompt", "negative_prompt", "seed", "size")},
        run=runinfo.read_run(graph), comfyui_url=client.base_url, notes=notes,
        technique=technique.of_video({specs[key].type for key in media}, bool(pictures))
        if makes_video else None,
        prompt_sent=followed.prompt if followed else None,
        elements=followed.elements if followed else None,
        references=[about for _, about in followed.pictures] if followed else None,
        transcript=values.get(op.output.transcript) if op.output else None)
    save_generation(generations_dir, gen)
    return gen


def call_of(gen: Generation) -> dict[str, Any]:
    """The `run_workflow` call that made a generation, to send again after a failure."""
    inputs: dict[str, Any] = dict(gen.params)
    if gen.prompt:
        inputs["prompt"] = gen.prompt
    if gen.negative_prompt:
        inputs["negative_prompt"] = gen.negative_prompt
    if gen.size:
        inputs["size"] = gen.size
    return {"tool": TOOL, "arguments": {"workflow": f"{gen.model}.{gen.workflow}",
                                         "inputs": inputs}}


def _files_of(entry: dict, node: str | None) -> list[dict[str, str]]:
    """The files one node saved, from a /history entry (every node's when `node` is
    None). ComfyUI lists a saved video under `images` too."""
    outputs = entry.get("outputs") or {}
    found: list[dict[str, str]] = []
    for output in ([outputs.get(node)] if node is not None else outputs.values()):
        for items in (output or {}).values():
            for item in items if isinstance(items, list) else []:
                if isinstance(item, dict) and item.get("filename"):
                    found.append({"filename": item["filename"],
                                  "subfolder": item.get("subfolder", ""),
                                  "type": item.get("type", "output")})
    return sorted(found, key=lambda ref: ref["type"] != "output")


def _run_seconds(entry: dict) -> float | None:
    """How long ComfyUI worked on a job, from the times in its /history entry."""
    at: dict[str, float] = {}
    for message in (entry.get("status") or {}).get("messages") or []:
        if isinstance(message, (list, tuple)) and len(message) == 2 \
                and isinstance(message[1], dict):
            stamp = message[1].get("timestamp")
            if isinstance(stamp, (int, float)):
                at[message[0]] = stamp / 1000
    start, end = at.get("execution_start"), at.get("execution_success")
    return round(end - start, 1) if start and end and end > start else None


_NO_FILE = (
    "ComfyUI finished but reported no file. It reused a cached result: the same inputs "
    "and seed as the run before. Change one of them.")


#: Ends the error of a failure that is in the package, not in the run.
NO_USE_REPEATING = "Running it again gives the same: tell the person, and stop."


async def finish(client: ComfyClient, gen: Generation, generations_dir: Path, images_dir: Path,
                 *, timeout: float, poll: float = 1.0,
                 op: Operation | None = None,
                 tag: Callable[[Generation, dict, bytes], Awaitable[None]] | None = None,
                 ) -> Generation:
    """Wait up to `timeout` seconds for a running workflow and collect its file.

    `tag` is called with a video's generation, the file ComfyUI named and its bytes, once
    the video is saved: to write into it what it was made with.

    Returns the generation still "running" when the time runs out: call again to keep
    waiting. A workflow ComfyUI no longer knows is marked as failed."""
    if gen.status != "running":
        return gen
    try:
        entry = await client.wait(gen.prompt_id, timeout=timeout, poll=poll, detect_lost=True)
    except ComfyTimeout:
        return gen
    except (ComfyExecutionFailed, ComfyLost) as exc:
        gen.status, gen.error = "failed", str(exc)
        save_generation(generations_dir, gen)
        return gen
    refs = _files_of(entry, op.output.node if op is not None and op.output else None)
    if not refs:
        gen.status, gen.error = "failed", _NO_FILE
        save_generation(generations_dir, gen)
        return gen
    if op is not None and op.output is not None:
        # The file it says it makes, whatever else its node saved beside it.
        ref = next((one for one in refs if kind_of_file(one["filename"]) == op.output.type), None)
    else:
        ref = refs[0]
    if ref is None:
        gen.status = "failed"
        gen.error = (f"the workflow says it makes {A_KIND[op.output.type]}, and ComfyUI saved "
                     f"{refs[0]['filename']}, which arthouse does not take as one. The file is "
                     f"in ComfyUI's output folder. {NO_USE_REPEATING}")
        save_generation(generations_dir, gen)
        return gen
    name = ref["filename"]
    kind = kind_of_file(name)
    data = await client.download(ref)
    images_dir.mkdir(parents=True, exist_ok=True)
    target = images_dir / f"{gen.id}{Path(name).suffix.lower()}"
    # In one step: two calls may collect the same run, and one may be reading the file.
    part = target.with_name(f".{target.name}.{secrets.token_hex(4)}.part")
    try:
        part.write_bytes(data)
        if not replace_file(part, target) and not target.exists():
            raise OSError(f"could not write {target}")
    finally:
        part.unlink(missing_ok=True)
    gen.images.append(str(target))
    if kind == "audio":
        try:
            gen.duration_seconds = await asyncio.to_thread(video.audio_seconds, target)
        except video.VideoError as exc:  # the audio is still the result
            logger.warning("no length for %s: %s", gen.id, exc)
    elif kind == "video":
        try:
            info, sheet = await asyncio.to_thread(video.read, target)
        except video.VideoError as exc:  # the video is still the result
            logger.warning("no contact sheet for %s: %s", gen.id, exc)
        else:
            gen.width, gen.height, gen.fps = info.width, info.height, info.fps
            gen.duration_seconds = info.duration_seconds
            sheet_file = images_dir / f"{gen.id}_sheet.jpg"
            sheet_file.write_bytes(sheet)
            gen.sheet = str(sheet_file)
        if tag is not None:
            try:
                await tag(gen, ref, data)
            except Exception:     # the video is saved: its metadata must not undo that
                logger.exception("could not add the metadata to %s", target.name)
    else:
        try:
            with Image.open(target) as im:
                gen.width, gen.height = im.size
        except OSError as exc:  # the file is still the result
            logger.warning("could not read the size of %s: %s", gen.id, exc)
    gen.status, gen.finished_at, gen.run_seconds = "done", time.time(), _run_seconds(entry)
    save_generation(generations_dir, gen)
    return gen


def _options(spec: Any) -> list[Any] | None:
    """The values a node input offers, from its /object_info entry. None for an input
    that is not a list of options."""
    if not isinstance(spec, (list, tuple)) or not spec:
        return None
    if isinstance(spec[0], list):
        return spec[0]
    if spec[0] == "COMBO" and len(spec) > 1 and isinstance(spec[1], dict):
        options = spec[1].get("options")
        return options if isinstance(options, list) else None
    return None


def without_option(object_info: dict[str, Any], node: str, name: str,
                   value: Any) -> dict[str, Any]:
    """A copy of `object_info` where the node's input `name` does not offer `value`."""
    about = copy.deepcopy(object_info[node])
    declared = about.get("input") if isinstance(about, dict) else None
    for group in declared.values() if isinstance(declared, dict) else ():
        options = _options(group.get(name)) if isinstance(group, dict) else None
        if options is not None and value in options:
            options.remove(value)
    return {**object_info, node: about}


def _bypass(graph: dict, nodes: list[str], through: str) -> None:
    """Take `nodes` out of the graph: what read their first output reads what they
    got on `through`."""
    for node_id in nodes:
        source = graph.pop(node_id)["inputs"][through]
        for other in graph.values():
            inputs = other.get("inputs") or {}
            for key, value in inputs.items():
                if slots.is_link(value) and value[0] == node_id and value[1] == 0:
                    inputs[key] = list(source)


def missing(pkg: ModelPackage, name: str, object_info: dict[str, Any],
            values: dict[str, Any] | None = None) -> dict[str, list[Any]]:
    """What this ComfyUI lacks to run one workflow, with `values` (the package's
    defaults when None): the node types it does not have, and the values the graph
    names that are not among the ones a node offers, which is how a model file that
    is not installed shows. Empty when the workflow can run."""
    specs = inputs_of(pkg, name)
    if values is None:
        values = {key: spec.default for key, spec in specs.items() if spec.default is not None}
    graph = build(pkg, name, {key: value for key, value in values.items()
                              if key not in specs
                              or specs[key].type not in MEDIA}, {}, whole=True)
    # The file of an image or video input is uploaded by the call itself.
    uploaded = {target for spec in specs.values() if spec.type in MEDIA
                and spec.slot is not None
                for target in slots.resolve(graph, "input", spec.slot)}
    return lacking(graph, object_info, uploaded)


def lacking(graph: dict, object_info: dict[str, Any],
            uploaded: Collection[slots.Target] = ()) -> dict[str, list[Any]]:
    """What this ComfyUI lacks to run `graph`, as `missing` tells it. `uploaded` is the
    inputs whose file goes up with the call, so no list has to offer it."""
    types: set[str] = set()
    options: list[dict[str, Any]] = []
    for node_id, node in graph.items():
        if not isinstance(node, dict) or not node.get("class_type"):
            continue
        known = object_info.get(node["class_type"])
        if not isinstance(known, dict):
            types.add(node["class_type"])
            continue
        declared = known.get("input") or {}
        declared = {**(declared.get("required") or {}), **(declared.get("optional") or {})}
        for key, value in (node.get("inputs") or {}).items():
            offered = _options(declared.get(key))
            if (offered is None or (node_id, key) in uploaded or slots.is_link(value)
                    or value in offered):
                continue
            options.append({"node": node["class_type"], "input": key, "value": value})
    found: dict[str, list[Any]] = {}
    if types:
        found["node_types"] = sorted(types)
    if options:
        found["values"] = options
    return found


def _model_files(gen: Generation) -> list[str]:
    return sorted(value for value in gen.params.values()
                  if isinstance(value, str) and value.lower().endswith(_MODEL_SUFFIXES))


def expected_seconds(generations_dir: Path, gen: Generation) -> float | None:
    """How long the last finished run of the same workflow took, with the same model
    file(s) on the same ComfyUI. None when there has been none."""
    if not generations_dir.is_dir():
        return None
    best: Generation | None = None
    for path in generations_dir.glob("*.json"):
        try:
            other = load_generation(generations_dir, path.stem)
        except (OSError, json.JSONDecodeError, ValidationError):
            continue
        if (other is None or other.finished_at is None or other.status != "done"
                or (other.model, other.workflow, other.comfyui_url)
                != (gen.model, gen.workflow, gen.comfyui_url)
                or _model_files(other) != _model_files(gen)
                # A larger picture or a longer clip takes longer, and a recipe chosen
                # by name (motion natural, say) its own time.
                or any(other.params.get(key) != gen.params.get(key) for key in
                       ("resolution", "megapixels", "seconds", "add_seconds", "motion"))):
            continue
        if best is None or other.finished_at > best.finished_at:
            best = other
    if best is None:
        return None
    return best.run_seconds or round(best.finished_at - best.created_at, 1)
