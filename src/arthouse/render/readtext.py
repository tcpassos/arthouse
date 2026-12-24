"""What the image or video model read for a generation, to show the user on request.

`Generation.prompt` is the text the workflow's text encoder got, word for word: no
package adds a prefix, a template or an "enhancer" to it, and the controls encode the
same text. But not every generation read its prompt:

- `instruct` read its `instruction`; its `prompt` only describes the picture it changed.
- A generation ComfyUI did not make (an import, a cut or joined clip, a frame, a
  sharper or smoother video) read nothing. Some keep their source's prompt as a note,
  and the text shown is then the one of the generation they came from, said as such.
- A cut-out runs on ComfyUI without the image model, and reads nothing either.
- A workflow that follows the elements' pictures read `prompt_sent`: the caller's prompt
  with who is in which picture.
- A workflow without a text slot (interpolate, upscale a video) keeps an empty prompt.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from arthouse import modelpkg
from arthouse.render.generate import Generation, read_prompt

#: How far back through `source_id` a generation that read nothing looks for one that read.
MAX_HOPS = 8


#: The English name of each kind of text; the page shows them in the user's language
#: (`media.<kind>` in the locales tables).
TITLES = {"prompt": "Prompt", "negative": "Negative prompt", "instruction": "Instruction"}


@dataclass(frozen=True)
class ReadText:
    """One text the model read: what kind it is ("prompt", "negative", "instruction"),
    the text, and the generation it came from when it is not the one asked about."""
    kind: str
    text: str
    #: The id of the generation that read it, when it is not the one asked about.
    source: str | None = None

    @property
    def title(self) -> str:
        return TITLES[self.kind]


#: The slots a generation's chosen presets set (wan22's `motion: natural` sets the
#: high-noise sampler's cfg, say), by "node.input".
Presets = Callable[[Generation], dict[str, Any]]


def own_texts(gen: Generation, presets: Presets | None = None) -> list[ReadText]:
    """The texts this generation's own model run read; empty when it read none."""
    if gen.operation == modelpkg.INSTRUCT:
        return [ReadText("instruction", gen.instruction.strip())] if (gen.instruction or "").strip() else []
    # A cut-out, and an upscale by an upscale model alone (no strength), run no sampler.
    plain_upscale = gen.operation == "upscale" and gen.strength is None
    if (not gen.prompt_id or gen.operation == modelpkg.CUTOUT or plain_upscale
            or not read_prompt(gen)):
        return []
    out = [ReadText("prompt", read_prompt(gen))]
    negative = (gen.negative_prompt or "").strip()
    if negative and _negative_counts(gen, presets(gen) if presets else {}):
        out.append(ReadText("negative", negative))
    return out


def _number(value: Any) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _negative_counts(gen: Generation, preset_slots: dict[str, Any]) -> bool:
    """Whether the model used the negative prompt. A sampler at cfg 1 ignores it, unless
    NAG is on (wan22's `nag`). The cfg is the run's `cfg` param (a render's params hold
    the package's defaults too) or one a chosen preset writes into the graph; with
    neither known, the negative is taken as read."""
    params = gen.params or {}
    if (_number(params.get("nag")) or 0) > 0:
        return True
    cfgs = [_number(v) for k, v in preset_slots.items() if str(k).endswith(".cfg")]
    if "cfg" in params:
        cfgs.append(_number(params["cfg"]))
    known = [cfg for cfg in cfgs if cfg is not None]
    return not known or any(cfg > 1 for cfg in known)


def read_texts(gen: Generation, load: Callable[[str], Generation | None],
               presets: Presets | None = None) -> list[ReadText]:
    """What the model read for `gen`: its own texts, or, when it read none, those of the
    generation it came from (through `source_id`), noted as such."""
    texts = own_texts(gen, presets)
    if texts:
        return texts
    source = first_source(gen, load, lambda one: bool(own_texts(one, presets)))
    return [ReadText(t.kind, t.text, source=source.id) for t in own_texts(source, presets)] if source else []


def first_source(gen: Generation, load: Callable[[str], Generation | None],
                 test: Callable[[Generation], bool]) -> Generation | None:
    """The nearest generation `gen` came from (through `source_id`, not `gen` itself)
    that passes `test`, at most `MAX_HOPS` back; None when the chain ends first."""
    seen = {gen.id}
    source_id = gen.source_id
    for _ in range(MAX_HOPS):
        if not source_id or source_id in seen:
            return None
        seen.add(source_id)
        source = load(source_id)
        if source is None:
            return None
        if test(source):
            return source
        source_id = source.source_id
    return None
