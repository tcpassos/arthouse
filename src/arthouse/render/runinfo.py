"""What a ComfyUI run used, read from the graph that was sent: its model files, LoRAs
and samplers, for the user to see beside the prompt.

It is read from the graph itself, not from the inputs a call gave: a preset (wan22's
`motion: natural`) rewrites steps, cfg and a LoRA's weight in the graph, a package
default fills what a call left out, and a workflow may run two samplers (Wan's high and
low noise). The graph says what ran.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import PurePath
from typing import TYPE_CHECKING, Any

from arthouse.render import pnginfo

if TYPE_CHECKING:  # generate records a run with `read_run`
    from arthouse.modelpkg import ModelPackage
    from arthouse.render.generate import Generation

#: The inputs that name a model file: what the file is, and ComfyUI's folder for it.
_FILE_INPUTS = {"unet_name": ("model", "diffusion_models"), "ckpt_name": ("model", "checkpoints"),
                "lora_name": ("lora", "loras"), "control_net_name": ("control", "controlnet")}
#: The inputs of a LoRA loader that hold its weight, first found first.
_LORA_WEIGHTS = ("strength_model", "strength")
_SAMPLER_INPUTS = ("steps", "cfg", "sampler_name", "scheduler", "denoise", "start_at_step",
                   "end_at_step")
_SEED_INPUTS = ("seed", "noise_seed")
#: How many links a value is followed through (a PrimitiveInt that feeds `steps`).
_LINK_HOPS = 4


def _link(value: Any) -> bool:
    return isinstance(value, list) and len(value) == 2 and isinstance(value[0], str)


def _value(graph: dict, value: Any) -> Any:
    """A plain value, following a link to the only output of a node that only holds one
    (a primitive). None for a value worked out by a node (a sum, a split)."""
    for _ in range(_LINK_HOPS):
        if not _link(value):
            return value
        if value[1] != 0:
            return None
        node = graph.get(value[0])
        inputs = node.get("inputs") if isinstance(node, dict) else None
        if not isinstance(inputs, dict) or len(inputs) != 1:
            return None
        value = next(iter(inputs.values()))
    return None


def _scalar(value: Any) -> str | int | float | None:
    return value if isinstance(value, (str, int, float)) and not isinstance(value, bool) else None


def _order(item: tuple[str, dict]) -> tuple[float, int, str]:
    node_id, sampler = item
    start = sampler.get("start_at_step")
    return (start if isinstance(start, (int, float)) else 0,
            int(node_id) if node_id.isdigit() else 0, node_id)


def _node_inputs(graph: dict, value: Any) -> dict[str, Any]:
    """The inputs of the node a link comes from; empty when it is not a link."""
    node = graph.get(value[0]) if _link(value) else None
    inputs = node.get("inputs") if isinstance(node, dict) else None
    return inputs if isinstance(inputs, dict) else {}


def _custom_sampler(graph: dict, inputs: dict[str, Any]) -> dict[str, Any]:
    """The settings of a sampler made of parts (SamplerCustomAdvanced): the sampler's
    name from its `sampler`, steps, scheduler and denoise from its `sigmas`, its seed
    from its `noise` and a cfg from its `guider`, as far as those nodes hold them."""
    found: dict[str, Any] = {}
    picked = _node_inputs(graph, inputs.get("sampler"))
    if (name := _scalar(_value(graph, picked.get("sampler_name")))) is not None:
        found["sampler_name"] = name
    sigmas = _node_inputs(graph, inputs.get("sigmas"))
    for key in ("steps", "scheduler", "denoise"):
        if (v := _scalar(_value(graph, sigmas.get(key)))) is not None:
            found[key] = v
    listed = _value(graph, sigmas.get("sigmas"))
    if "steps" not in found and isinstance(listed, str) and listed.strip():  # ManualSigmas
        found["steps"] = max(len([x for x in listed.split(",") if x.strip()]) - 1, 0)
    guider = _node_inputs(graph, inputs.get("guider"))
    if (cfg := _scalar(_value(graph, guider.get("cfg")))) is not None:
        found["cfg"] = cfg
    noise = _node_inputs(graph, inputs.get("noise"))
    seed = _value(graph, noise.get("noise_seed"))
    if isinstance(seed, int) and not isinstance(seed, bool):
        found["seed"] = seed
    return found


def read_run(graph: dict, swap: Mapping[str, str] | None = None) -> dict[str, Any]:
    """The model files, LoRAs (with their weight) and samplers of a graph about to run.
    `swap` maps a LoRA to the renumbered copy the graph loads in its place (see
    `arthouse.lora_layout`): the LoRA is named, not its copy. A LoRA at weight 0
    changes nothing and is left out."""
    originals = {copy: name for name, copy in (swap or {}).items()}
    files: list[dict[str, Any]] = []
    samplers: list[tuple[str, dict[str, Any]]] = []
    for node_id, node in graph.items():
        inputs = node.get("inputs") if isinstance(node, dict) else None
        if not isinstance(inputs, dict):
            continue
        for key, (kind, folder) in _FILE_INPUTS.items():
            name = _value(graph, inputs.get(key))
            if not isinstance(name, str) or not name:
                continue
            entry: dict[str, Any] = {"kind": kind, "folder": folder,
                                     "name": originals.get(name, name)}
            if kind == "lora":
                weight = next((w for w in (_scalar(_value(graph, inputs.get(k))) for k in _LORA_WEIGHTS)
                               if isinstance(w, (int, float))), None)
                if weight == 0:
                    continue
                if weight is not None:
                    entry["strength"] = weight
            if entry not in files:
                files.append(entry)
        if {"steps", "cfg", "sampler_name"} <= inputs.keys():
            sampler = {key: v for key in _SAMPLER_INPUTS
                       if (v := _scalar(_value(graph, inputs.get(key)))) is not None}
            seed = next((s for s in (_value(graph, inputs.get(k)) for k in _SEED_INPUTS)
                         if isinstance(s, int) and not isinstance(s, bool)), None)
            # A sampler that adds no noise (Wan's low-noise pass) uses no seed.
            if seed is not None and _value(graph, inputs.get("add_noise")) != "disable":
                sampler["seed"] = seed
            samplers.append((node_id, sampler))
        elif {"sigmas", "sampler"} <= inputs.keys() and _link(inputs.get("sampler")):
            samplers.append((node_id, _custom_sampler(graph, inputs)))
    return {"files": files, "samplers": [s for _, s in sorted(samplers, key=_order)]}


def ran_model(gen: Generation) -> bool | None:
    """Whether `gen` ran an image or video model of its own, so its settings are its own.
    A cut-out, an upscale by an upscale model alone, a frame interpolation, an import or
    a clip did not: the settings to show are those of the generation it came from. None
    when it is not known: a workflow run made before runs were recorded."""
    if gen.run is not None:
        return bool(gen.run.get("samplers")) or any(f.get("kind") == "model" for f in gen.run.get("files", []))
    # Made before the run was recorded: a render knows its sampler. A plain upscale
    # copies its source's sampler without running one. A workflow run kept neither.
    if gen.workflow and gen.prompt_id:
        return None
    plain_upscale = gen.operation == "upscale" and gen.strength is None
    return bool(gen.sampler) and bool(gen.prompt_id) and not plain_upscale


def run_of(gen: Generation, package: Callable[[str], ModelPackage | None]) -> dict[str, Any]:
    """`gen`'s run, as `read_run` gives it. For a render made before runs were recorded,
    rebuilt from its sampler and params as well as they say it."""
    if gen.run is not None:
        return gen.run
    sampler = dict(gen.sampler or {})
    if gen.seed:
        sampler["seed"] = gen.seed
    if gen.strength is not None:
        sampler["denoise"] = gen.strength
    files: list[dict[str, Any]] = []
    pkg = package(gen.model) if gen.model else None
    if pkg is not None:
        for folder, item, is_lora in pnginfo.files(pkg, gen.params or {}):
            entry: dict[str, Any] = {"kind": "lora" if is_lora else "model", "folder": folder,
                                     "name": item["name"]}
            if is_lora and isinstance(item.get("strength"), (int, float)):
                entry["strength"] = item["strength"]
            files.append(entry)
    return {"files": files, "samplers": [sampler] if sampler else []}


def _number(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.3f}".rstrip("0").rstrip(".")
    return str(value)


def _file(name: str) -> str:
    """A model file's name without its folder and extension."""
    return PurePath(name.replace("\\", "/")).stem or name


def _steps(sampler: Mapping[str, Any]) -> tuple[str, str | None] | None:
    """A sampler's steps, and which of them it ran when it ran part ("0-6")."""
    if "steps" not in sampler:
        return None
    steps, start, end = sampler["steps"], sampler.get("start_at_step"), sampler.get("end_at_step")
    part = None
    if isinstance(steps, int) and isinstance(start, int) and isinstance(end, int) and (start > 0 or end < steps):
        part = f"{start}-{min(end, steps)}"
    return _number(steps), part


def fields(gen: Generation, run: Mapping[str, Any]) -> list[tuple[str, int | None, str, str | None]]:
    """The settings of `run`, and the size, length and frame rate of `gen`'s own file, as
    rows: (name key, number when there is more than one of it, value, second value).
    Only what is known is given."""
    rows: list[tuple[str, int | None, str, str | None]] = []
    files = run.get("files") or []
    models = [entry for entry in files if entry.get("kind") == "model"]
    for number, entry in enumerate(models, 1):  # Wan's high- and low-noise files: numbered
        rows.append(("model", number if len(models) > 1 else None, _file(entry["name"]), None))
    for entry in files:
        if entry.get("kind") == "lora":
            strength = entry.get("strength")
            rows.append(("lora", None, _file(entry["name"]),
                         _number(strength) if isinstance(strength, (int, float)) else None))
    for entry in files:
        if entry.get("kind") == "control":
            rows.append(("control", None, _file(entry["name"]), None))
    samplers = run.get("samplers") or []
    # Each setting of each sampler; one the samplers share is said once, unnumbered.
    per_key: dict[str, list[tuple[str, str | None] | None]] = {}
    seeds = []
    for sampler in samplers:
        values: dict[str, tuple[str, str | None] | None] = {
            "sampler": (str(sampler["sampler_name"]), None) if sampler.get("sampler_name") else None,
            "scheduler": (str(sampler["scheduler"]), None) if sampler.get("scheduler") else None,
            "steps": _steps(sampler),
            "cfg": (_number(sampler["cfg"]), None) if "cfg" in sampler else None,
            "denoise": (_number(sampler["denoise"]), None)
            if isinstance(sampler.get("denoise"), (int, float)) and sampler["denoise"] < 1 else None,
        }
        for key, value in values.items():
            per_key.setdefault(key, []).append(value)
        if "seed" in sampler and sampler["seed"] not in seeds:
            seeds.append(sampler["seed"])
    for key, values in per_key.items():
        if all(value is None for value in values):
            continue
        if len(set(values)) == 1:
            rows.append((key, None, *values[0]))  # type: ignore[misc]
            continue
        for number, value in enumerate(values, 1):
            if value is not None:
                rows.append((key, number, *value))
    for seed in seeds:
        rows.append(("seed", None, str(seed), None))
    if gen.width and gen.height:
        rows.append(("size", None, f"{gen.width} \u00d7 {gen.height}", None))
    if gen.duration_seconds:
        rows.append(("duration", None, f"{_number(round(gen.duration_seconds, 1))} s", None))
    if gen.fps:
        rows.append(("fps", None, _number(round(gen.fps, 2)), None))
    return rows
