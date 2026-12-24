"""Make a new image follow the shapes of an earlier one.

A package declares each control it has under `controls`: the file that does it and a
small piece of workflow (`nodes`) that arthouse puts on the model wire for the one render
that asks for it. With no control asked for, the graph is unchanged.

In `nodes`, an input may be a link to another node of the piece (`[key, output]`) or
one of the values arthouse fills in: `$model` (the wire being replaced), `$image` (the
earlier image, already at the size of the render), `$file`, `$strength` (a piece that
works at one setting leaves it out, and the caller is then refused one), and what the
piece reads off the workflow: `$vae` and `$latent` (the VAE and the empty latent,
found through the `anchors` of `generate`), `$prompt` and `$clip` (the text of the
prompt and the text encoder, found through its `positive` slot). The last node's
first output takes the place of `$model`. A control that works through the prompt
too names under `also` the other wires it replaces, each with the node of the piece
that feeds it. How the earlier image becomes what the control file expects (an edge
detector, say) is part of the piece, so nothing here names a node type. `extract`
names that node: when the image followed is a drawing the user made (see the
`sketch` tool), it is already lines, so that node is left out, with the nodes that only
fed it, and what read its output reads the drawing.

A pose the user made on a mannequin (`edit_pose`) comes with pictures of it, ready for a
control file to read. A control that follows one names the picture it takes as its
`guide`, and its `extract` node is left out in the same way.

A piece may also read a second picture, `$second_image` (who goes into the place of
the first, say). A render that asks for such a control names it with
`second_generation_id`; any other control is refused one. The second picture goes in
whole, its proportions kept, for the piece to fit as it needs.
"""
from __future__ import annotations

import io
from typing import Any

from PIL import Image, ImageFilter, ImageMorph, ImageOps

from arthouse.render import library, slots

PLACEHOLDERS = ("$model", "$image", "$file", "$strength", "$vae", "$latent",
                "$prompt", "$clip", "$second_image")
#: The second picture a piece may read (see the module's docstring).
SECOND = "$second_image"
#: The ones read off the node that holds the prompt (the `positive` slot).
PROMPTED = ("$prompt", "$clip")
#: The ones read off the workflow through an anchor of the `generate` operation.
ANCHORED = {"$vae": "vae", "$latent": "latent"}
#: The ones a piece has to use: it replaces the model wire, and it follows the image.
REQUIRED = ("$model", "$image")


def check_nodes(nodes: dict[str, Any], extract: str | None = None) -> None:
    """Raise ValueError unless `nodes` is a piece of workflow `apply` can place."""
    if not nodes:
        raise ValueError("'nodes' is empty")
    if extract is not None and (extract not in nodes or extract == next(reversed(nodes))):
        raise ValueError(f"'extract' names a node of 'nodes' other than the last, "
                         f"not '{extract}'")
    used: set[str] = set()
    for key, node in nodes.items():
        if not isinstance(node, dict) or not isinstance(node.get("class_type"), str):
            raise ValueError(f"node '{key}' needs a 'class_type'")
        extra = sorted(set(node) - {"class_type", "inputs"})
        if extra:
            raise ValueError(f"node '{key}': unknown field(s): {', '.join(extra)}")
        inputs = node.get("inputs") or {}
        if not isinstance(inputs, dict):
            raise ValueError(f"node '{key}': 'inputs' must be a mapping")
        for name, value in inputs.items():
            if isinstance(value, str) and value.startswith("$"):
                if value not in PLACEHOLDERS:
                    raise ValueError(f"node '{key}.{name}': unknown value '{value}' "
                                     f"(known: {', '.join(PLACEHOLDERS)})")
                used.add(value)
            elif isinstance(value, list):
                if (len(value) != 2 or value[0] not in nodes
                        or isinstance(value[1], bool) or not isinstance(value[1], int)):
                    raise ValueError(f"node '{key}.{name}': a link is [node of this piece, "
                                     "output number]")
    missing = [name for name in REQUIRED if name not in used]
    if missing:
        raise ValueError(f"'nodes' never uses {' or '.join(missing)}")


def anchored(nodes: dict[str, Any]) -> list[str]:
    """The anchors (`vae`, `latent`) the piece reads a wire from."""
    found = used(nodes)
    return [anchor for name, anchor in ANCHORED.items() if name in found]


def used(nodes: dict[str, Any]) -> set[str]:
    return {value for node in nodes.values() for value in (node.get("inputs") or {}).values()
            if isinstance(value, str)}


def prompt_wires(graph: dict, operation: Any) -> dict[str, Any]:
    """`$prompt` and `$clip` for this graph: the text in the `positive` slot of the
    operation and the wire into the `clip` input of the node that holds it."""
    node_id, input_name = slots.resolve(graph, "positive", operation.slots["positive"])[0]
    inputs = graph[node_id]["inputs"]
    if not slots.is_link(inputs.get("clip")):
        raise slots.SlotError(f"node '{node_id}' holds the prompt and has no 'clip' wire")
    return {"$prompt": inputs[input_name], "$clip": inputs["clip"]}


def check_wires(graph: dict, control: Any, operation: Any) -> None:
    """Raise SlotError unless the workflow has every wire the control reads or replaces."""
    library.require_wire(graph, control.into)
    for anchor in anchored(control.nodes):
        library.require_wire(graph, getattr(operation.anchors, anchor))
    if used(control.nodes) & set(PROMPTED):
        prompt_wires(graph, operation)
    for extra in control.also:
        library.require_wire(graph, extra.into)


def parse(value: Any, kinds: dict[str, Any]) -> dict[str, Any] | None:
    """What a caller passed as `control`, checked: {kind, generation_id, strength}.
    `None` means no control. `kinds` is what the package declares. A strength the
    caller did not give stays None, and so does a kind: the default of each depends
    on what is followed (see `settle`)."""
    if value is None:
        return None
    if not kinds:
        raise ValueError("this model has no controls")
    if not isinstance(value, dict):
        raise ValueError("control must be an object with 'generation_id'")
    extra = sorted(set(value) - {"kind", "generation_id", "strength", "second_generation_id"})
    if extra:
        raise ValueError(f"control: unknown field(s): {', '.join(extra)}")
    kind = value.get("kind")
    if kind is not None and kind not in kinds:
        raise ValueError(f"control: unknown kind '{kind}'. This model has: {', '.join(kinds)}")
    source = value.get("generation_id")
    if not isinstance(source, str) or not source:
        raise ValueError("control: 'generation_id' names the image to follow")
    strength = value.get("strength")
    if strength is not None and (isinstance(strength, bool) or not isinstance(strength, (int, float))
                                 or not 0 < strength <= 2):
        raise ValueError("control: 'strength' must be above 0 and at most 2")
    other = value.get("second_generation_id")
    if other is not None and (not isinstance(other, str) or not other):
        raise ValueError("control: 'second_generation_id' names the second image")
    asked = {"kind": kind, "generation_id": source,
             "strength": None if strength is None else float(strength)}
    if other is not None:
        asked["second_generation_id"] = other
    return asked


def parse_all(value: Any, kinds: dict[str, Any]) -> list[dict[str, Any]]:
    """What a caller passed as `control`, as a list of what `parse` gives: empty for
    none, one for an object, two for a list of two. Each of two names its `kind`."""
    if value is None:
        return []
    if not isinstance(value, list):
        return [parse(value, kinds)]
    if not 1 <= len(value) <= 2:
        raise ValueError("control: pass one object, or a list of two")
    asked = [parse(item, kinds) for item in value]
    if len(asked) == 2 and any(item["kind"] is None for item in asked):
        raise ValueError("control: with two, each names its 'kind'")
    return asked


def check_pair(asked: list[dict[str, Any]], pairs: list[tuple[str, str]]) -> None:
    """Raise ValueError unless the two settled controls are a pair the package gives."""
    if len(asked) < 2:
        return
    kinds = {item["kind"] for item in asked}
    if not any(set(pair) == kinds for pair in pairs):
        allowed = "; ".join(" + ".join(pair) for pair in pairs)
        raise ValueError("control: this model follows " + (
            f"two at once only as: {allowed}" if pairs else "one control at a time"))


def placed(control: Any, *, ready: bool = False) -> list[str]:
    """The nodes of the piece that go in the graph, in their order. With `ready`, the image
    is what the file expects already: `extract` and the nodes only it reads stay out."""
    if not ready or control.extract is None:
        return list(control.nodes)
    found: set[str] = set()
    ahead = [next(reversed(control.nodes)), *(extra.node for extra in control.also)]
    while ahead:
        key = ahead.pop()
        if key in found or key == control.extract:
            continue
        found.add(key)
        ahead += [value[0] for value in (control.nodes[key].get("inputs") or {}).values()
                  if slots.is_link(value)]
    return [key for key in control.nodes if key in found]


def second(control: Any) -> bool:
    """Whether the control reads a second picture (`$second_image`)."""
    return SECOND in used(control.nodes)


def dialed(control: Any) -> bool:
    """Whether the caller's strength reaches this control: its piece uses `$strength`.
    One that works at a single setting leaves it out and takes no strength."""
    return "$strength" in used(control.nodes)


def settle(asked: dict[str, Any], kinds: dict[str, Any], *, drawing: bool,
           pose: bool = False) -> dict[str, Any]:
    """`asked` (from `parse`) with the kind and the strength filled in, now that it is
    known whether the image to follow is a drawing the user made, or a pose of theirs. A
    drawing is lines: only a control with a `drawing_strength` follows one. A pose is
    followed only by a control that names the `guide` it reads."""
    able = {name: spec for name, spec in kinds.items()
            if (not drawing or spec.drawing_strength is not None)
            and (not pose or spec.guide is not None)}
    kind = asked["kind"] or next(iter(able), None)
    if kind not in able:
        what = "a pose made on the mannequin" if pose else "a drawing"
        raise ValueError((f"control: '{kind}' does not follow {what}" if kind
                          else f"control: this model does not follow {what}")
                         + (f"; use {', '.join(able)}" if able else ""))
    spec = kinds[kind]
    if second(spec) and not asked.get("second_generation_id"):
        raise ValueError(f"control: '{kind}' follows two images: pass the second as "
                         "'second_generation_id'")
    if not second(spec) and asked.get("second_generation_id"):
        raise ValueError(f"control: '{kind}' follows one image; leave out "
                         "'second_generation_id'")
    strength = asked["strength"]
    if strength is not None and not dialed(spec):
        raise ValueError(f"control: '{kind}' takes no strength")
    if strength is None and dialed(spec):
        strength = spec.drawing_strength if drawing else spec.strength
    return {**asked, "kind": kind, "strength": strength}


def fitted(image_path: str, size: tuple[int, int]) -> bytes:
    """The image at exactly `size`, cropped around its centre where the proportions
    differ, as a PNG for ComfyUI's `LoadImage`."""
    with Image.open(image_path) as img:
        buffer = io.BytesIO()
        ImageOps.fit(img.convert("RGB"), size, Image.Resampling.LANCZOS).save(buffer, format="PNG")
        return buffer.getvalue()


#: How wide `drawn` leaves the lines it thins, in pixels.
THIN_LINE = 3


def _thinning() -> list[ImageMorph.MorphOp]:
    """One pass for each of the eight ways a pixel can sit on the rim of a line: a
    pixel is taken off where its neighbourhood matches, and taking one side at a time
    never cuts a line in two."""
    edge, corner = ("000", ".1.", "111"), (".00", "110", ".1.")
    turns = []
    for rows in (edge, corner):
        for _ in range(4):
            turns.append(rows)
            rows = tuple("".join(rows[2 - column][row] for column in range(3)) for row in range(3))
    return [ImageMorph.MorphOp(patterns=[f"1:({' '.join(rows)})->0"]) for rows in turns]


def thinned(lines: Image.Image) -> Image.Image:
    """White lines on black, each brought down to `THIN_LINE` pixels wide whatever
    the pen that drew it: the middle of each line is kept and drawn again."""
    work = lines.point(lambda value: 255 if value >= 128 else 0)
    passes = _thinning()
    changed = True
    while changed:
        changed = False
        for step in passes:
            count, work = step.apply(work)
            changed = changed or count > 0
    return work.filter(ImageFilter.MaxFilter(THIN_LINE))


def drawn(image_path: str, size: tuple[int, int], thin: bool = False) -> bytes:
    """A drawing (dark lines on white) at `size`, as the white lines on black an edge
    detector would have made of a picture. With `thin`, the lines are made as thin as
    that detector's too."""
    with Image.open(image_path) as img:
        buffer = io.BytesIO()
        lines = ImageOps.invert(ImageOps.fit(img.convert("L"), size, Image.Resampling.LANCZOS))
        if thin:
            lines = thinned(lines)
        lines.convert("RGB").save(buffer, format="PNG")
        return buffer.getvalue()


def whole(image_path: str, size: tuple[int, int]) -> bytes:
    """The image, its proportions kept, made smaller where it is larger than `size`
    holds (by pixel count), as a PNG for ComfyUI's `LoadImage`."""
    with Image.open(image_path) as img:
        img = img.convert("RGB")
        scale = (size[0] * size[1] / (img.width * img.height)) ** 0.5
        if scale < 1:
            img = img.resize((max(1, round(img.width * scale)), max(1, round(img.height * scale))),
                             Image.Resampling.LANCZOS)
        buffer = io.BytesIO()
        img.save(buffer, format="PNG")
        return buffer.getvalue()


def apply(graph: dict, control: Any, image_name: str, strength: float, *,
          ready: bool = False, operation: Any = None,
          second_name: str | None = None) -> None:
    """Put the control's nodes on the model wire of the filled graph, in place,
    following the uploaded image `image_name`. With `ready`, that image is what the file
    expects already (a drawing, a guide of a pose) and nothing is extracted from it (see
    `placed`). `operation` is the `generate` one, for a piece that reads the workflow (`$vae`, `$prompt`...).
    `second_name`: the uploaded second image, for a piece that reads one."""
    if second(control) != (second_name is not None):
        raise ValueError("a control that reads a second image needs one, and only it")
    node_id, input_name = library.require_wire(graph, control.into)
    numeric = [int(key) for key in graph if str(key).isdigit()]
    first = max(numeric, default=0) + 1
    load = str(first)
    graph[load] = {"class_type": "LoadImage", "inputs": {"image": image_name}}
    if second_name is not None:
        first += 1
        graph[str(first)] = {"class_type": "LoadImage", "inputs": {"image": second_name}}
    skipped = control.extract if ready else None
    keys = placed(control, ready=ready)
    ids = {key: str(first + 1 + index) for index, key in enumerate(keys)}
    filled = {"$model": graph[node_id]["inputs"][input_name], "$image": [load, 0],
              "$file": control.file, "$strength": strength}
    if second_name is not None:
        filled[SECOND] = [str(first), 0]
    for name, anchor in ANCHORED.items():
        if anchor in anchored(control.nodes):
            at, wired = library.require_wire(graph, getattr(operation.anchors, anchor))
            filled[name] = graph[at]["inputs"][wired]
    if used(control.nodes) & set(PROMPTED):
        filled.update(prompt_wires(graph, operation))
    for key in keys:
        node = control.nodes[key]
        inputs = {}
        for name, value in (node.get("inputs") or {}).items():
            if isinstance(value, str) and value in filled:
                value = filled[value]
            elif slots.is_link(value) and value[0] == skipped:
                value = filled["$image"]
            elif slots.is_link(value) and value[0] in ids:
                value = [ids[value[0]], value[1]]
            inputs[name] = value
        graph[ids[key]] = {"class_type": node["class_type"],
                           "_meta": {"title": node["class_type"]}, "inputs": inputs}
    graph[node_id]["inputs"][input_name] = [ids[next(reversed(control.nodes))], 0]
    for extra in control.also:
        at, wired = library.require_wire(graph, extra.into)
        graph[at]["inputs"][wired] = [ids[extra.node], extra.output]
