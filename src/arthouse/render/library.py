"""Optional files a package can ask ComfyUI for, and nodes spliced in only when used.

A library entry names a ComfyUI model folder (`GET /models/<folder>`) and the render
param that receives one of its files. A filename param is an ordinary workflow slot.
A stack param is a list of `{name, strength}`: each item becomes one loader node,
wired in order onto a single existing wire. With no items, the graph is unchanged.
Nothing here names a model family or a file.
"""
from __future__ import annotations

import re
from typing import Any

from arthouse.render import slots


def parse_stack(value: Any, *, strength_default: float,
                paired: bool = False) -> list[dict[str, Any]]:
    """A list of loaders. `None` and `[]` both mean "do not splice". With `paired`, an
    item may also name its low-noise file in `low`."""
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError("expected a list of {name, strength}")
    parsed: list[dict[str, Any]] = []
    for index, raw in enumerate(value):
        where = f"item {index}"
        if not isinstance(raw, dict):
            raise ValueError(f"{where} must be an object with 'name'")
        extra = sorted(set(raw) - {"name", "strength"})
        low = raw.get("low") if paired else None
        if paired:
            extra = []  # an agent's stray key is dropped, not refused
            if low is not None and (not isinstance(low, str) or not low.strip()
                                    or _unsafe_name(low)):
                raise ValueError(f"{where}: 'low' must be a file ComfyUI lists")
        if extra:
            raise ValueError(f"{where}: unknown field(s): {', '.join(extra)}")
        name = raw.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"{where}: 'name' must be a non-empty string")
        if _unsafe_name(name):
            raise ValueError(f"{where}: 'name' must be a file ComfyUI lists, not a path")
        strength = raw.get("strength", strength_default)
        if isinstance(strength, bool) or not isinstance(strength, (int, float)):
            raise ValueError(f"{where}: 'strength' must be a number")
        parsed.append({"name": name, "strength": float(strength)})
        if low is not None:
            parsed[-1]["low"] = low
    return parsed


_HALF = re.compile(r"(?:(?<![A-Za-z])|(?<=[a-z])(?=[A-Z]))(?:[Hh]igh|HIGH|[Ll]ow|LOW)(?![a-z])")


def half(name: str) -> str | None:
    """"high" or "low" when the file name says which model it is for."""
    found = {m.group().lower() for m in _HALF.finditer(name.replace("\\", "/").split("/")[-1])}
    return found.pop() if len(found) == 1 else None


def other_half(name: str, files: list[str]) -> list[str]:
    """The files whose name is `name` with one "high" swapped for "low", or back."""
    found: list[str] = []
    for match in re.finditer(r"high|low", name, re.IGNORECASE):
        word = match.group()
        swap = "low" if word.lower() == "high" else "high"
        swap = swap.upper() if word.isupper() else swap.capitalize() if word[0].isupper() else swap
        wanted = (name[:match.start()] + swap + name[match.end():]).casefold()
        found += [f for f in files if f.casefold() == wanted and f not in found]
    return found


def sides(item: dict[str, Any]) -> tuple[str | None, str | None]:
    """The (high-noise, low-noise) files one item loads. A name that says neither
    goes on both models."""
    if item.get("low"):
        return item["name"], item["low"]
    said = half(item["name"])
    if said == "high":
        return item["name"], None
    if said == "low":
        return None, item["name"]
    return item["name"], item["name"]


def pair(items: list[dict[str, Any]], files: list[str]) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    """Find the other half of each item among `files`: (items, notes, problems).

    An item that names its `low` is left alone. Otherwise the other half is the one
    file whose name swaps "high" for "low"; passing the low-noise file finds the
    high-noise one the same way. A name that says which half it is, with no other
    half on disk, goes on that model only."""
    out: list[dict[str, Any]] = []
    notes: list[str] = []
    problems: list[str] = []
    for item in items:
        name = item["name"]
        if item.get("low") or not file_installed(files, name):
            out.append(item)
            continue
        others = other_half(name, files)
        said = half(name)
        if len(others) == 1:
            high, low = (name, others[0]) if is_high(name, others[0]) else (others[0], name)
            out.append({"name": high, "strength": item["strength"], "low": low})
            notes.append(f"LoRA applied as a pair: {high} and {low}")
        elif len(others) > 1:
            problems.append(f"'{name}' has more than one possible other half: "
                            f"{', '.join(others)}. Ask the person which, and pass it as 'low'.")
        elif said:
            out.append(item)
            notes.append(f"'{name}' has no {'low' if said == 'high' else 'high'}-noise half "
                         f"here: it is applied to the {said}-noise model only")
        else:
            out.append(item)
    return out, notes, problems


def is_high(name: str, other: str) -> bool:
    """True when `name` is the high-noise one of two names that differ in one word."""
    for a, b in zip(name.casefold(), other.casefold(), strict=False):
        if a != b:
            return a == "h"
    return True


def _unsafe_name(name: str) -> bool:
    """ComfyUI names may include a subfolder. They may not leave that folder."""
    if any(c in name for c in "\n\r\x00"):
        return True
    parts = name.replace("\\", "/").split("/")
    return any(part in ("", ".", "..") for part in parts)


def apply_stack(graph: dict, insert: Any, items: list[dict[str, Any]], *,
                partial: bool = False) -> list[str]:
    """Splice one loader per item onto the wire `insert.into`. No items, no change.
    With `partial` (a workflow's single-file form, which has one model where the
    main form has two), a wire the graph lacks is passed over. Returns the files that
    went on no wire."""
    if not items:
        return []
    if isinstance(insert.into, list):
        placed: set[str] = set()
        wanted: set[str] = set()
        for index, wire in enumerate(insert.into):
            mine = [{"name": file, "strength": item["strength"]} for item in items
                    if (file := sides(item)[index])]
            wanted |= {m["name"] for m in mine}
            if partial and not wires_found(graph, [wire]):
                continue
            _splice(graph, insert, wire, mine)
            placed |= {m["name"] for m in mine}
        return sorted(wanted - placed)
    _splice(graph, insert, insert.into, items)
    return []


def wires_found(graph: dict, wires: list[Any]) -> bool:
    """Whether at least one of `wires` is in the graph."""
    for wire in wires:
        try:
            _wire(graph, wire)
            return True
        except slots.SlotError:
            continue
    return False


def apply_loaders(graph: dict, placed: dict[str, tuple[list[slots.Target], Any]],
                  entries: list[Any]) -> list[str]:
    """Swap the loader node of each file whose extension a library kind loads with
    another node (a GGUF file, say). `placed` holds, by param, the targets its value
    went into and the value. Returns the node types put in."""
    used: list[str] = []
    for entry in entries:
        for param in (entry.param, getattr(entry, "pair", None)):
            if param not in placed:
                continue
            found, value = placed[param]
            if not isinstance(value, str) or "." not in value:
                continue
            loader = entry.loaders.get("." + value.rsplit(".", 1)[-1].lower())
            if loader is None:
                continue
            for node_id, input_name in found:
                node = graph[node_id]
                node["class_type"] = loader.class_type
                node["inputs"] = {loader.input or input_name: value}
                node.setdefault("_meta", {})["title"] = (node.get("_meta") or {}).get(
                    "title") or loader.class_type
            used.append(loader.class_type)
    return used


def _splice(graph: dict, insert: Any, into: Any, items: list[dict[str, Any]]) -> None:
    if not items:
        return
    node_id, input_name = _wire(graph, into)
    link = first = graph[node_id]["inputs"][input_name]
    readers = [(node_id, input_name)]
    if getattr(insert, "shared", False):
        readers += [(other, key) for other, node in graph.items() if other != node_id
                    for key, value in (node.get("inputs") or {}).items() if value == first]
    for item in items:
        new_id = _fresh_id(graph)
        graph[new_id] = {
            "class_type": insert.class_type,
            "_meta": {"title": insert.class_type},
            "inputs": {
                insert.model_input: link,
                insert.name_input: item["name"],
                insert.strength_input: item["strength"],
            },
        }
        link = [new_id, insert.output]
    for reader, key in readers:
        graph[reader]["inputs"][key] = link


def require_wire(graph: dict, into: Any) -> slots.Target:
    """Fail at package load unless `into` is one linked input. Returns that target."""
    return _wire(graph, into)


def _wire(graph: dict, into: Any) -> slots.Target:
    """The (node, input) a stack splices onto. It must already be a link."""
    label = f"class_type '{into.class_type}'" + (f" titled '{into.title}'" if into.title else "")
    matches = slots.find_nodes(graph, into.class_type, into.title)
    if not matches:
        raise slots.SlotError(f"insert target: no node with {label}")
    if len(matches) > 1:
        raise slots.SlotError(
            f"insert target: {len(matches)} nodes with {label} — set 'title'")
    node_id = matches[0]
    inputs = graph[node_id].get("inputs") or {}
    if into.input not in inputs:
        raise slots.SlotError(
            f"insert target: node '{node_id}' has no input '{into.input}'")
    if not slots.is_link(inputs[into.input]):
        raise slots.SlotError(
            f"insert target: '{node_id}.{into.input}' is not a wire from another node")
    return node_id, into.input


def _fresh_id(graph: dict) -> str:
    numeric = [int(key) for key in graph if str(key).isdigit()]
    candidate = max(numeric, default=0) + 1
    while str(candidate) in graph:
        candidate += 1
    return str(candidate)


def file_installed(files: list[str], wanted: str) -> bool:
    """True when `wanted` is one of `files`, ignoring case and slash direction."""
    return listed_as(files, wanted) is not None


def same_file(one: str, other: str) -> bool:
    """Whether two names are of one file, ignoring case and slash direction."""
    return one.replace("\\", "/").casefold() == other.replace("\\", "/").casefold()


def listed_as(files: list[str], wanted: str) -> str | None:
    """`wanted` as ComfyUI spells it in `files`, which is how a workflow has to name it (a
    ComfyUI on Windows lists `sub\\x.safetensors`). None when it is not one of them."""
    return next((name for name in files if name == wanted), None) or next(
        (name for name in files if same_file(name, wanted)), None)


def narrow(files: list[str], query: str | None, limit: int) -> tuple[list[str], int]:
    """Files whose path contains every word in `query`, capped at `limit`.

    Returns (page, total_matches). Matching ignores case and slash direction, so a
    name ComfyUI reports with backslashes still matches a query typed with slashes.
    """
    words = [w.casefold() for w in (query or "").split() if w]
    matched = [
        name for name in files
        if all(word in name.replace("\\", "/").casefold() for word in words)
    ]
    matched.sort(key=lambda name: name.replace("\\", "/").casefold())
    return matched[:limit], len(matched)
