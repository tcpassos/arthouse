"""Optional files a package can ask ComfyUI for, and nodes spliced in only when used.

A library entry names a ComfyUI model folder (`GET /models/<folder>`) and the render
param that receives one of its files. A filename param is an ordinary workflow slot.
A stack param is a list of `{name, strength}`: each item becomes one loader node,
wired in order onto a single existing wire. With no items, the graph is unchanged.
Nothing here names a model family or a file.
"""
from __future__ import annotations

from typing import Any

from arthouse.render import slots


def parse_stack(value: Any, *, strength_default: float) -> list[dict[str, Any]]:
    """A list of loaders. `None` and `[]` both mean "do not splice"."""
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
    return parsed


def _unsafe_name(name: str) -> bool:
    """ComfyUI names may include a subfolder. They may not leave that folder."""
    if any(c in name for c in "\n\r\x00"):
        return True
    parts = name.replace("\\", "/").split("/")
    return any(part in ("", ".", "..") for part in parts)


def apply_stack(graph: dict, insert: Any, items: list[dict[str, Any]]) -> None:
    """Splice one loader per item onto the wire `insert.into`. No items, no change."""
    if not items:
        return
    node_id, input_name = _wire(graph, insert.into)
    link = graph[node_id]["inputs"][input_name]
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
    graph[node_id]["inputs"][input_name] = link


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
    target = wanted.replace("\\", "/").casefold()
    return any(name.replace("\\", "/").casefold() == target for name in files)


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
