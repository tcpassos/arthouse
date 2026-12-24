"""Workflow slots — the contract between a model package and its ComfyUI graph.

A slot names WHERE a value enters a workflow, so the render layer never needs to
know a graph's shape. A slot spec takes three forms:

  "67.value"                                  a node id + input (split on the LAST dot,
                                              because subgraph ids look like "166:165")
  {class_type: AnimaPrompt, input: positive}  an anchor by node type — survives a
                                              re-export, which renumbers node ids.
                                              Optional `title` disambiguates.
  [spec, spec, ...]                           several targets set to the same value
                                              (a seed wired into two nodes, two text
                                              encoders fed the same prompt)

Resolution is strict: a slot that matches nothing, matches ambiguously, or points
at a linked input is an error at package-load time, not a silent no-op at render.
"""
from __future__ import annotations

import copy
from typing import Any

#: One resolved target: (node id, input name).
Target = tuple[str, str]


class SlotError(ValueError):
    """A slot spec that cannot be resolved against a workflow graph."""


def is_link(value: Any) -> bool:
    """ComfyUI API format encodes a connection as [source_node_id, output_index]."""
    return isinstance(value, list) and len(value) == 2 and isinstance(value[1], int)


def find_nodes(graph: dict, class_type: str, title: str | None = None) -> list[str]:
    """Node ids of `class_type`, optionally narrowed to a `_meta.title`."""
    return [
        nid for nid, node in graph.items()
        if isinstance(node, dict) and node.get("class_type") == class_type
        and (title is None or (node.get("_meta") or {}).get("title") == title)
    ]


def _resolve_one(graph: dict, name: str, spec: Any) -> Target:
    if isinstance(spec, str):
        node_id, sep, input_name = spec.rpartition(".")
        if not sep or not node_id or not input_name:
            raise SlotError(f"slot '{name}': '{spec}' is not '<node id>.<input>'")
        node = graph.get(node_id)
        if not isinstance(node, dict):
            raise SlotError(f"slot '{name}': node '{node_id}' is not in the workflow")
    elif isinstance(spec, dict):
        class_type, input_name, title = spec.get("class_type"), spec.get("input"), spec.get("title")
        if not class_type or not input_name:
            raise SlotError(f"slot '{name}': an anchor needs 'class_type' and 'input'")
        matches = find_nodes(graph, class_type, title)
        label = f"class_type '{class_type}'" + (f" titled '{title}'" if title else "")
        if not matches:
            raise SlotError(f"slot '{name}': no node with {label} in the workflow")
        if len(matches) > 1:
            raise SlotError(
                f"slot '{name}': {len(matches)} nodes with {label} ({', '.join(sorted(matches))}) "
                "— add 'title' or use a list of '<node id>.<input>' targets")
        node_id, node = matches[0], graph[matches[0]]
    else:
        raise SlotError(f"slot '{name}': unsupported spec {spec!r}")

    inputs = node.get("inputs") or {}
    if input_name not in inputs:
        raise SlotError(f"slot '{name}': node '{node_id}' ({node.get('class_type')}) "
                        f"has no input '{input_name}'")
    if is_link(inputs[input_name]):
        raise SlotError(f"slot '{name}': '{node_id}.{input_name}' is wired from another node; "
                        "point the slot at the node that holds the literal value")
    return node_id, input_name


def resolve(graph: dict, name: str, spec: Any) -> list[Target]:
    """Resolve a slot spec to its concrete (node id, input) targets. Raises SlotError."""
    specs = spec if isinstance(spec, list) else [spec]
    if not specs:
        raise SlotError(f"slot '{name}': empty target list")
    return [_resolve_one(graph, name, s) for s in specs]


def apply(graph: dict, targets: list[Target], value: Any) -> None:
    """Write `value` into every target (the graph is mutated in place)."""
    for node_id, input_name in targets:
        graph[node_id]["inputs"][input_name] = value


def wire(graph: dict, wires: dict[str, str]) -> None:
    """Point linked inputs of `graph` at other nodes: "node.input" to "node.output"."""
    for target, source in wires.items():
        node_id, _, key = target.rpartition(".")
        from_id, _, output = source.rpartition(".")
        if not is_link((graph.get(node_id) or {}).get("inputs", {}).get(key)):
            raise SlotError(f"wire '{target}' is not a linked input of the workflow")
        if from_id not in graph or not output.isdigit():
            raise SlotError(f"wire '{target}' reads '{source}', which is not a node's output")
        graph[node_id]["inputs"][key] = [from_id, int(output)]


def wired(graph: dict, wires: dict[str, str]) -> dict:
    """A copy of `graph` with `wires` in place."""
    graph = copy.deepcopy(graph)
    wire(graph, wires)
    return graph


def reached(graph: dict, node: str) -> set[str]:
    """The nodes `node` needs, itself included."""
    found, todo = set(), [node]
    while todo:
        one = todo.pop()
        if one in found or one not in graph:
            continue
        found.add(one)
        todo += [value[0] for value in (graph[one].get("inputs") or {}).values() if is_link(value)]
    return found
