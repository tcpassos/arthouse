"""The texts of arthouse's pages, in every language there is a table for.

Each page asks for its texts by key (`T('timeline.generate_image')`). The tables are
`locales/<tag>.json` (en.json is complete; any other may leave a key out, and the page
shows the English one). When a page is served, the tables of its namespace are put
into it, so the page needs no other request. See locales/README.md.
"""
from __future__ import annotations

import functools
import json
from importlib import resources
from typing import Any

#: Where the tables go in a page: its empty `#i18n` script.
MARKER = '<script type="application/json" id="i18n">{}</script>'


def tables() -> dict[str, dict[str, str]]:
    """Every language's table, by its tag (en, pt-BR, ...)."""
    out: dict[str, dict[str, str]] = {}
    for item in sorted(resources.files("arthouse").joinpath("locales").iterdir(), key=lambda p: p.name):
        if item.name.endswith(".json"):
            out[item.name[:-5]] = json.loads(item.read_text(encoding="utf-8"))
    return out


def words(key: str, **values: str) -> dict[str, str]:
    """One text in every language that has it, by tag, with its `{placeholders}` filled:
    for a page that is not arthouse's (the media page) and picks the user's language
    itself. A table that leaves the key out is left out; English is always there."""
    out = {}
    for tag, table in tables().items():
        if key in table:
            text = table[key]
            for name, value in values.items():
                text = text.replace("{" + name + "}", value)
            out[tag] = text
    if "en" not in out:
        raise KeyError(key)
    return out


@functools.cache
def page(name: str, namespace: str) -> str:
    """The page `name` (a file of the package) with its texts in it."""
    html = resources.files("arthouse").joinpath(name).read_text(encoding="utf-8")
    if html.count(MARKER) != 1:
        raise RuntimeError(f"{name} has no single place for its texts")
    prefix = f"{namespace}."
    texts: dict[str, Any] = {tag: {k: v for k, v in table.items() if k.startswith(prefix)}
                             for tag, table in tables().items()}
    # A "</script>" in a text would end the script: "<" is written as \u003c.
    blob = json.dumps(texts, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    return html.replace(MARKER, MARKER.replace("{}", blob))
