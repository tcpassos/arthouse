"""The pages' texts: every key a page asks for is in English, every language's table
has only known keys with the same {placeholders}, and nothing a translator writes can
add markup to a page."""
from __future__ import annotations

import json
import re
from importlib import resources

import pytest

from arthouse import i18n

PAGES = {"timeline.html": "timeline", "elements.html": "elements"}
KEY = re.compile(r"(?<![\w$.])(T|tn)\('([^']*)'")


def _source(name: str) -> str:
    return resources.files("arthouse").joinpath(name).read_text(encoding="utf-8")


def _asked(name: str) -> set[str]:
    return {key if fn == "T" else f"{key}.other" for fn, key in KEY.findall(_source(name))}


FORMS = ("zero", "one", "two", "few", "many", "other")


def _base(key: str, en: dict[str, str]) -> str:
    """The English key a translated key answers to: `x.few` answers to `x.other`."""
    stem, _, form = key.rpartition(".")
    return f"{stem}.other" if form in FORMS and f"{stem}.other" in en else key


def _vars(src: str, start: int) -> set[str] | None:
    """The names in the `{...}` object literal at src[start], or None if there is none."""
    if src[start] != "{":
        return None
    depth, i, names, item = 0, start, set(), ""
    while True:
        c = src[i]
        if c in "'\"`":
            j = src.index(c, i + 1)
            item += src[i:j + 1] if depth == 1 else ""
            i = j + 1
            continue
        if c in "([{":
            depth += 1
            if depth == 1:
                i += 1
                continue
        elif c in ")]}":
            depth -= 1
            if depth == 0:
                break
        if depth == 1 and c == ",":
            names.add(re.match(r"\s*([\w$]+)", item).group(1))
            item = ""
        elif depth == 1:
            item += c
        i += 1
    if item.strip():
        names.add(re.match(r"\s*([\w$]+)", item).group(1))
    return names


def test_every_key_a_page_asks_for_is_in_english():
    en = i18n.tables()["en"]
    for name, ns in PAGES.items():
        asked = _asked(name)
        assert asked, name
        assert all(k.startswith(f"{ns}.") for k in asked), name
        assert not asked - set(en), sorted(asked - set(en))
        # Only literal keys: T(` or T(x would hide a key from this test.
        assert not re.search(r"(?<![\w$.])(T|tn)\((?!'|key[,)]|k,)", _source(name)), name
        assert "Lg(" not in _source(name)


#: Keys the server asks for itself, for a page that is not arthouse's (the media page).
SERVER = re.compile(r'i18n\.words\("([^"]+)"')


def _server_asked() -> set[str]:
    return set(SERVER.findall(resources.files("arthouse").joinpath("server.py").read_text(encoding="utf-8")))


def _key_page_asked() -> set[str]:
    """The texts of arthouse's key page (arthouse.keys), which the server writes itself."""
    src = resources.files("arthouse").joinpath("keys.py").read_text(encoding="utf-8")
    return set(re.findall(r"[\"'](keys\.[a-z_]+)[\"']", src))


def test_every_key_the_key_page_asks_for_is_in_english():
    asked = _key_page_asked()
    assert "keys.title" in asked and not asked - set(i18n.tables()["en"])


def test_every_key_the_server_asks_for_is_in_english():
    asked = _server_asked()
    assert asked and all(k.startswith("media.") for k in asked), asked
    assert not asked - set(i18n.tables()["en"])


def test_english_has_no_key_no_page_asks_for():
    asked = set().union(*(_asked(n) for n in PAGES)) | _server_asked() | _key_page_asked()
    en = i18n.tables()["en"]
    unused = [k for k in en if _base(k, en) not in asked]
    assert not unused, unused


def test_each_call_passes_the_placeholders_of_its_text():
    """T('k', {a, b}) fills {a} and {b}; tn('k', n, {...}) also fills {n}."""
    en, holes = i18n.tables()["en"], re.compile(r"\{(\w+)\}")
    call = re.compile(r"(?<![\w$.])(T|tn)\('([^']*)'\s*(?:,\s*)?")
    for name in PAGES:
        src = _source(name)
        for m in call.finditer(src):
            fn, key, at = m.group(1), m.group(2), m.end()
            if fn == "tn":  # skip the count argument
                depth, i = 0, at
                while not (depth == 0 and src[i] in ",)"):
                    depth += src[i] in "([{"
                    depth -= src[i] in ")]}"
                    i += 1
                at = i + 1 if src[i] == "," else i
                while src[at] == " ":
                    at += 1
                texts = [v for k, v in en.items() if k.rpartition(".")[0] == key]
            else:
                texts = [en[key]]
            given = (_vars(src, at) or set()) | ({"n"} if fn == "tn" else set())
            for text in texts:
                assert set(holes.findall(text)) <= given, (name, key, given)


@pytest.mark.parametrize("tag", sorted(i18n.tables()))
def test_each_table_matches_english(tag):
    en, table = i18n.tables()["en"], i18n.tables()[tag]
    # Any plural form the language needs (x.few, x.many...) answers to English x.other.
    assert all(_base(k, en) in en for k in table), sorted(k for k in table if _base(k, en) not in en)
    holes = re.compile(r"\{(\w+)\}")
    for key, text in table.items():
        assert isinstance(text, str), key
        assert set(holes.findall(text)) <= set(holes.findall(en[_base(key, en)])), key
        # Markup only as bold: a table cannot add anything else to a page.
        assert not re.search(r"<(?!/?b>)|&|\"", text), (tag, key, text)
        assert "·" not in text, key


def test_portuguese_is_complete():
    assert set(i18n.tables()["pt-BR"]) == set(i18n.tables()["en"])


def test_a_page_is_served_with_its_own_texts_only():
    html = i18n.page("timeline.html", "timeline")
    blob = re.search(r'<script type="application/json" id="i18n">(.*?)</script>', html, re.DOTALL)
    texts = json.loads(blob.group(1))
    assert {"en", "pt-BR"} <= set(texts) and texts["pt-BR"]["timeline.undo"] == "Desfazer"
    assert all(k.startswith("timeline.") for t in texts.values() for k in t)
    assert "</b>" not in blob.group(1)  # written as \u003c/b>
