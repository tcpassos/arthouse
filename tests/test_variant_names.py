"""Two looks (or views) never show under one name: the page and the chat refuse it, with
no case and no accents, once all of a save's changes are in."""
from __future__ import annotations

import json

from arthouse import elements as elements_mod
from arthouse import elements_server
from tests.test_edit import world  # noqa: F401  (a fixture)
from tests.test_elements_page import _save


def _mira() -> elements_mod.Entry:
    elements_server.elements("add", name="Mira", traits="green eyes", look="coat")
    elements_server.elements("add", name="Mira", variant="summer", look="light dress")
    entry = elements_mod.find(elements_server.srv.settings().data_dir, "Mira")
    assert entry is not None
    return entry


def test_the_page_refuses_a_name_another_look_shows(world):  # noqa: F811
    mira = _mira()
    out = _save(id=mira.id, seen=mira.version,
                variants={"beach": {"name": "SUMMER", "look": "swimsuit", "new": True}})
    assert out.get("code") == "variant_name_taken", out
    out = _save(id=mira.id, seen=mira.version,
                variants={"verao": {"name": "Verão", "look": "swimsuit", "new": True},
                          "summer": {"name": "Verao"}})
    assert out.get("code") == "variant_name_taken", out


def test_two_names_may_swap_in_one_save(world):  # noqa: F811
    mira = _mira()
    out = _save(id=mira.id, seen=mira.version,
                variants={"winter": {"name": "Winter", "look": "parka", "new": True}})
    assert out["status"] == "done", out
    mira = elements_mod.find(elements_server.srv.settings().data_dir, "Mira")
    out = _save(id=mira.id, seen=mira.version,
                variants={"summer": {"name": "Winter"}, "winter": {"name": "Summer"}})
    assert out["status"] == "done", out
    mira = elements_mod.find(elements_server.srv.settings().data_dir, "Mira")
    assert mira.variants["summer"].name == "Winter" and mira.variants["winter"].name == "Summer"


def test_the_chat_refuses_a_variant_word_another_look_shows(world):  # noqa: F811
    mira = _mira()
    out = _save(id=mira.id, seen=mira.version, variants={"summer": {"name": "Praia"}})
    assert out["status"] == "done", out
    told = json.loads(elements_server.elements("add", name="Mira", variant="praia",
                                               look="swimsuit")[0])
    assert told["status"] == "error" and "one name" in told["error"], told
    mira = elements_mod.find(elements_server.srv.settings().data_dir, "Mira")
    assert "praia" not in mira.variants


def test_an_older_clash_blocks_nothing_else(world):  # noqa: F811
    mira = _mira()
    data_dir = elements_server.srv.settings().data_dir
    mira.variants["beach"] = elements_mod.Variant(name="Summer", look="swimsuit")
    elements_mod.save(data_dir, mira)
    told = json.loads(elements_server.elements("update", name="Mira", traits="grey eyes")[0])
    assert told["status"] == "done", told
    mira = elements_mod.find(data_dir, "Mira")
    out = _save(id=mira.id, seen=mira.version, fields={"look": "long coat"})
    assert out["status"] == "done", out


def test_an_older_clash_hides_no_new_one_and_fixing_part_of_it_is_fine(world):  # noqa: F811
    mira = _mira()
    data_dir = elements_server.srv.settings().data_dir
    mira.variants["beach"] = elements_mod.Variant(name="Summer", look="swimsuit")
    mira.variants["sun"] = elements_mod.Variant(name="SUMMER", look="shorts")
    elements_mod.save(data_dir, mira)
    mira = elements_mod.find(data_dir, "Mira")
    out = _save(id=mira.id, seen=mira.version,
                variants={"w1": {"name": "Winter", "look": "parka", "new": True},
                          "w2": {"name": "winter", "look": "coat", "new": True}})
    assert out.get("code") == "variant_name_taken", out
    out = _save(id=mira.id, seen=mira.version, variants={"summer": None})
    assert out["status"] == "done", out
