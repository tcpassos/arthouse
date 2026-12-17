"""A place's picture on the Elements page: made wide and empty from its words, or taken
whole from an image; its views take their picture from an image."""
from __future__ import annotations

import json

from arthouse import elements as elements_mod
from arthouse import elements_page, elements_server, server
from tests.test_edit import world  # noqa: F401  (a fixture)
from tests.test_elements_page import _out, _page, _portrait_of, _save
from tests.test_place_picture import _picture


def _cafe(traits: str = "small wooden cafe, big window") -> elements_mod.Entry:
    elements_server.elements("add", name="Cafe", kind="place", traits=traits)
    return elements_mod.find(server.settings().data_dir, "Cafe")


def test_a_place_s_picture_is_made_wide_empty_and_from_its_words_alone(world):  # noqa: F811
    _, _cfg, _source = world
    cafe = _cafe()
    gen = _portrait_of(cafe.id)
    assert gen is not None and not gen.control
    assert gen.width > gen.height  # the scene's wide shape
    assert "no humans" in gen.prompt and "small wooden cafe" in gen.prompt
    assert "upper body" not in gen.prompt
    # With a picture already, the next ones still go by the words (no face to keep).
    gen2 = _portrait_of(cafe.id)
    assert gen2 is not None and not gen2.control


def test_a_place_without_words_or_a_view_gets_no_picture_from_words(world):  # noqa: F811
    _, cfg, _ = world
    cafe = _cafe()
    out = _out(_page("portrait", id=cafe.id, portraits=1, draft={"traits": "  "}))
    assert out["code"] == "needs_words"
    elements_server.elements("add", name="Cafe", variant="counter",
                             generation_id=_picture(cfg, "20260101-000005-cntr", (1344, 768)))
    out = _out(_page("portrait", id=cafe.id, portraits=1, variant="counter"))
    assert out["code"] == "view_from_an_image"


def test_objects_and_styles_get_no_portraits(world):  # noqa: F811
    _, cfg, _ = world
    elements_server.elements("add", name="Umbrella", kind="object", traits="red umbrella")
    umbrella = elements_mod.find(cfg.data_dir, "Umbrella")
    out = _out(_page("portrait", id=umbrella.id, portraits=1))
    assert "characters and places" in out["error"]


def test_a_place_s_picture_is_kept_whole_and_says_which_scenes_it_fits(world):  # noqa: F811
    _, cfg, _ = world
    cafe = _cafe()
    wide = _picture(cfg, "20260101-000006-wide", (1600, 900))
    out = _save(id=cafe.id, seen=cafe.version, picture={"generation_id": wide, "rect": None})
    assert out["status"] == "done", out
    cafe = elements_mod.find(cfg.data_dir, "Cafe")
    pic = elements_mod.anchor(cafe)
    from PIL import Image
    with Image.open(elements_mod.picture_path(cfg.data_dir, cafe, pic)) as img:
        assert img.size == (1600, 900)
    seen = next(e for e in json.loads(elements_page.elements_view())["entries"]
                if e["id"] == cafe.id)
    assert "16:9" in seen["fits"][""] and "9:16" not in seen["fits"][""]


def test_a_view_of_a_place_needs_no_words(world):  # noqa: F811
    _, cfg, _ = world
    cafe = _cafe()
    told = json.loads(elements_server.elements(
        "add", name="Cafe", variant="counter",
        generation_id=_picture(cfg, "20260101-000005-cntr", (1344, 768)))[0])
    assert told["status"] == "done", told
    out = _save(id=cafe.id, seen=elements_mod.find(cfg.data_dir, "Cafe").version,
                variants={"window": {"name": "By the window", "new": True,
                                     "picture": {"generation_id": _picture(
                                         cfg, "20260101-000007-wind", (1344, 768))}}})
    assert out["status"] == "done", out
    # A character's look still needs its words.
    elements_server.elements("add", name="Mira", traits="green eyes", look="coat")
    mira = elements_mod.find(cfg.data_dir, "Mira")
    out = _save(id=mira.id, seen=mira.version, variants={"winter": {"name": "W", "new": True}})
    assert out["code"] == "variant_needs_look"


def test_the_page_knows_which_models_follow_a_place(world):  # noqa: F811
    import asyncio
    told = json.loads(asyncio.run(elements_page.elements_models()))
    by = {p["name"]: p for p in told["packages"]}
    if "anima" in by:
        assert by["anima"]["follows_place"] is True
    if "krea2" in by:
        assert by["krea2"]["follows_place"] is False
