"""Where a block is: its place by its picture, by a view of it, or by its words alone
(free framing), as the editor's "Where" row and the chat set it."""

from __future__ import annotations

import json

import pytest

from arthouse import elements as elements_mod
from arthouse import elements_server, scene_server, scenes, server
from arthouse.scenes import Block, Scene, Who
from tests.test_edit import world  # noqa: F401  (a fixture)
from tests.test_place_picture import LINES, ROLE_REF, _applies, _cafe_and_lia, _picture, _told

SID = "scene-test-0001"


def _scene(who: list[Who], text: str = "she reads", aspect: str = "16:9") -> None:
    scenes.save(server.settings().data_dir, Scene(
        id=SID, model="wan22", aspect=aspect,
        blocks=[Block(id="a", kind="gen", prompt=text, start_plan=text, who=who)]))


def _ids(cfg) -> tuple[str, str]:
    return (elements_mod.find(cfg.data_dir, "Lia").id, elements_mod.find(cfg.data_dir, "Cafe").id)


@pytest.mark.asyncio
async def test_free_framing_leaves_the_picture_and_the_frame_to_the_text(world):  # noqa: F811
    fake, cfg, source = world
    fake.files += [ROLE_REF, LINES]
    _cafe_and_lia(cfg, source)
    # A second place with a picture, as the chat could add: it must not take the lines.
    elements_server.elements("add", name="Park", kind="place", traits="a green park",
                             generation_id=_picture(cfg, "20260101-000004-park", (1344, 768)))
    lia, cafe = _ids(cfg)
    park = elements_mod.find(cfg.data_dir, "Park").id
    _scene([Who(id=lia), Who(id=cafe, words=True), Who(id=park)], "close-up of her hands")
    out = _told(await elements_server.scene_keyframe(SID))
    assert out["status"] == "done"
    said = out["made"][0]["elements"]
    assert "Cafe by its words (free framing)" in said
    assert any(s.startswith("Park by its words (only the first place") for s in said)
    assert _applies(fake.submitted[-1]) == ["AnimaRoleRefKVApply"]
    assert "warnings" not in out  # the user chose it: nothing to warn about
    scene = scenes.load(cfg.data_dir, SID)
    used = {u["id"]: u for u in scene.blocks[0].keyframes[-1].used}
    assert used[cafe].get("words") is True and "words" not in used[lia]
    assert scene.blocks[0].keyframes[-1].place_words is None
    assert elements_server.stale_reasons(scene.blocks[0], scene.elements) == []


@pytest.mark.asyncio
async def test_changing_the_framing_dates_the_picture_and_old_scenes_stay_current(world):  # noqa: F811
    fake, cfg, source = world
    fake.files += [ROLE_REF, LINES]
    _cafe_and_lia(cfg, source)
    lia, cafe = _ids(cfg)
    _scene([Who(id=lia), Who(id=cafe)])
    await elements_server.scene_keyframe(SID)
    scene = scenes.load(cfg.data_dir, SID)
    # A scene written before `words`: no key on who nor on the picture's record.
    assert all("words" not in u for u in scene.blocks[0].keyframes[-1].used)
    assert elements_server.stale_reasons(scene.blocks[0], scene.elements) == []
    raw = json.loads(scene.model_dump_json())
    for w in raw["blocks"][0]["who"]:
        w.pop("words")
    assert Scene.model_validate(raw).blocks[0].who[1].words is False
    scene.blocks[0].who[1].words = True
    assert [c for c, _, _ in elements_server.stale_reasons(scene.blocks[0], scene.elements)] \
        == ["where"]


@pytest.mark.asyncio
async def test_a_view_without_its_own_picture_goes_by_its_words(world):  # noqa: F811
    fake, cfg, source = world
    fake.files += [ROLE_REF, LINES]
    _cafe_and_lia(cfg, source)
    told = _told(elements_server.elements("add", name="Cafe", variant="counter",
                                          look="seen from the counter"))
    assert told["status"] == "done", told
    lia, cafe = _ids(cfg)
    _scene([Who(id=lia), Who(id=cafe, variant="counter")])
    out = _told(await elements_server.scene_keyframe(SID))
    assert "Cafe:counter by its words (this view has no image of its own)" \
        in out["made"][0]["elements"]
    assert _applies(fake.submitted[-1]) == ["AnimaRoleRefKVApply"]


@pytest.mark.asyncio
async def test_a_place_of_the_wrong_shape_is_warned_and_kept_on_the_picture(world):  # noqa: F811
    fake, cfg, source = world
    fake.files += [ROLE_REF, LINES]
    _cafe_and_lia(cfg, source)
    lia, cafe = _ids(cfg)
    _scene([Who(id=lia), Who(id=cafe)], aspect="9:16")
    out = _told(await elements_server.scene_keyframe(SID))
    assert any("the place goes by its words" in w for w in out.get("warnings", []))
    scene = scenes.load(cfg.data_dir, SID)
    assert scene.blocks[0].keyframes[-1].place_words == "shape"
    where = scene_server._where(scene.blocks[0], scene, elements_mod.entries(cfg.data_dir))
    assert where == {"id": cafe, "variant": None, "words": False, "from_text": False,
                     "place_words": "shape"}


def test_the_chat_gives_free_framing_by_name_and_keeps_it(world):  # noqa: F811
    _, cfg, source = world
    _cafe_and_lia(cfg, source)
    lia, cafe = _ids(cfg)
    _scene([Who(id=lia), Who(id=cafe, words=True)])
    scene = scenes.load(cfg.data_dir, SID)
    blocks = [{"id": "a", "who": ["Lia", {"id": "Cafe"}]}]
    elements_server.fix_blocks(scene, blocks)
    assert blocks[0]["who"] == [{"id": lia, "variant": None},
                                {"id": cafe, "variant": None, "words": True}]
    blocks = [{"id": "a", "who": [{"id": "Cafe", "words": False}]}]
    elements_server.fix_blocks(scene, blocks)
    assert blocks[0]["who"] == [{"id": cafe, "variant": None, "words": False}]


def test_the_editor_sees_a_place_named_only_in_the_text(world):  # noqa: F811
    _, cfg, source = world
    _cafe_and_lia(cfg, source)
    lia, cafe = _ids(cfg)
    _scene([Who(id=lia)], "@Lia leaves @Cafe smiling")
    scene = scenes.load(cfg.data_dir, SID)
    view = scene_server.view(scene, for_page=True)
    assert view["blocks"][0]["where"] == {"id": cafe, "variant": None, "words": False,
                                          "from_text": True}


def test_a_view_is_shown_by_its_name(world):  # noqa: F811
    _, cfg, source = world
    _cafe_and_lia(cfg, source)
    elements_server.elements("add", name="Cafe", variant="counter", look="from the counter",
                             generation_id=_picture(cfg, "20260101-000005-cntr", (1344, 768)))
    entry = elements_mod.find(cfg.data_dir, "Cafe")
    entry.variants["counter"].name = "By the counter"
    elements_mod.save(cfg.data_dir, entry)
    _scene([])
    cast = scene_server._cast_entries(scenes.load(cfg.data_dir, SID))
    looks = next(c for c in cast if c["name"] == "Cafe")["looks"]
    assert [(l["id"], l["name"]) for l in looks] == [("counter", "By the counter")]
    assert elements_mod.summary(entry, long=True)["variants"]["counter"]["name"] \
        == "By the counter"


def test_a_view_chosen_in_a_block_is_in_use(world):  # noqa: F811
    _, cfg, source = world
    _cafe_and_lia(cfg, source)
    elements_server.elements("add", name="Cafe", variant="counter", look="from the counter",
                             generation_id=_picture(cfg, "20260101-000005-cntr", (1344, 768)))
    _, cafe = _ids(cfg)
    _scene([Who(id=cafe, variant="counter")])
    assert elements_server._variant_in_use(cfg.data_dir, cafe, "counter") != []


def test_the_editor_knows_whether_the_model_follows_a_place(world):  # noqa: F811
    _, cfg, source = world
    _cafe_and_lia(cfg, source)
    _scene([])
    scene = scenes.load(cfg.data_dir, SID)
    scene.image_model = "anima"
    told = elements_server.picture_with(scene)
    assert told["follows_place"] is True and told["place_needs_character"] is False
    scene.image_model = "krea2"
    told = elements_server.picture_with(scene)
    assert told["follows_place"] is True and told["place_needs_character"] is True


def test_a_name_with_spaces_is_told_how_to_write(world):  # noqa: F811
    _, cfg, _source = world
    elements_server.elements("add", name="Corner Cafe", kind="place", traits="small cafe")
    _, wrong = elements_mod.resolve("she enters @Corner Cafe", elements_mod.entries(cfg.data_dir))
    assert wrong and "written @[Corner Cafe]" in wrong[0]


def test_a_shot_from_the_elements_puts_the_first_place_in(world):  # noqa: F811
    _, cfg, source = world
    _cafe_and_lia(cfg, source)
    lia = elements_mod.find(cfg.data_dir, "Lia")
    cafe = elements_mod.find(cfg.data_dir, "Cafe")
    tl = scene_server._pkg(Scene(id=SID, model="wan22")).timeline
    blocks, _, _, _ = scene_server._shot_blocks(tl, 5, None, None, ["she reads"],
                                               [(lia, None), (cafe, None)])
    assert blocks[0]["who"] == [{"id": lia.id, "variant": None},
                                {"id": cafe.id, "variant": None}]


def test_a_pictured_first_place_keeps_its_picture_before_a_free_one(world):  # noqa: F811
    _, cfg, source = world
    _cafe_and_lia(cfg, source)
    elements_server.elements("add", name="Park", kind="place", traits="a green park",
                             generation_id=_picture(cfg, "20260101-000004-park", (1344, 768)))
    cafe = elements_mod.find(cfg.data_dir, "Cafe")
    park = elements_mod.find(cfg.data_dir, "Park")
    from pathlib import Path

    from arthouse import modelpkg
    pkg = modelpkg.load_package(Path(__file__).parents[1] / "models" / "anima")
    controls, why = elements_server._choose_controls(
        [(cafe, None), (park, None)], pkg, (1344, 768), None, {park.id})
    assert why[(cafe.id, None)] == "by its image"
    assert [c["kind"] for c in controls] == ["lines"]


def test_a_view_asked_for_again_is_not_turned_into_free_framing(world):  # noqa: F811
    _, cfg, source = world
    _cafe_and_lia(cfg, source)
    elements_server.elements("add", name="Cafe", variant="counter", look="from the counter",
                             generation_id=_picture(cfg, "20260101-000005-cntr", (1344, 768)))
    elements_server.elements("add", name="Lia", variant="winter", look="a long coat")
    lia, cafe = _ids(cfg)
    _scene([Who(id=lia), Who(id=cafe, words=True)])
    scene = scenes.load(cfg.data_dir, SID)
    blocks = [{"id": "a", "who": [{"id": "Cafe", "variant": "counter"},
                                  {"id": "Lia", "variant": "winter", "words": True}]}]
    elements_server.fix_blocks(scene, blocks)
    # The view the chat asked for stays; `words` on a character changes nothing.
    assert blocks[0]["who"] == [{"id": cafe, "variant": "counter"},
                                {"id": lia, "variant": "winter", "words": True}]
