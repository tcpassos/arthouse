"""The Elements page's server side: what it reads, saving with a check per field, a
picture cut from an image, a new name written in the scenes, taking out and back."""
from __future__ import annotations

import json

import pytest
from PIL import Image

from arthouse import cast as cast_mod
from arthouse import cast_server, elements_page, scenes, server
from arthouse.render import generate as gen_mod
from arthouse.scenes import Block, Scene, Take
from tests.test_edit import world  # noqa: F401  (a fixture)


def _out(result) -> dict:
    return json.loads(result.content[0].text)


def _save(**kw) -> dict:
    return _out(elements_page.elements_page("save", **kw))


def _mira(source=None) -> cast_mod.Entry:
    cast_server.cast("add", name="Mira", traits="green eyes", look="yellow raincoat",
                     generation_id=source.id if source else None)
    return cast_mod.find(server.settings().data_dir, "Mira")


# --- the model ------------------------------------------------------------------------------

def test_an_entry_from_a_newer_arthouse_is_still_read(tmp_path):
    raw = {"id": "cast-mira-0001", "name": "Mira", "someday": 1,
           "variants": {"winter": {"look": "coat", "later": True}}}
    entry = cast_mod.Entry.model_validate(raw)
    assert entry.variants["winter"].look == "coat" and entry.variants["winter"].name == ""


def test_save_notes_the_version_each_field_changed_in(tmp_path):
    entry = cast_mod.Entry(id="cast-mira-0001", name="Mira", traits="green eyes")
    cast_mod.save(tmp_path, entry)
    entry.look = "red coat"
    entry.variants["winter"] = cast_mod.Variant(look="scarf")
    cast_mod.touch(entry)
    cast_mod.save(tmp_path, entry)
    kept = cast_mod.load(tmp_path, entry.id)
    assert kept.field_versions == {"look": 2, "variant:winter": 2}


def test_a_new_name_keeps_each_mention_s_variant():
    mira = cast_mod.Entry(id="cast-mira-0001", name="Mira Sol")
    text = "@Mira:winter runs; @Mira-chan stays; @Miranda waits; @Mira- then @Mira-:x"
    assert cast_mod.renamed(text, "Mira", mira) == (
        "@[Mira Sol]:winter runs; @Mira-chan stays; @Miranda waits; @[Mira Sol]- then "
        "@[Mira Sol]:x")


def test_an_entry_taken_out_can_be_put_back(tmp_path):
    entry = cast_mod.Entry(id="cast-mira-0001", name="Mira")
    cast_mod.save(tmp_path, entry)
    token = cast_mod.move_out(tmp_path, entry)
    assert cast_mod.entries(tmp_path) == []
    assert cast_mod.restore(tmp_path, token).name == "Mira"
    with pytest.raises(cast_mod.CastError):
        cast_mod.restore(tmp_path, token)
    with pytest.raises(cast_mod.CastError):
        cast_mod.restore(tmp_path, "../../etc")


# --- the page -------------------------------------------------------------------------------

def test_the_page_creates_an_entry_and_reads_it_back(world):  # noqa: F811
    out = _save(fields={"name": "Nora", "kind": "character", "traits": "tall",
                        "look": "grey coat"},
                variants={"Inverno": {"name": "Inverno", "look": "wool hat"}})
    assert out["status"] == "done" and out["entry"]["name"] == "Nora"
    assert out["entry"]["variants"] == [{"key": "inverno", "name": "Inverno", "look": "wool hat",
                                         "photo": None}]
    seen = json.loads(elements_page.elements_view())
    assert [e["name"] for e in seen["entries"]] == ["Nora"]
    taken = _out(elements_page.elements_page("save", fields={"name": "nora"}))
    assert taken["code"] == "name_taken"


def test_a_field_the_chat_changed_meanwhile_is_asked_about(world):  # noqa: F811
    mira = _mira()
    seen = mira.version
    cast_server.cast("update", name="Mira", look="green raincoat")
    refused = _save(id=mira.id, seen=seen, fields={"look": "blue raincoat", "traits": "grey eyes"})
    assert refused["code"] == "conflict"
    assert refused["conflicts"] == [{"field": "look", "now": "green raincoat"}]
    assert cast_mod.load(server.settings().data_dir, mira.id).traits == "green eyes"
    # A field nobody else changed goes through; the other is kept when the user says so.
    done = _save(id=mira.id, seen=seen, fields={"look": "blue raincoat", "traits": "grey eyes"},
                 keep_mine=["look"])
    assert (done["entry"]["traits"], done["entry"]["look"]) == ("grey eyes", "blue raincoat")
    # Sending what is there already is no conflict.
    assert _save(id=mira.id, seen=seen, fields={"look": "blue raincoat"})["status"] == "done"


def test_new_words_drop_the_old_tags_and_say_so(world):  # noqa: F811
    _, cfg, source = world
    cast_server.cast("add", name="Mira", traits="green eyes", look="coat",
                     generation_id=source.id, tags={"traits": "green_eyes", "look": "coat"})
    mira = cast_mod.find(cfg.data_dir, "Mira")
    _save(id=mira.id, seen=mira.version, fields={"traits": "blue eyes"})
    mira = cast_mod.find(cfg.data_dir, "Mira")
    assert mira.tags_stale and "traits" not in next(iter(mira.tags.values()))
    assert "tags_stale" in cast_mod.summary(mira, long=True)


def test_a_picture_is_cut_from_an_image_and_kept_as_one(world):  # noqa: F811
    _, cfg, source = world
    mira = _mira()
    out = _save(id=mira.id, seen=mira.version,
                picture={"generation_id": source.id, "rect": [0.1, 0.1, 0.5, 0.5]})
    mira = cast_mod.find(cfg.data_dir, "Mira")
    cut = gen_mod.load_generation(cfg.generations_dir, mira.pictures[0].from_generation)
    assert cut.id != source.id and cut.operation == cast_server.CAST_REF
    assert cut.id not in server._recent_media("image")
    with Image.open(cast_mod.picture_path(cfg.data_dir, mira, mira.pictures[0])) as img:
        assert img.size == (448, 576)
    assert mira.made_with == "anima" and out["entry"]["photo"]
    tiny = _save(id=mira.id, picture={"generation_id": source.id, "rect": [0, 0, 0.01, 0.01]})
    assert "too small" in tiny["error"]


def test_a_variant_in_use_is_not_deleted(world):  # noqa: F811
    _, cfg, _ = world
    mira = _mira()
    _save(id=mira.id, variants={"winter": {"look": "red coat", "name": "Inverno"}})
    scenes.save(cfg.data_dir, Scene(id="scene-test-0001", model="wan22", blocks=[
        Block(id="a", kind="gen", prompt="@Mira:winter waves")]))
    refused = _save(id=mira.id, variants={"winter": None})
    assert refused["code"] == "variant_in_use"
    assert "variant needs" in _save(id=mira.id, variants={"spring": {"name": "x"}})["error"]


def test_a_new_name_is_written_in_the_scenes_and_their_clips_stay(world):  # noqa: F811
    _, cfg, _ = world
    mira = _mira()
    scene = Scene(id="scene-test-0001", model="wan22", cast=[mira.id], blocks=[
        Block(id="a", kind="gen", prompt="@Mira:winter waves", start="g1",
              start_plan="@Mira at the door",
              keyframes=[scenes.Keyframe(generation_id="g1", text="@Mira at the door")])])
    scene.takes["a"] = [Take(generation_id="v", clip="c.mp4", clip_id="c", sig="x")]
    from arthouse import scene_server
    pkg = scene_server._pkg(scene)
    scene.takes["a"][0].sig = scenes.plans(scene, pkg, {})[0]["sig"]
    scenes.save(cfg.data_dir, scene)
    out = _save(id=mira.id, seen=mira.version, fields={"name": "Mira Sol"})
    assert out["renamed_in"] == ["scene-test-0001"]
    after = scenes.load(cfg.data_dir, "scene-test-0001")
    b = after.blocks[0]
    assert (b.prompt, b.start_plan, b.keyframes[0].text) == (
        "@[Mira Sol]:winter waves", "@[Mira Sol] at the door", "@[Mira Sol] at the door")
    assert scenes.plans(after, pkg, {})[0]["state"] != "stale"
    assert after.takes["a"][0].sig == scenes.plans(after, pkg, {})[0]["sig"]


def test_taking_out_leaves_the_scenes_and_undo_puts_it_back(world):  # noqa: F811
    _, cfg, _ = world
    mira = _mira()
    scenes.save(cfg.data_dir, Scene(id="scene-test-0001", model="wan22", cast=[mira.id]))
    out = _out(elements_page.elements_page("remove", id=mira.id))
    assert out["scene_ids"] == ["scene-test-0001"] and cast_mod.entries(cfg.data_dir) == []
    assert scenes.load(cfg.data_dir, "scene-test-0001").cast == []
    back = _out(elements_page.elements_page("restore", removed=out["removed"],
                                            scene_ids=out["scene_ids"]))
    assert back["entry"]["name"] == "Mira"
    assert scenes.load(cfg.data_dir, "scene-test-0001").cast == [mira.id]


def test_the_studio_opens_on_an_entry_or_a_draft(world):  # noqa: F811
    mira = _mira()
    opened = elements_page.elements_studio(name="mira")
    assert opened.structured_content == {"open": mira.id}
    draft = elements_page.elements_studio(name="Nora", traits="tall")
    assert draft.structured_content["draft"]["name"] == "Nora"
    assert "no pages" in _out(draft)["next"]
    assert cast_mod.find(server.settings().data_dir, "Nora") is None  # nothing kept yet


def test_the_page_is_served_and_says_nothing_with_a_middle_dot(world):  # noqa: F811
    html = elements_page.elements_html()
    assert "arthouse://elements/view" in html and "·" not in html
    assert json.loads(elements_page.elements_upload())["error"]  # no public address here


def test_a_rename_keeps_the_clip_that_continues_a_renamed_block(world):  # noqa: F811
    _, cfg, _ = world
    from arthouse import scene_server
    mira = _mira()
    scene = Scene(id="scene-test-0001", model="wan22", cast=[mira.id], blocks=[
        Block(id="a", kind="gen", prompt="@Mira waves", start="g1"),
        Block(id="b", kind="gen", prompt="she walks on")])
    pkg = scene_server._pkg(scene)
    scene.takes["a"] = [Take(generation_id="v1", clip="a.mp4", clip_id="c1", sig="x")]
    scene.takes["a"][0].sig = scenes.plans(scene, pkg, {})[0]["sig"]
    scene.takes["b"] = [Take(generation_id="v2", clip="b.mp4", clip_id="c2", sig="x")]
    scene.takes["b"][0].sig = scenes.plans(scene, pkg, {})[1]["sig"]
    scene.result_key = scenes.result_key(scene, scenes.plans(scene, pkg, {}))
    scenes.save(cfg.data_dir, scene)
    _save(id=mira.id, fields={"name": "Nora"})
    after = scenes.load(cfg.data_dir, "scene-test-0001")
    plans = scenes.plans(after, pkg, {})
    assert after.blocks[0].prompt == "@Nora waves"
    assert [p["state"] for p in plans] == ["ready", "ready"]
    assert after.result_key == scenes.result_key(after, plans)


def test_the_page_does_not_delete_what_a_block_still_names(world):  # noqa: F811
    _, cfg, _ = world
    mira = _mira()
    scenes.save(cfg.data_dir, Scene(id="scene-test-0001", model="wan22", blocks=[
        Block(id="a", kind="gen", prompt="@Mira waves")]))
    refused = _out(elements_page.elements_page("remove", id=mira.id))
    assert refused["code"] == "mentioned" and cast_mod.entries(cfg.data_dir)


def test_new_looks_and_a_put_back_entry_never_take_a_name_twice(world):  # noqa: F811
    _, cfg, _ = world
    mira = _mira()
    _save(id=mira.id, variants={"winter": {"look": "coat"}})
    taken = _save(id=mira.id, variants={"winter": {"look": "scarf", "new": True}})
    assert taken["code"] == "variant_taken"
    assert "two variants" in _save(id=mira.id, variants={"Summer": {"look": "a"},
                                                         "summer": {"look": "b"}})["error"]
    token = cast_mod.move_out(cfg.data_dir, cast_mod.find(cfg.data_dir, "Mira"))
    cast_server.cast("add", name="Mira", traits="another one")
    with pytest.raises(cast_mod.CastError, match="again"):
        cast_mod.restore(cfg.data_dir, token)


def test_a_look_the_chat_deleted_is_asked_about(world):  # noqa: F811
    _, cfg, _ = world
    mira = _mira()
    _save(id=mira.id, variants={"winter": {"look": "coat"}})
    seen = cast_mod.find(cfg.data_dir, "Mira").version
    cast_server.cast("remove", name="Mira", variant="winter")
    out = _save(id=mira.id, seen=seen, variants={"winter": {"look": "long coat"}})
    assert out["code"] == "conflict" and out["conflicts"] == [{"field": "variant:winter", "now": None}]
