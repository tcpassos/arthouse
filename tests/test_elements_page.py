"""The Elements page's server side: what it reads, saving with a check per field, a
picture cut from an image, a new name written in the scenes, taking out and back."""
from __future__ import annotations

import asyncio
import json

import pytest
from PIL import Image

from arthouse import elements as elements_mod
from arthouse import elements_page, elements_server, scenes, server
from arthouse.render import generate as gen_mod
from arthouse.scenes import Block, Scene, Take
from tests.test_edit import world  # noqa: F401  (a fixture)


def _page(*args, **kw):
    return asyncio.run(elements_page.elements_page(*args, **kw))


def _out(result) -> dict:
    return json.loads(result.content[0].text)


def _save(**kw) -> dict:
    return _out(_page("save", **kw))


def _mira(source=None) -> elements_mod.Entry:
    elements_server.elements("add", name="Mira", traits="green eyes", look="yellow raincoat",
                     generation_id=source.id if source else None)
    return elements_mod.find(server.settings().data_dir, "Mira")


# --- the model ------------------------------------------------------------------------------

def test_an_entry_from_a_newer_arthouse_is_still_read(tmp_path):
    raw = {"id": "cast-mira-0001", "name": "Mira", "someday": 1,
           "variants": {"winter": {"look": "coat", "later": True}}}
    entry = elements_mod.Entry.model_validate(raw)
    assert entry.variants["winter"].look == "coat" and entry.variants["winter"].name == ""


def test_save_notes_the_version_each_field_changed_in(tmp_path):
    entry = elements_mod.Entry(id="cast-mira-0001", name="Mira", traits="green eyes")
    elements_mod.save(tmp_path, entry)
    entry.look = "red coat"
    entry.variants["winter"] = elements_mod.Variant(look="scarf")
    elements_mod.touch(entry)
    elements_mod.save(tmp_path, entry)
    kept = elements_mod.load(tmp_path, entry.id)
    assert kept.field_versions == {"look": 2, "variant:winter": 2}


def test_a_new_name_keeps_each_mention_s_variant():
    mira = elements_mod.Entry(id="cast-mira-0001", name="Mira Sol")
    text = "@Mira:winter runs; @Mira-chan stays; @Miranda waits; @Mira- then @Mira-:x"
    assert elements_mod.renamed(text, "Mira", mira) == (
        "@[Mira Sol]:winter runs; @Mira-chan stays; @Miranda waits; @[Mira Sol]- then "
        "@[Mira Sol]:x")


def test_an_entry_taken_out_can_be_put_back(tmp_path):
    entry = elements_mod.Entry(id="cast-mira-0001", name="Mira")
    elements_mod.save(tmp_path, entry)
    token = elements_mod.move_out(tmp_path, entry)
    assert elements_mod.entries(tmp_path) == []
    assert elements_mod.restore(tmp_path, token).name == "Mira"
    with pytest.raises(elements_mod.ElementError):
        elements_mod.restore(tmp_path, token)
    with pytest.raises(elements_mod.ElementError):
        elements_mod.restore(tmp_path, "../../etc")


# --- the page -------------------------------------------------------------------------------

def test_the_page_creates_an_entry_and_reads_it_back(world):  # noqa: F811
    out = _save(fields={"name": "Nora", "kind": "character", "traits": "tall",
                        "look": "grey coat"},
                variants={"Inverno": {"name": "Inverno", "look": "wool hat"}})
    assert out["status"] == "done" and out["entry"]["name"] == "Nora"
    assert out["entry"]["variants"] == [{"key": "inverno", "name": "Inverno", "look": "wool hat",
                                         "photo": None, "photo_gen": None}]
    seen = json.loads(elements_page.elements_view())
    assert [e["name"] for e in seen["entries"]] == ["Nora"]
    taken = _out(_page("save", fields={"name": "nora"}))
    assert taken["code"] == "name_taken"


def test_a_field_the_chat_changed_meanwhile_is_asked_about(world):  # noqa: F811
    mira = _mira()
    seen = mira.version
    elements_server.elements("update", name="Mira", look="green raincoat")
    refused = _save(id=mira.id, seen=seen, fields={"look": "blue raincoat", "traits": "grey eyes"})
    assert refused["code"] == "conflict"
    assert refused["conflicts"] == [{"field": "look", "now": "green raincoat"}]
    assert elements_mod.load(server.settings().data_dir, mira.id).traits == "green eyes"
    # A field nobody else changed goes through; the other is kept when the user says so.
    done = _save(id=mira.id, seen=seen, fields={"look": "blue raincoat", "traits": "grey eyes"},
                 keep_mine=["look"])
    assert (done["entry"]["traits"], done["entry"]["look"]) == ("grey eyes", "blue raincoat")
    # Sending what is there already is no conflict.
    assert _save(id=mira.id, seen=seen, fields={"look": "blue raincoat"})["status"] == "done"


def test_new_words_drop_the_old_tags_and_say_so(world):  # noqa: F811
    _, cfg, source = world
    elements_server.elements("add", name="Mira", traits="green eyes", look="coat",
                     generation_id=source.id, tags={"traits": "green_eyes", "look": "coat"})
    mira = elements_mod.find(cfg.data_dir, "Mira")
    _save(id=mira.id, seen=mira.version, fields={"traits": "blue eyes"})
    mira = elements_mod.find(cfg.data_dir, "Mira")
    assert mira.tags_stale and "traits" not in next(iter(mira.tags.values()))
    assert "tags_stale" in elements_mod.summary(mira, long=True)


def test_a_picture_is_cut_from_an_image_and_kept_as_one(world):  # noqa: F811
    _, cfg, source = world
    mira = _mira()
    out = _save(id=mira.id, seen=mira.version,
                picture={"generation_id": source.id, "rect": [0.1, 0.1, 0.5, 0.5]})
    mira = elements_mod.find(cfg.data_dir, "Mira")
    cut = gen_mod.load_generation(cfg.generations_dir, mira.pictures[0].from_generation)
    assert cut.id != source.id and cut.operation == elements_server.CAST_REF
    assert cut.id not in server._recent_media("image")
    with Image.open(elements_mod.picture_path(cfg.data_dir, mira, mira.pictures[0])) as img:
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
    scene = Scene(id="scene-test-0001", model="wan22", elements=[mira.id], blocks=[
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
    scenes.save(cfg.data_dir, Scene(id="scene-test-0001", model="wan22", elements=[mira.id]))
    out = _out(_page("remove", id=mira.id))
    assert out["scene_ids"] == ["scene-test-0001"] and elements_mod.entries(cfg.data_dir) == []
    assert scenes.load(cfg.data_dir, "scene-test-0001").elements == []
    back = _out(_page("restore", removed=out["removed"],
                                            scene_ids=out["scene_ids"]))
    assert back["entry"]["name"] == "Mira"
    assert scenes.load(cfg.data_dir, "scene-test-0001").elements == [mira.id]


def test_the_studio_opens_on_an_entry_or_a_draft(world):  # noqa: F811
    mira = _mira()
    opened = elements_page.elements_studio(name="mira")
    assert opened.structured_content == {"open": mira.id}
    draft = elements_page.elements_studio(name="Nora", traits="tall")
    assert draft.structured_content["draft"]["name"] == "Nora"
    assert "no pages" in _out(draft)["next"]
    assert elements_mod.find(server.settings().data_dir, "Nora") is None  # nothing kept yet


def test_the_page_is_served_and_says_nothing_with_a_middle_dot(world):  # noqa: F811
    html = elements_page.elements_html()
    assert "arthouse://elements/view" in html and "·" not in html
    assert json.loads(elements_page.elements_upload())["error"]  # no public address here


def test_a_rename_keeps_the_clip_that_continues_a_renamed_block(world):  # noqa: F811
    _, cfg, _ = world
    from arthouse import scene_server
    mira = _mira()
    scene = Scene(id="scene-test-0001", model="wan22", elements=[mira.id], blocks=[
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
    refused = _out(_page("remove", id=mira.id))
    assert refused["code"] == "mentioned" and elements_mod.entries(cfg.data_dir)


def test_new_looks_and_a_put_back_entry_never_take_a_name_twice(world):  # noqa: F811
    _, cfg, _ = world
    mira = _mira()
    _save(id=mira.id, variants={"winter": {"look": "coat"}})
    taken = _save(id=mira.id, variants={"winter": {"look": "scarf", "new": True}})
    assert taken["code"] == "variant_taken"
    assert "two variants" in _save(id=mira.id, variants={"Summer": {"look": "a"},
                                                         "summer": {"look": "b"}})["error"]
    token = elements_mod.move_out(cfg.data_dir, elements_mod.find(cfg.data_dir, "Mira"))
    elements_server.elements("add", name="Mira", traits="another one")
    with pytest.raises(elements_mod.ElementError, match="again"):
        elements_mod.restore(cfg.data_dir, token)


def test_a_look_the_chat_deleted_is_asked_about(world):  # noqa: F811
    _, cfg, _ = world
    mira = _mira()
    _save(id=mira.id, variants={"winter": {"look": "coat"}})
    seen = elements_mod.find(cfg.data_dir, "Mira").version
    elements_server.elements("remove", name="Mira", variant="winter")
    out = _save(id=mira.id, seen=seen, variants={"winter": {"look": "long coat"}})
    assert out["code"] == "conflict" and out["conflicts"] == [{"field": "variant:winter", "now": None}]


# --- pictures made for the page -------------------------------------------------------------

def _settle(entry_id: str) -> dict:
    import time as _t

    from arthouse import elements_work as work
    for _ in range(200):
        st = work.state(entry_id)
        if "job" not in st and all(t["status"] != "waiting" for t in st["tries"]) \
                and not work._alive:
            return st
        _t.sleep(0.05)
    raise AssertionError(f"the pictures did not settle: {work.state(entry_id)}")


def test_the_first_portrait_becomes_the_picture_and_stays_out_of_recent(world):  # noqa: F811
    _, cfg, _ = world
    mira = _mira()
    out = _page("portrait", id=mira.id, portraits=2)
    assert out.is_error is False, _out(out)
    _settle(mira.id)
    mira = elements_mod.find(cfg.data_dir, "Mira")
    seen = json.loads(elements_page.elements_view())["entries"][0]
    assert len(seen["candidates"]) == 2 and mira.pictures
    assert mira.pictures[0].from_generation in [c["generation_id"] for c in seen["candidates"]]
    hidden = {c["generation_id"] for c in seen["candidates"]}
    assert not hidden & set(server._recent_media("image"))
    _page("forget", id=mira.id, generation_id=seen["candidates"][1]["generation_id"])
    assert len(json.loads(elements_page.elements_view())["entries"][0]["candidates"]) == 1


def test_a_portrait_of_unsaved_words_is_not_made_the_picture(world):  # noqa: F811
    _, cfg, _ = world
    mira = _mira()
    _page("portrait", id=mira.id, portraits=1, draft={"traits": "blue eyes"})
    _settle(mira.id)
    assert elements_mod.find(cfg.data_dir, "Mira").pictures == []
    assert len(json.loads(elements_page.elements_view())["entries"][0]["candidates"]) == 1


def test_a_try_is_shown_and_kept_only_when_asked(world):  # noqa: F811
    _, cfg, _ = world
    mira = _mira()
    _page("try", id=mira.id, text="Mira reading in a café")
    st = _settle(mira.id)
    t = st["tries"][0]
    assert t["status"] == "done" and t["generation_id"] not in server._recent_media("image")
    gen = gen_mod.load_generation(cfg.generations_dir, t["generation_id"])
    assert "Mira" not in gen.prompt and "green eyes" in gen.prompt
    _page("drop_try", id=mira.id, try_id=t["id"], keep=True)
    assert t["generation_id"] in server._recent_media("image")


def test_too_many_pictures_at_once_are_refused(world):  # noqa: F811
    from arthouse import elements_work as work
    mira = _mira()
    with work._lock:
        work._alive = True          # no worker: the queue only fills
    try:
        for _ in range(2):
            _page("portrait", id=mira.id, portraits=2)
        assert _out(_page("try", id=mira.id, text="x"))["code"] == "busy"
        asyncio.run(work.cancel(mira.id))
        assert "job" not in work.state(mira.id)
    finally:
        with work._lock:
            work._queue.clear()
            work._alive = False


def test_the_portrait_model_and_loras_are_saved_like_the_words(world):  # noqa: F811
    mira = _mira()
    out = _save(id=mira.id, seen=mira.version, fields={
        "portrait_model": "anima", "loras": [{"package": "anima", "name": "niji.safetensors",
                                             "strength": 0.7}]})
    assert out["entry"]["portrait_model"] == "anima"
    assert out["entry"]["loras"][0]["strength"] == 0.7
    assert "makes no images" in _save(id=mira.id, fields={"portrait_model": "wan22"})["error"]


def test_cancel_stops_the_render_in_comfyui_and_keeps_nothing(world, monkeypatch):  # noqa: F811
    import time as _t

    import httpx

    from arthouse import elements_work as work
    from arthouse.render.client import ComfyClient
    fake, cfg, _ = world
    asked: list[str] = []

    def held(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/api/history/pid-1":
            return httpx.Response(200, json={})          # still running
        if path == "/api/queue":
            return httpx.Response(200, json={"queue_running": [[0, "pid-1"]],
                                             "queue_pending": []})
        if path == "/api/interrupt":
            asked.append(path)
            return httpx.Response(200, json={})
        return fake(request)
    monkeypatch.setattr(server, "_client", lambda: ComfyClient(
        "http://comfy.test", transport=httpx.MockTransport(held)))
    monkeypatch.setattr(work, "POLL", 0.2)
    mira = _mira()
    _page("portrait", id=mira.id, portraits=1)
    for _ in range(100):
        with work._lock:
            gen_id = work._current.gen_id if work._current else None
        if gen_id:
            break
        _t.sleep(0.05)
    assert gen_id and work.candidates(cfg.data_dir, mira.id).get("pending")
    asyncio.run(work.cancel(mira.id))
    _settle(mira.id)
    assert asked  # ComfyUI was told to stop
    assert gen_mod.load_generation(cfg.generations_dir, gen_id) is None
    drafts = work.candidates(cfg.data_dir, mira.id)
    assert not drafts.get("pending") and not drafts.get("portraits")


def test_a_new_character_is_created_even_when_its_portraits_must_wait(world):  # noqa: F811
    from arthouse import elements_work as work
    _, cfg, _ = world
    with work._lock:
        work._alive = True          # no worker: the queue only fills
        work._queue.extend(work.Item(kind=work.TRY, entry_id=f"x{k}")
                           for k in range(work.QUEUE_MAX))
    try:
        out = _save(fields={"name": "Lia", "traits": "short hair"}, portraits=2)
        assert out["status"] == "done" and out["portrait_error"] == "busy"
        assert elements_mod.find(cfg.data_dir, "Lia") is not None
        assert "portraits is 1 or 2" in _save(fields={"name": "Ana"}, portraits=-1)["error"]
        assert elements_mod.find(cfg.data_dir, "Ana") is None
    finally:
        with work._lock:
            work._queue.clear()
            work._alive = False


def test_a_bust_redone_from_a_marked_part_follows_that_part(world):  # noqa: F811
    from arthouse import elements_work as work
    _, cfg, source = world
    mira = _mira()
    with work._lock:
        work._alive = True
    try:
        _page("portrait", id=mira.id, portraits=1,
              picture={"generation_id": source.id, "rect": [0.1, 0.1, 0.5, 0.5]})
        with work._lock:
            followed = work._queue[0].picture
            work._queue.clear()
    finally:
        with work._lock:
            work._alive = False
    cut = gen_mod.load_generation(cfg.generations_dir, followed)
    assert followed != source.id and cut.operation == elements_server.CAST_REF


def _portrait_of(entry_id: str, **kw) -> gen_mod.Generation | None:
    from arthouse import elements_work as work
    _page("portrait", id=entry_id, portraits=1, **kw)
    _settle(entry_id)
    made = work.candidates(server.settings().data_dir, entry_id).get("portraits", [])
    return gen_mod.load_generation(server.settings().generations_dir,
                                   made[0]["generation_id"]) if made else None


def test_a_portrait_of_an_entry_with_a_picture_keeps_its_face(world):  # noqa: F811
    from arthouse import elements_work as work
    fake, _, source = world
    mira = _mira(source)
    # Without the control's file: from the words alone, and still made.
    assert not _portrait_of(mira.id).control
    # Asked to follow a picture with the file missing: said, not passed over.
    _page("portrait", id=mira.id, portraits=1, generation_id=source.id)
    assert "needs the file" in _settle(mira.id).get("portrait_error", "")
    fake.files = [*fake.files, "anima-role-ref-kv-v2.0.safetensors"]
    gen = _portrait_of(mira.id)
    assert gen.control and gen.control["kind"] == "character"
    # A face being rewritten is not held to the old picture.
    work._errors.clear()
    assert not _portrait_of(mira.id, draft={"traits": "blue eyes"}).control


def test_a_portrait_with_no_image_model_says_why_with_a_code(world, monkeypatch):  # noqa: F811
    async def none():
        return []
    monkeypatch.setattr(server, "available", none)
    mira = _mira()
    _page("portrait", id=mira.id, portraits=1)
    st = _settle(mira.id)
    assert st["portrait_error_code"] == "no_image_model"
    assert "install_package" in st["portrait_error"]


def test_with_no_image_model_known_a_portrait_is_refused_at_once(world, monkeypatch):  # noqa: F811
    monkeypatch.setattr(server, "_last_available", [])
    mira = _mira()
    out = _page("portrait", id=mira.id, portraits=1)
    assert out.is_error and _out(out)["code"] == "no_image_model"
    created = _out(_page("save", fields={"name": "Nora", "kind": "character"}, portraits=2))
    assert created["portrait_error"] == "no_image_model"
    server.forget_available()
    assert server.last_available() is None
