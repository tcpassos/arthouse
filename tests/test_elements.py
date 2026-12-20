"""The elements: entries kept on the disk, mentions in a text, and a scene's keyframes made
from them against a fake ComfyUI."""
from __future__ import annotations

import json

import pytest

from arthouse import elements as elements_mod
from arthouse import elements_server, scene_server, scenes, server
from arthouse.render import generate as gen_mod
from arthouse.scenes import Block, Scene
from tests.test_edit import world  # noqa: F401  (a fixture)


def _entry(**kw) -> elements_mod.Entry:
    base = {"id": "cast-mira-0001", "name": "Mira", "traits": "green eyes, freckles",
            "look": "short black bob, yellow raincoat"}
    return elements_mod.Entry(**{**base, **kw})


# --- names and mentions -------------------------------------------------------------------

def test_mentions_take_brackets_variants_and_leave_emails_alone():
    text = "@Mira's coat, a@b.com, @[Café da Esquina]:noite, @Mira:Verão. @Mira: she runs"
    assert [(n, v) for n, v, _ in elements_mod.mentions(text)] == [
        ("Mira", None), ("Café da Esquina", "noite"), ("Mira", "verao"), ("Mira", None)]


def test_names_are_compared_without_case_or_accents():
    cafe = _entry(id="cast-cafe-0001", name="Café da Esquina", kind="place")
    assert elements_mod.find(None, "cafe DA esquina", among=[cafe]) is cafe
    assert elements_mod.mention(cafe) == "@[Café da Esquina]"
    with pytest.raises(elements_mod.ElementError, match="cannot hold"):
        elements_mod.check_name("Mira:winter")


def test_resolve_says_what_is_unknown_and_that_a_one_off_change_is_not_a_variant():
    mira = _entry(variants={"winter": elements_mod.Variant(look="long red coat")})
    found, wrong = elements_mod.resolve("@Mira:winter and @Mira:wet with @Nora", [mira])
    assert found == [(mira, "winter")]
    assert "no variant 'wet'" in wrong[0] and "goes in the text" in wrong[0]
    assert "no one called @Nora" in wrong[1] and "Mira" in wrong[1]


def test_a_variant_replaces_the_look_and_keeps_the_traits():
    mira = _entry(tags={"danbooru": {"traits": "green_eyes, freckles", "look": "bob_cut"}},
                  variants={"winter": elements_mod.Variant(look="long red coat, hair tied up",
                                                       tags_look="red_coat, ponytail")})
    assert elements_mod.describe(mira) == "green eyes, freckles, short black bob, yellow raincoat"
    assert elements_mod.describe(mira, "winter") == "green eyes, freckles, long red coat, hair tied up"
    assert elements_mod.describe(mira, "winter", "danbooru") == "green_eyes, freckles, red_coat, ponytail"
    assert elements_mod.describe(mira, None, "danbooru") == "green_eyes, freckles, bob_cut"


def test_a_change_of_another_variant_does_not_date_a_picture(tmp_path):
    mira = _entry(variants={"winter": elements_mod.Variant(look="coat"),
                            "summer": elements_mod.Variant(look="dress")})
    before = elements_mod.used_hash(tmp_path, mira, "winter", "anima")
    mira.variants["summer"].look = "swimsuit"
    assert elements_mod.used_hash(tmp_path, mira, "winter", "anima") == before
    mira.traits = "blue eyes"
    assert elements_mod.used_hash(tmp_path, mira, "winter", "anima") != before


def test_names_written_without_the_at_sign_are_noticed():
    mira = _entry()
    assert elements_mod.unmarked("Mira walks in the rain", [mira]) == ["Mira"]
    assert elements_mod.unmarked("@Mira walks; Miranda waits", [mira]) == []


# --- a scene keeps what the editor does not show -------------------------------------------

def _scene(*blocks: Block) -> Scene:
    return Scene(id="scene-test-0001", model="wan22", blocks=list(blocks))


def test_a_block_sent_without_a_field_keeps_it():
    scene = _scene(Block(id="a", kind="gen", prompt="walks", start_plan="@Mira in the rain",
                         seed=7, keyframes=[scenes.Keyframe(generation_id="g1")]))
    sent = [{"id": "a", "kind": "gen", "prompt": "runs", "keyframes": []}]
    merged = scenes.blocks_from(scenes.merged(scene, sent))[0]
    assert (merged.prompt, merged.start_plan, merged.seed) == ("runs", "@Mira in the rain", 7)
    assert merged.keyframes[0].generation_id == "g1"   # the server's own, never the caller's
    cleared = scenes.blocks_from(scenes.merged(scene, [{"id": "a", "start_plan": None}]))[0]
    assert cleared.start_plan is None and cleared.prompt == "walks"
    # A block that becomes a video keeps nothing of the clip it was.
    video = scenes.blocks_from(scenes.merged(scene, [{"id": "a", "media": "v1"}]))[0]
    assert video.kind == "video" and video.start_plan is None


def test_a_block_with_a_plan_waits_for_its_picture():
    from arthouse.modelpkg import load_package
    from tests.test_scenes import MODELS
    wan = load_package(MODELS / "wan22")
    scene = _scene(Block(id="a", kind="gen", start_plan="@Mira at the door"),
                   Block(id="b", kind="gen", prompt="she opens it"),
                   Block(id="c", kind="gen", joined=True, start_plan="@Mira inside"))
    plans = scenes.plans(scene, wan)
    assert [p["state"] for p in plans] == ["needs_keyframe", "none", "none"]
    assert plans[0]["op"] == "image_to_video"
    assert "start picture is not made" in plans[2]["warnings"][0]
    assert scenes.to_render(scene, plans) == ["b", "c"]


# --- the tools ----------------------------------------------------------------------------

def _told(result) -> dict:
    return json.loads(result[0])


def test_cast_keeps_a_copy_of_the_picture(world):  # noqa: F811
    _, cfg, source = world
    out = _told(elements_server.elements("add", name="Mira", traits="green eyes, freckles",
                            look="short black bob", generation_id=source.id))
    assert out["status"] == "done" and out["entry"]["mention"] == "@Mira"
    assert "not square" in out["changed"][0]
    entry = elements_mod.find(cfg.data_dir, "mira")
    copy = elements_mod.picture_path(cfg.data_dir, entry, entry.pictures[0])
    assert copy.is_file() and entry.made_with == "anima"
    (cfg.images_dir / "src.png").unlink()            # the generation's own file goes
    assert copy.is_file()
    assert "already" in _told(elements_server.elements("add", name="MIRA", traits="x"))["error"]
    listed = _told(elements_server.elements())
    assert listed["elements"][0]["name"] == "Mira" and "traits" not in listed["elements"][0]


def test_variants_need_their_look_and_cannot_change_the_traits(world):  # noqa: F811
    _, _, source = world
    elements_server.elements("add", name="Mira", traits="green eyes", generation_id=source.id)
    assert "needs its `look`" in _told(elements_server.elements("add", name="Mira", variant="winter"))["error"]
    out = _told(elements_server.elements("add", name="Mira", variant="Winter", look="red coat"))
    assert out["entry"]["variants"]["winter"]["look"] == "red coat"
    assert "hairstyle" in out["changed"][1]          # no picture: the entry's is followed
    assert "only its look" in _told(elements_server.elements("update", name="Mira", variant="winter",
                                                traits="blue eyes"))["error"]


def test_an_entry_in_a_scene_is_not_removed(world):  # noqa: F811
    _, cfg, _ = world
    scenes.save(cfg.data_dir, _scene(Block(id="a", kind="gen", start_plan="@Mira")))
    elements_server.elements("add", name="Mira", traits="green eyes", scene_id="scene-test-0001")
    refused = _told(elements_server.elements("remove", name="Mira"))
    assert "in 1 scene" in refused["error"]
    elements_server.elements("remove", name="Mira", scene_id="scene-test-0001")
    assert _told(elements_server.elements("remove", name="Mira"))["status"] == "done"
    assert elements_mod.entries(cfg.data_dir) == []
    assert any((cfg.data_dir / "elements" / "_removed").iterdir())


@pytest.mark.asyncio
async def test_keyframes_follow_the_cast_and_date_when_it_changes(world, monkeypatch):  # noqa: F811
    fake, cfg, source = world
    fake.files += ["anima-role-ref-kv-v2.0.safetensors"]
    elements_server.elements("add", name="Mira", traits="green eyes, freckles", look="yellow raincoat",
                generation_id=source.id)
    scenes.save(cfg.data_dir, _scene(
        Block(id="a", kind="gen", prompt="she walks", start_plan="@Mira in the rain, Mira smiles"),
        Block(id="b", kind="gen", prompt="she boards the bus")))
    out = _told(await elements_server.scene_keyframe("scene-test-0001", aspect="16:9"))
    assert out["status"] == "done" and out["made"][0]["elements"] == ["Mira by its image"]
    sent = fake.submitted[-1]
    kinds = {node["class_type"] for node in sent.values()}
    assert "AnimaRoleRefKVApply" in kinds
    prompt = json.dumps(sent)
    assert "the character in the rain" in prompt and "green eyes, freckles" in prompt
    assert "Mira in the rain" not in prompt     # a name the model does not know is drawn as text
    assert fake.uploaded[-1].size == (1344, 768)        # padded to the wide frame, not cut
    scene = scenes.load(cfg.data_dir, "scene-test-0001")
    first = scene.blocks[0]
    assert first.start == out["made"][0]["generation_id"] and scene.aspect == "16:9"
    assert scene.image_model == "anima" and scene.elements == [elements_mod.find(cfg.data_dir, "Mira").id]
    assert first.keyframes[0].used[0]["variant"] is None
    ref = gen_mod.load_generation(cfg.generations_dir, _ref_id(sent))
    assert ref.operation == elements_server.CAST_REF and (ref.width, ref.height) == (1344, 768)
    assert ref.id not in server._recent_media("image")

    view = scene_server._for_agent(scene)
    assert view["blocks"][0]["plan"]["state"] == "none" and "keyframe_stale" not in view["blocks"][0]
    assert view["elements"] == ["@Mira"]
    elements_server.elements("update", name="Mira", traits="blue eyes, freckles")
    view = scene_server._for_agent(scenes.load(cfg.data_dir, "scene-test-0001"))
    assert view["blocks"][0]["keyframe_stale"] == "Mira changed"

    again = _told(await elements_server.scene_keyframe("scene-test-0001", block="1"))
    assert again["status"] == "done"
    assert len(scenes.load(cfg.data_dir, "scene-test-0001").blocks[0].keyframes) == 2


@pytest.mark.asyncio
async def test_a_keyframe_names_what_is_wrong_before_rendering(world):  # noqa: F811
    fake, cfg, _ = world
    scenes.save(cfg.data_dir, _scene(Block(id="a", kind="gen", start_plan="@Nora waves"),
                                     Block(id="b", kind="gen", prompt="she turns")))
    out = _told(await elements_server.scene_keyframe("scene-test-0001"))
    assert "no one called @Nora" in out["error"] and not fake.submitted
    refused = _told(await elements_server.scene_keyframe("scene-test-0001", block="2"))
    assert "continues the block before" in refused["error"]


def _ref_id(graph: dict) -> str:
    """The generation id inside the name of the image a graph loads."""
    for node in graph.values():
        if node["class_type"] == "LoadImage":
            return node["inputs"]["image"].removeprefix("arthouse-").rsplit("-", 1)[0]
    return ""


def test_review_points_on_merging_and_planning():
    from arthouse.modelpkg import load_package
    from tests.test_scenes import MODELS
    wan = load_package(MODELS / "wan22")
    scene = _scene(Block(id="a", kind="gen", start="g1", start_plan="@Mira at the door",
                         keyframes=[scenes.Keyframe(generation_id="g1", text="@Mira at the door")]),
                   Block(id="v", kind="video", media="v1", cut_out=5.0))
    # Another picture put in by hand: the plan no longer says what the block starts at.
    swapped = scenes.blocks_from(scenes.merged(scene, [{"id": "a", "start": "g2"}]))[0]
    assert swapped.start == "g2" and swapped.start_plan is None
    # A video block sent with a prompt and no kind becomes a clip to generate.
    assert scenes.blocks_from(scenes.merged(scene, [{"id": "v", "prompt": "x"}]))[0].kind == "gen"
    # A planned block after another is cut from it, and says so.
    blocks = [Block(id="a", kind="gen", prompt="walks"),
              Block(id="b", kind="gen", start_plan="@Mira inside")]
    said = scenes.normalize(blocks, wan.timeline)
    assert blocks[1].joined is False and "seam before it was cut" in said[0]
    # A queued block shows as queued, not as waiting for its picture.
    queued = _scene(Block(id="a", kind="gen", start_plan="@Mira"))
    queued.queue = ["a"]
    assert scenes.plans(queued, wan)[0]["state"] == "queued"


def test_a_colon_after_a_name_without_variants_is_plain_text():
    mira = _entry()
    found, wrong = elements_mod.resolve("@Mira:10pm at the station", [mira])
    assert found == [(mira, None)] and wrong == []


def test_a_variant_look_too_long_is_refused_not_lost(world):  # noqa: F811
    _, cfg, source = world
    elements_server.elements("add", name="Mira", traits="green eyes", generation_id=source.id)
    out = _told(elements_server.elements("add", name="Mira", variant="winter", look="x" * 700))
    assert "at most 600" in out["error"] or "600" in out["error"]
    assert elements_mod.find(cfg.data_dir, "Mira") is not None


@pytest.mark.asyncio
async def test_a_keyframe_still_rendering_is_put_on_its_block_later(world, monkeypatch):  # noqa: F811
    fake, cfg, source = world
    fake.files += ["anima-role-ref-kv-v2.0.safetensors"]
    elements_server.elements("add", name="Mira", traits="green eyes", generation_id=source.id)
    scenes.save(cfg.data_dir, _scene(Block(id="a", kind="gen", start_plan="@Mira waves")))
    real = server.render_prompt

    async def slow(*args, **kw):
        result = await real(*args, **kw)
        summary = json.loads(result[0])
        gen = gen_mod.load_generation(cfg.generations_dir, summary["generation_id"])
        return [json.dumps({**summary, "status": "running"}), *result[1:]] if gen else result
    monkeypatch.setattr(server, "render_prompt", slow)
    first = _told(await elements_server.scene_keyframe("scene-test-0001"))
    assert first["made"][0]["status"] == "running" and "still rendering" in first["next"]
    monkeypatch.setattr(server, "render_prompt", real)
    second = _told(await elements_server.scene_keyframe("scene-test-0001"))
    assert second["made"][0]["status"] == "done"
    block = scenes.load(cfg.data_dir, "scene-test-0001").blocks[0]
    assert block.start == first["made"][0]["generation_id"]
    # Changing what the picture should show dates it.
    block.start_plan = "@Mira sits"
    assert elements_server.keyframe_stale(_scene(block), block) == "its start_plan changed"


def test_names_stay_only_where_they_tell_two_apart():
    mira, nora = _entry(), _entry(id="cast-nora-0001", name="Nora")
    cafe = _entry(id="cast-cafe-0001", name="Cafe", kind="place")
    assert elements_mod.plain_text("@Mira waits in @Cafe", [(mira, None), (cafe, None)]) == \
        "the character waits in the place"
    assert elements_mod.plain_text("@Mira and @Nora talk", [(mira, None), (nora, None)]) == \
        "Mira and Nora talk"


def test_new_words_drop_the_tags_of_the_old_ones(world):  # noqa: F811
    _, cfg, source = world
    elements_server.elements("add", name="Mira", traits="green eyes", look="yellow raincoat",
                     tags={"traits": "green_eyes", "look": "yellow_raincoat"},
                     generation_id=source.id)
    out = _told(elements_server.elements("update", name="Mira", look="green raincoat"))
    assert "tags for look were dropped" in out["changed"][0]
    entry = elements_mod.find(cfg.data_dir, "Mira")
    assert elements_mod.describe(entry, None, "danbooru") == "green_eyes, green raincoat"


def test_a_colon_kept_and_variants_of_one_entry_are_one_character():
    wim = _entry(id="cast-wim-0001", name="Wim", variants={"winter": elements_mod.Variant(look="coat")})
    assert elements_mod.plain_text("@Wim:10pm at the bar", [(wim, None)]) == "the character:10pm at the bar"
    both = [(wim, "winter"), (wim, None)]
    assert elements_mod.named(both) == set()
    assert elements_mod.plain_text("@Wim:winter enters, then @Wim sits", both) == \
        "the character enters, then the character sits"


# --- the name before: cast ------------------------------------------------------------------

def _old_entry(data_dir, folder: str, entry_id: str, name: str) -> None:
    where = data_dir / folder / entry_id
    where.mkdir(parents=True)
    (where / "entry.json").write_text(json.dumps({"id": entry_id, "name": name}))


def test_the_old_cast_folder_moves_to_elements(tmp_path):
    _old_entry(tmp_path, "cast", "cast-mira-0001", "Mira")
    assert [e.name for e in elements_mod.entries(tmp_path)] == ["Mira"]
    assert (tmp_path / "elements" / "cast-mira-0001").is_dir()
    assert not (tmp_path / "cast").exists()


def test_what_an_older_arthouse_wrote_meanwhile_comes_over(tmp_path):
    _old_entry(tmp_path, "elements", "cast-mira-0001", "Mira")
    _old_entry(tmp_path, "cast", "cast-mira-0001", "Mira old")
    _old_entry(tmp_path, "cast", "cast-nora-0002", "Nora")
    _old_entry(tmp_path, "cast/_removed", "cast-leo-0003-1700000000-abcd", "Leo")
    names = [e.name for e in elements_mod.entries(tmp_path)]
    assert names == ["Mira", "Nora"]            # the one already moved is kept
    assert (tmp_path / "elements" / "_removed" / "cast-leo-0003-1700000000-abcd").is_dir()
    assert (tmp_path / "cast" / "cast-mira-0001").is_dir()   # its twin is left aside
    back = elements_mod.restore(tmp_path, "cast-leo-0003-1700000000-abcd")
    assert back.name == "Leo"


def test_a_folder_another_arthouse_moved_first_is_read_there(tmp_path, monkeypatch):
    _old_entry(tmp_path, "cast", "cast-mira-0001", "Mira")
    real = type(tmp_path).rename

    def raced(self, target):
        real(self, target)                       # the other one wins
        raise FileNotFoundError(str(self))
    monkeypatch.setattr(type(tmp_path), "rename", raced)
    assert [e.name for e in elements_mod.entries(tmp_path)] == ["Mira"]
    assert not (tmp_path / "cast").exists()


def test_a_scene_written_with_the_old_names_is_read_and_written_with_the_new(tmp_path):
    raw = {"id": "scene-test-0001", "model": "wan22", "cast": ["cast-mira-0001"],
           "blocks": [{"id": "a", "kind": "gen", "picture": "cast"}]}
    scene = Scene.model_validate(raw)
    assert scene.elements == ["cast-mira-0001"] and scene.blocks[0].picture == "elements"
    dumped = scene.model_dump(mode="json")
    assert "cast" not in dumped and dumped["blocks"][0]["picture"] == "elements"
    assert Scene.model_validate(dumped).elements == ["cast-mira-0001"]


def test_a_page_opened_before_the_rename_keeps_the_block_start(world):  # noqa: F811
    _, _, source = world
    scene = Scene(id="scene-test-0001", model="wan22", blocks=[
        Block(id="a", kind="gen", prompt="walks", picture="elements", start=source.id,
              joined=False, keyframes=[scenes.Keyframe(generation_id=source.id, text="walks")])])
    sent = [{"id": "a", "kind": "gen", "prompt": "walks", "picture": "cast", "start": None,
             "joined": False}]
    item = scenes.merged(scene, sent)[0]
    assert item["picture"] == "elements" and item["start"] == source.id


def test_an_old_hidden_picture_stays_out_of_recent_images():
    assert {"cast_ref", "cast_portrait", "cast_try"} <= server.INTERNAL_OPERATIONS


def test_an_entry_held_open_is_moved_on_a_later_try(tmp_path, monkeypatch):
    import shutil as _shutil
    _old_entry(tmp_path, "cast", "cast-mira-0001", "Mira")
    _old_entry(tmp_path, "cast", "cast-nora-0002", "Nora")
    P = type(tmp_path)
    real_rename, real_copy = P.rename, _shutil.copytree

    def held(self, target):
        if self.name in ("cast", "cast-nora-0002"):
            raise PermissionError(str(self))
        return real_rename(self, target)

    def copy_held(src, dst, *a, **k):
        if "nora" in str(src):
            raise PermissionError(str(src))
        return real_copy(src, dst, *a, **k)
    monkeypatch.setattr(P, "rename", held)
    monkeypatch.setattr(_shutil, "copytree", copy_held)
    assert [e.name for e in elements_mod.entries(tmp_path)] == ["Mira"]
    assert not list((tmp_path / "elements").glob(".moving-*"))
    monkeypatch.setattr(P, "rename", real_rename)
    monkeypatch.setattr(_shutil, "copytree", real_copy)
    monkeypatch.setattr(elements_mod, "RETRY_SECONDS", 0.0)
    elements_mod._retry.clear()
    assert [e.name for e in elements_mod.entries(tmp_path)] == ["Mira", "Nora"]
    assert not (tmp_path / "cast").exists()


def test_an_old_entry_with_a_name_taken_meanwhile_is_left_aside(tmp_path):
    _old_entry(tmp_path, "elements", "cast-mira-0001", "Mira")
    _old_entry(tmp_path, "cast", "cast-mira-0099", "MIRA")
    assert [e.id for e in elements_mod.entries(tmp_path)] == ["cast-mira-0001"]
    assert (tmp_path / "cast" / "cast-mira-0099").is_dir()


def test_an_old_scene_file_is_written_back_with_the_new_names(world):  # noqa: F811
    _, cfg, _ = world
    path = cfg.data_dir / "scenes" / "scene-test-0001.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"id": "scene-test-0001", "model": "wan22",
                                "cast": ["cast-mira-0001"],
                                "blocks": [{"id": "a", "kind": "gen", "picture": "cast"}]}))
    scenes.save(cfg.data_dir, scenes.load(cfg.data_dir, "scene-test-0001"))
    written = json.loads(path.read_text())
    assert written["elements"] == ["cast-mira-0001"] and "cast" not in written
    assert written["blocks"][0]["picture"] == "elements"
    both = Scene.model_validate({"id": "scene-test-0002", "model": "wan22",
                                 "cast": ["x"], "elements": ["cast-mira-0001"]})
    assert both.elements == ["cast-mira-0001"]


def test_plan_scene_still_takes_the_old_name(world):  # noqa: F811
    _, cfg, source = world
    elements_server.elements("add", name="Mira", traits="green eyes", generation_id=source.id)
    out = json.loads(scene_server.plan_scene(model="wan22", seconds=5, cast=["Mira"],
                                             beats=["she waves"]).content[0].text)
    mira = elements_mod.find(cfg.data_dir, "Mira").id
    assert scenes.load(cfg.data_dir, out["scene_id"]).elements == [mira]
