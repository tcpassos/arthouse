"""The editor's start pictures: a block whose picture is made from its own text and who
is in it (`picture`, `who`), drawn in the background, without moving the scene's version."""
from __future__ import annotations

import json

import pytest

from arthouse import elements as elements_mod
from arthouse import elements_server, scene_server, scenes
from arthouse.scenes import Block, Keyframe, Scene, Who
from tests.test_edit import world  # noqa: F401  (a fixture)

SID = "scene-test-0001"


def _scene(*blocks: Block) -> Scene:
    return Scene(id=SID, model="wan22", blocks=list(blocks))


def _page(result) -> dict:
    return json.loads(result.content[0].text)


def _mira(cfg, source) -> str:
    elements_server.elements("add", name="Mira", traits="green eyes, freckles", look="yellow raincoat",
                     generation_id=source.id, scene_id=SID)
    return elements_mod.find(cfg.data_dir, "Mira").id


def test_a_picture_block_waits_for_its_text_and_is_cut():
    from arthouse.modelpkg import load_package
    from tests.test_scenes import MODELS
    wan = load_package(MODELS / "wan22")
    scene = _scene(Block(id="a", kind="gen", prompt="walks"),
                   Block(id="b", kind="gen", picture="elements"))
    scenes.normalize(scene.blocks, wan.timeline)
    assert scene.blocks[1].joined is False
    plans = scenes.plans(scene, wan)
    assert plans[1]["state"] == "needs_keyframe" and plans[1]["needs_text"]
    scene.blocks[1].prompt = "Mira lifts the mug"
    plans = scenes.plans(scene, wan)
    assert plans[1]["state"] == "needs_keyframe" and "needs_text" not in plans[1]
    assert scenes.picture_text(scene.blocks[1]) == "Mira lifts the mug"


def test_choosing_one_of_its_own_pictures_keeps_what_it_is_made_from():
    scene = _scene(Block(id="a", kind="gen", prompt="x", picture="elements", start="g2", joined=False,
                         keyframes=[Keyframe(generation_id="g1"), Keyframe(generation_id="g2")]))
    back = scenes.blocks_from(scenes.merged(scene, [{"id": "a", "start": "g1"}]))[0]
    assert back.start == "g1" and back.picture == "elements"
    mine = scenes.blocks_from(scenes.merged(scene, [{"id": "a", "start": "u9"}]))[0]
    assert mine.start == "u9" and mine.picture is None
    # A caller that read the block before its picture came does not empty it...
    old = scenes.blocks_from(scenes.merged(scene, [{"id": "a", "start": None, "prompt": "y"}]))[0]
    assert old.start == "g2" and old.prompt == "y"
    # ...but joining the seam does (the block then carries on from the one before).
    joined = scenes.blocks_from(scenes.merged(
        scene, [{"id": "a", "start": None, "picture": None, "joined": True}]))[0]
    assert joined.start is None and joined.picture is None
    # A picture made from the chat's plan: joining (from the editor) drops the plan too,
    # and the chat drops the picture by clearing the plan with it.
    chat = _scene(Block(id="a", kind="gen", start="g1", start_plan="@Mira waves", joined=False,
                        keyframes=[Keyframe(generation_id="g1", text="@Mira waves")]))
    joined = scenes.blocks_from(scenes.merged(chat, [{"id": "a", "start": None, "joined": True}]))[0]
    assert joined.start is None and joined.start_plan is None and joined.joined
    dropped = scenes.blocks_from(scenes.merged(chat, [{"id": "a", "start": None,
                                                      "start_plan": None}]))[0]
    assert dropped.start is None and dropped.start_plan is None
    replanned = scenes.blocks_from(scenes.merged(chat, [{"id": "a", "start": None,
                                                        "start_plan": "@Mira runs"}]))[0]
    assert replanned.start is None and replanned.start_plan == "@Mira runs"


def test_who_is_in_the_picture_and_plain_names_become_mentions(world):  # noqa: F811
    _, cfg, source = world
    scenes.save(cfg.data_dir, _scene())
    mira = _mira(cfg, source)
    everyone = elements_mod.entries(cfg.data_dir)
    block = Block(id="a", kind="gen", prompt="Mira lifts the mug", picture="elements",
                  who=[Who(id=mira)])
    found, wrong, loose = elements_server.who_in(block.prompt, block, everyone)
    assert [e.name for e, _ in found] == ["Mira"] and not wrong and not loose
    assert elements_server.mark_names("Mira lifts the mug, mira laughs", found) == \
        "@Mira lifts the mug, mira laughs"  # case-sensitive: "mira" may be a word, not the name
    assert elements_server.mark_names("@Mira waves", found) == "@Mira waves"


@pytest.mark.asyncio
async def test_the_editor_draws_a_picture_without_moving_the_version(world):  # noqa: F811
    fake, cfg, source = world
    fake.files += ["anima-role-ref-kv-v2.0.safetensors"]
    scenes.save(cfg.data_dir, _scene(Block(id="a", kind="gen", prompt="walks"),
                                     Block(id="b", kind="gen", picture="elements", joined=False)))
    mira = _mira(cfg, source)
    version = scenes.load(cfg.data_dir, SID).version
    # No text yet: the button is refused, and Generate too.
    refused = _page(await scene_server.scene_edit(SID, action="picture", block="b"))
    assert "write what happens first" in refused["error"]
    blocks = [{"id": "a"}, {"id": "b", "prompt": "Mira lifts the mug", "who": [{"id": mira}]}]
    page = _page(await scene_server.scene_edit(SID, version=version, blocks=blocks))
    version = page["version"]
    made = await elements_server.make_picture(SID, "b")
    assert made["status"] == "done"
    scene = scenes.load(cfg.data_dir, SID)
    b = scene.blocks[1]
    assert b.start == made["generation_id"] and b.picture == "elements" and b.start_plan is None
    assert scene.version == version          # the editor's unsaved edits are not outdated
    prompt = json.dumps(fake.submitted[-1])
    assert "the character lifts the mug" in prompt and "green eyes, freckles" in prompt

    view = scene_server.view(scene, for_page=True)
    vb = view["blocks"][1]
    assert vb["pictures"] == [made["generation_id"]] and "keyframe_stale" not in vb
    assert view["element_entries"][0]["name"] == "Mira" and view["element_entries"][0]["blocks"] == [2]
    assert view["picture_with"]["model"] == "Anima"

    # Changing the text or who is in it dates the picture.
    page = _page(await scene_server.scene_edit(
        SID, version=version, blocks=[{"id": "a"}, {"id": "b", "prompt": "Mira drinks"}]))
    assert page["blocks"][1]["keyframe_stale_why"] == [{"code": "text"}]
    page = _page(await scene_server.scene_edit(
        SID, version=page["version"], blocks=[{"id": "a"}, {"id": "b", "prompt": "Mira lifts the mug",
                                                "who": []}]))
    # The text names her as written, so she is in the picture either way.
    assert "keyframe_stale_why" not in page["blocks"][1]


@pytest.mark.asyncio
async def test_generate_refuses_a_picture_block_with_no_text(world):  # noqa: F811
    _, cfg, _ = world
    scenes.save(cfg.data_dir, _scene(Block(id="a", kind="gen", picture="elements")))
    out = _page(await scene_server.scene_edit(SID, render=[]))
    assert "write what happens in them first" in out["error"]


def test_show_scene_moves_the_live_editor_down(world):  # noqa: F811
    _, cfg, _ = world
    scenes.save(cfg.data_dir, _scene(Block(id="a", kind="gen", prompt="walks")))
    result = scene_server.show_scene(SID)        # no page in this client: nothing moves
    assert result.structured_content == {"scene_id": SID}
    assert scenes.load(cfg.data_dir, SID).page_epoch == 0


def test_a_second_ask_while_drawing_draws_once(monkeypatch):
    drawn = []
    asks = {}

    async def fake_make(sid, bid, stop=None):
        drawn.append(bid)
        if len(drawn) == 1:
            elements_server.ask_picture(sid, bid)     # asked again while it is drawn
            asks["drawing"] = elements_server.drawing(sid)
        return {"status": "done"}

    monkeypatch.setattr(elements_server, "make_picture", fake_make)
    with elements_server._pic_lock:
        elements_server._pic_queue["s1"] = ["b1"]
        elements_server._pic_busy.add("s1")
    elements_server._pic_worker("s1")
    assert drawn == ["b1"] and asks["drawing"] == ["b1"]
    assert elements_server.drawing("s1") == []


@pytest.mark.asyncio
async def test_a_scene_from_the_cast_not_from_its_portrait(world, monkeypatch):  # noqa: F811
    _, cfg, source = world
    asked = []
    monkeypatch.setattr(elements_server, "ask_picture", lambda s, b: asked.append(b))
    monkeypatch.setattr(scene_server, "_editor_offered", lambda ctx: True)
    monkeypatch.setattr(scene_server, "_editor_shown", lambda ctx: True)
    elements_server.elements("add", name="Mira", traits="green eyes", generation_id=source.id)
    mira = elements_mod.find(cfg.data_dir, "Mira").id
    # The portrait given as the first image becomes a picture made with her.
    out = _page(scene_server.plan_scene(model="wan22", seconds=5, start=source.id,
                                        beats=["Mira glances to the side"]))
    scene = scenes.load(cfg.data_dir, out["scene_id"])
    b = scene.blocks[0]
    assert b.start is None and b.picture == "elements" and [w.id for w in b.who] == [mira]
    assert scene.elements == [mira] and asked == [b.id]
    assert any("portrait" in s for s in out["changed"])
    # With `elements` and no start: the same, with what the picture shows.
    out = _page(scene_server.plan_scene(model="wan22", seconds=5, elements=["Mira"],
                                        start_plan="@Mira at the window", beats=["she waves"]))
    scene = scenes.load(cfg.data_dir, out["scene_id"])
    b = scene.blocks[0]
    assert b.picture == "elements" and b.start_plan == "@Mira at the window" and scene.elements == [mira]
    bad = _page(scene_server.plan_scene(model="wan22", seconds=5, elements=["Nora"], beats=["x"]))
    assert "no one called 'Nora'" in bad["error"]
    # scene_update: who by name, and the portrait as a start again.
    got = _page(await scene_server.get_scene(out["scene_id"]))
    blocks = [{"id": got["blocks"][0]["id"], "start": source.id, "prompt": "she waves"},
              {"prompt": "she sits", "who": ["Mira"], "picture": "elements", "joined": False}]
    up = _page(await scene_server.scene_update(out["scene_id"], version=got["version"],
                                               blocks=blocks))
    assert up.get("status") != "error", up
    scene = scenes.load(cfg.data_dir, out["scene_id"])
    assert scene.blocks[0].start is None and scene.blocks[0].picture == "elements"
    assert [w.id for w in scene.blocks[1].who] == [mira]


@pytest.mark.asyncio
async def test_putting_someone_in_a_block_puts_them_in_the_scene(world):  # noqa: F811
    _, cfg, source = world
    elements_server.elements("add", name="Mira", traits="green eyes", generation_id=source.id)
    mira = elements_mod.find(cfg.data_dir, "Mira").id
    scenes.save(cfg.data_dir, _scene(Block(id="a", kind="gen", prompt="walks", picture="elements")))
    view = scene_server.view(scenes.load(cfg.data_dir, SID), for_page=True)
    assert [e["name"] for e in view["element_entries"]] == ["Mira"]
    assert view["element_entries"][0]["in_scene"] is False
    page = _page(await scene_server.scene_edit(SID, blocks=[{"id": "a", "who": [{"id": mira}]}]))
    assert scenes.load(cfg.data_dir, SID).elements == [mira]
    # Taken out of the scene's cast in the chat, she is not put back by the next save.
    elements_server.elements("remove", name="Mira", scene_id=SID)
    await scene_server.scene_edit(SID, version=page["version"],
                                  blocks=[{"id": "a", "prompt": "runs"}])
    assert scenes.load(cfg.data_dir, SID).elements == []


def test_fix_blocks_keeps_the_scenes_own_pictures_and_who(world):  # noqa: F811
    _, cfg, source = world
    elements_server.elements("add", name="Mira", traits="green eyes", generation_id=source.id)
    elements_server.elements("add", name="Leo", traits="tall")
    mira = elements_mod.find(cfg.data_dir, "Mira").id
    leo = elements_mod.find(cfg.data_dir, "Leo").id
    # A frame of the scene the user later made Mira's picture: not converted.
    scene = _scene(Block(id="a", kind="gen", start=source.id, prompt="x", joined=False),
                   Block(id="b", kind="gen", prompt="y", who=[Who(id=leo), Who(id="gone-entry")],
                         joined=False))
    items = [{"id": "a", "start": source.id}, {"id": "b", "start": source.id},
             {"id": "c", "who": [{"id": "gone-entry"}]}]   # one taken out of the cast since
    scene.blocks[0].start = source.id
    assert elements_server.fix_blocks(scene, items) == []
    scene = _scene(Block(id="b", kind="gen", prompt="y", who=[Who(id=leo)], joined=False))
    item = {"id": "b", "start": source.id}
    assert elements_server.fix_blocks(scene, [item])
    assert [w["id"] for w in item["who"]] == [leo, mira]   # Leo stays in
    with pytest.raises(scenes.SceneError):
        elements_server.fix_blocks(scene, [{"id": "b", "who": ["Nora"]}])


@pytest.mark.asyncio
async def test_the_editor_sets_the_scenes_pace(world):  # noqa: F811
    _, cfg, _ = world
    scenes.save(cfg.data_dir, _scene(Block(id="a", kind="gen", prompt="walks", start=None)))
    out = _page(await scene_server.scene_edit(SID, motion="fast"))
    assert scenes.load(cfg.data_dir, SID).motion == "fast" and out.get("status") != "error"
    bad = _page(await scene_server.scene_edit(SID, motion="slow"))
    assert "motion is one of" in bad["error"]


def test_a_scene_runs_the_file_use_file_chose(world, monkeypatch):  # noqa: F811
    from arthouse import server as srv
    seen = []
    monkeypatch.setattr(srv, "_profiled", lambda pkg: seen.append(pkg.name) or pkg)
    scene_server._pkg(_scene())
    assert seen == ["wan22"]


def test_with_no_image_model_the_editor_offers_none_and_says_what_to_do(world, monkeypatch):  # noqa: F811
    _, cfg, _ = world
    from arthouse import server as srv
    monkeypatch.setattr(srv, "_last_available", [])
    scene = _scene(Block(id="a", kind="gen", prompt="walks", picture="elements", joined=False))
    scenes.save(cfg.data_dir, scene)
    view = scene_server.view(scenes.load(cfg.data_dir, SID), for_page=True)
    assert view["picture_with"] == {"none": True}
    out = scene_server._for_agent(scenes.load(cfg.data_dir, SID))
    said = scene_server._next_step(scenes.load(cfg.data_dir, SID), out)
    assert "no image model is installed" in said and "install_package" in said
    # Unknown (ComfyUI not asked yet): the editor names a model as before.
    monkeypatch.setattr(srv, "_last_available", None)
    assert scene_server.view(scenes.load(cfg.data_dir, SID), for_page=True)["picture_with"]["model"]


def test_a_failed_picture_is_in_the_block_view(world):  # noqa: F811
    _, cfg, _ = world
    scenes.save(cfg.data_dir, _scene(Block(id="a", kind="gen", prompt="walks",
                                           picture="elements", joined=False)))
    elements_server._pic_errors[(SID, "a")] = "ComfyUI said no"
    try:
        view = scene_server.view(scenes.load(cfg.data_dir, SID), for_page=True)
        assert view["blocks"][0]["picture_error"] == "ComfyUI said no"
    finally:
        elements_server._pic_errors.pop((SID, "a"), None)


def test_the_video_reads_the_block_s_elements_in_words(world):  # noqa: F811
    _, cfg, source = world
    scenes.save(cfg.data_dir, _scene())
    mira = _mira(cfg, source)
    elements_server.elements("add", name="Mira", variant="winter", look="red coat")
    elements_server.elements("add", name="Nora", traits="short grey hair", generation_id=source.id,
                             scene_id=SID)
    scene = scenes.load(cfg.data_dir, SID)
    text = lambda prompt, how, **kw: elements_server.video_text(  # noqa: E731
        scene, Block(id="a", kind="gen", prompt=prompt, **kw), how)
    # No one named: the text as it is.
    assert text("  a bird flies ", "image") == "a bird flies"
    # From a picture: the mention in the picture's words, no traits.
    assert text("@Mira lifts the mug", "image") == "the character lifts the mug"
    # From the text alone: the traits and the look too; the name tells two apart.
    assert text("@Mira hugs Nora", "text") == (
        "Mira hugs Nora. Mira: green eyes, freckles, yellow raincoat. Nora: short grey hair")
    # The look of the start picture, when the mention names none.
    kf = Keyframe(generation_id="g1", used=[{"id": mira, "variant": "winter"}])
    assert text("@Mira waves", "text", start="g1", keyframes=[kf]) == \
        "the character waves. green eyes, freckles, red coat"
    assert text("@Mira:winter waves", "text") == "the character waves. green eyes, freckles, red coat"
    # A structured prompt (h3): the look ends the description, before the other fields,
    # and what is said keeps the name.
    said = "<d>[Portuguese] Mira, você chegou.</d>"
    fields = "overall_soundscape: Rain.\n\nnon_diegetic_music: N/A"
    prompt = f"d: [Shot 1] @Mira hears {said}\n\n{fields}"
    assert elements_server.video_text(
        scene, Block(id="a", kind="gen", prompt=prompt), "text", "overall_soundscape:") == (
        f"d: [Shot 1] the character hears {said}. green eyes, freckles, yellow raincoat\n\n{fields}")
    assert text("@Mira hears <d>[English] Hi, @Mira!</d>", "image") == \
        "the character hears <d>[English] Hi, Mira!</d>"
    # Who is only spoken of is not in the shot: no look, and no name to tell apart.
    assert text("@Mira says <d>[English] Hi, Nora.</d>", "text") == (
        "the character says <d>[English] Hi, Nora.</d>. green eyes, freckles, yellow raincoat")
    # An @ of no one stays.
    assert text("a sign reads @shop", "image") == "a sign reads @shop"


def test_the_video_names_who_its_picture_named(world):  # noqa: F811
    _, cfg, source = world
    scenes.save(cfg.data_dir, _scene())
    mira = _mira(cfg, source)
    elements_server.elements("add", name="Leo", traits="tall", generation_id=source.id, scene_id=SID)
    leo = elements_mod.find(cfg.data_dir, "Leo").id
    scene = scenes.load(cfg.data_dir, SID)
    # Two characters in the picture: the name, as the picture had it, though only one is named.
    block = Block(id="a", kind="gen", prompt="@Mira waves", who=[Who(id=mira), Who(id=leo)])
    assert elements_server.video_text(scene, block, "image") == "Mira waves"
    # Described once, whatever looks the text names.
    elements_server.elements("add", name="Mira", variant="winter", look="red coat")
    block = Block(id="a", kind="gen", prompt="@Mira:winter and @Mira")
    assert elements_server.video_text(scene, block, "text").count("green eyes") == 1
