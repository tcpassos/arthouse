"""A character's own image model file: kept by package with the values the file needs,
used for the scenes it is the first character of (one file per scene), and the controls
a larger file cannot follow left to the words (measured on an RTX 3070 with Nova Anime
2.9B: the face holds, the lines of a place's picture do nothing)."""

from __future__ import annotations

import json

import pytest

from arthouse import elements as elements_mod
from arthouse import (
    elements_page,
    elements_server,
    modelpkg,
    profiles,
    scene_server,
    scenes,
    server,
)
from arthouse.modelpkg import BlockMap, PackageError
from arthouse.scenes import Block, Scene, Who
from tests.test_edit import world  # noqa: F401  (a fixture)
from tests.test_place_picture import LINES, ROLE_REF, _cafe_and_lia, _told

NOVA = "nova-anime-29b.safetensors"
OTHER = "anima-other.safetensors"


def _files(fake) -> None:
    fake.files += [ROLE_REF, NOVA, OTHER]


def _sent_model(fake) -> tuple[str, int]:
    graph = fake.submitted[-1]
    unet = next(n for n in graph.values() if n["class_type"] == "UNETLoader")
    sampler = next(n for n in graph.values() if n["class_type"] == "KSampler")
    return unet["inputs"]["unet_name"], sampler["inputs"]["steps"]


def _scene(blocks: list[Block], **more) -> Scene:
    scene = Scene(id="scene-test-0001", model="wan22", aspect="16:9", blocks=blocks, **more)
    scenes.save(server.settings().data_dir, scene)
    return scene


def _anima():
    return server.image_packages()["anima"]


# --- the values of a file ---------------------------------------------------------------

def test_a_file_named_in_the_params_brings_its_own_values_not_the_chosen_ones(world):  # noqa: F811
    cfg = server.settings()
    pkg = _anima()
    profiles.write(cfg.data_dir, "anima", NOVA, {"params": {"steps": 28, "cfg": 5.0}, "source": "given"})
    profiles.write(cfg.data_dir, "anima", OTHER, {"params": {"steps": 12}, "source": "given"})
    assert server.file_values(pkg, {"model": NOVA}) == {"model": NOVA, "steps": 28, "cfg": 5.0}
    # The file every render uses is another one: still the named file's values only.
    from arthouse import choices
    choices.write(cfg.data_dir, "anima", "model", OTHER)
    assert server.file_values(pkg, {"model": NOVA, "steps": 30}) == {
        "model": NOVA, "steps": 30, "cfg": 5.0}
    # The package's own file has no values of its own, whatever the chosen one has.
    own = "anima-turbo-v1.2b.safetensors"
    assert server.file_values(pkg, {"model": own}) == {"model": own}
    assert server.file_values(pkg, None) == {"model": OTHER, "steps": 12}
    assert server.model_file(pkg) == OTHER and server.model_file(pkg, {"model": NOVA}) == NOVA


def test_a_block_map_names_only_controls_of_the_package(world):  # noqa: F811
    bm = BlockMap.model_validate({"from": 2, "to": 3, "map": [0, 2], "controls": ["character"]})
    assert bm.controls == ["character"]
    assert _anima().library["lora"].block_maps[0].controls == ["character", "pose"]
    pkg = _anima().model_copy(deep=True)
    pkg.library["lora"].block_maps[0].controls = ["nothing"]
    with pytest.raises(PackageError, match="nothing"):
        modelpkg._validate_controls(pkg)


# --- a character's file -----------------------------------------------------------------

def test_a_file_with_no_values_kept_is_refused_until_the_user_says_them(world):  # noqa: F811
    _, cfg, source = world
    elements_server.elements("add", name="Mira", traits="red hair", generation_id=source.id)
    out = _told(elements_server.elements("update", name="Mira", model={"file": NOVA}))
    assert out["status"] == "error" and "steps and cfg" in out["error"]
    out = _told(elements_server.elements("update", name="Mira",
                                         model={"file": NOVA, "params": {"steps": 28, "cfg": 5}}))
    assert out["status"] == "done" and out["entry"]["models"] == {"anima": NOVA}
    assert profiles.read(cfg.data_dir, "anima", NOVA)["params"] == {"steps": 28, "cfg": 5.0}
    # Kept: another character takes the same file without saying the values again.
    elements_server.elements("add", name="Nora", traits="black hair",
                             model={"file": NOVA})
    assert elements_mod.find(cfg.data_dir, "Nora").models == {"anima": NOVA}
    # "" takes it off; a place has none.
    out = _told(elements_server.elements("update", name="Mira", model={"file": ""}))
    assert "models" not in out["entry"]
    elements_server.elements("add", name="Cafe", kind="place", traits="small cafe")
    out = _told(elements_server.elements("update", name="Cafe", model={"file": NOVA}))
    assert out["status"] == "error" and "only a character" in out["error"]


# --- the scene's file -------------------------------------------------------------------

def _two_characters(cfg, source):
    profiles.write(cfg.data_dir, "anima", NOVA, {"params": {"steps": 28, "cfg": 5.0}, "source": "given"})
    profiles.write(cfg.data_dir, "anima", OTHER, {"params": {"steps": 12}, "source": "given"})
    elements_server.elements("add", name="Mira", traits="red hair", generation_id=source.id,
                             model={"file": NOVA})
    elements_server.elements("add", name="Nora", traits="black hair", model={"file": OTHER})


def test_the_scene_uses_the_file_of_its_first_character_in_block_order(world):  # noqa: F811
    _, cfg, source = world
    _two_characters(cfg, source)
    everyone = elements_mod.entries(cfg.data_dir)
    nora = next(e for e in everyone if e.name == "Nora")
    scene = _scene([Block(id="a", kind="gen", prompt="x", start_plan="@Nora waits"),
                    Block(id="b", kind="gen", prompt="y", start_plan="@Mira runs")])
    found = elements_server.scene_file(scene, _anima(), everyone)
    assert (found["file"], found["by"], found["chosen"]) == (OTHER, "Nora", False)
    assert [c["name"] for c in found["choices"]] == ["Nora", "Mira"]
    assert elements_server.file_conflict(found) == ["Mira"]
    # Who the editor put in the first block counts first.
    scene.blocks[0].who = [Who(id=nora.id)]
    scene.blocks[0].start_plan = "@Mira and Nora"
    assert elements_server.scene_file(scene, _anima(), everyone)["by"] == "Nora"
    scene.blocks[0].who = []
    assert elements_server.scene_file(scene, _anima(), everyone)["by"] == "Mira"
    # The user's choice wins, and is shown as whose it is.
    scene.image_file = NOVA
    scene.image_model = "anima"
    found = elements_server.scene_file(scene, _anima(), everyone)
    assert (found["file"], found["by"], found["chosen"]) == (NOVA, "Mira", True)
    # No character with a file: the file every render uses.
    bare = Scene(id="scene-test-0002", model="wan22", blocks=[])
    assert elements_server.scene_file(bare, _anima(), everyone)["file"] is None


@pytest.mark.asyncio
async def test_a_frame_is_drawn_with_the_scene_file_and_its_values(world):  # noqa: F811
    fake, cfg, source = world
    _files(fake)
    _two_characters(cfg, source)
    _scene([Block(id="a", kind="gen", prompt="x", start_plan="@Mira and @Nora at the stop")])
    out = _told(await elements_server.scene_keyframe("scene-test-0001"))
    assert out["status"] == "done"
    assert _sent_model(fake) == (NOVA, 28)
    assert any("Nora has an image model file of their own" in w for w in out["warnings"])
    # The editor says which file, whose, and offers Nora's in a click.
    scene = scenes.load(cfg.data_dir, "scene-test-0001")
    w = elements_server.picture_with(scene)
    assert w["model"] == "nova-anime-29b" and w["by"] == "Mira"
    assert [c["name"] for c in w["choices"]] == ["Mira", "Nora"] and w["file"] == NOVA
    # Nora's file chosen for the scene: the picture is out of date, by its model.
    with scenes.lock():
        scene = scenes.load(cfg.data_dir, "scene-test-0001")
        scene_server._choose_image_file(scene, OTHER)
        scenes.save(cfg.data_dir, scene)
    scene = scenes.load(cfg.data_dir, "scene-test-0001")
    why = elements_server.stale_reasons(scene.blocks[0], scene.elements,
                                        elements_server.scene_model(scene))
    assert [c for c, _, _ in why] == ["model"]
    with pytest.raises(scenes.SceneError):
        scene_server._choose_image_file(scene, "not-theirs.safetensors")
    scene_server._choose_image_file(scene, "")
    assert scene.image_file is None


@pytest.mark.asyncio
async def test_a_scene_with_no_character_file_draws_as_before(world):  # noqa: F811
    fake, cfg, source = world
    _files(fake)
    elements_server.elements("add", name="Mira", traits="red hair", generation_id=source.id)
    _scene([Block(id="a", kind="gen", prompt="x", start_plan="@Mira at the stop")])
    out = _told(await elements_server.scene_keyframe("scene-test-0001"))
    assert out["status"] == "done" and "warnings" not in out
    assert _sent_model(fake) == ("anima-turbo-v1.2b.safetensors", 8)
    scene = scenes.load(cfg.data_dir, "scene-test-0001")
    assert elements_server.stale_reasons(scene.blocks[0], scene.elements,
                                         elements_server.scene_model(scene)) == []


@pytest.mark.asyncio
async def test_a_larger_file_leaves_the_place_to_its_words(world, monkeypatch):  # noqa: F811
    fake, cfg, source = world
    fake.files += [ROLE_REF, LINES, NOVA]
    profiles.write(cfg.data_dir, "anima", NOVA, {"params": {"steps": 28}, "source": "given"})
    _cafe_and_lia(cfg, source)
    elements_server.elements("update", name="Lia", model={"file": NOVA})
    # As the weights of a 40-block file say (see `controls` under block_maps).
    monkeypatch.setattr(server, "file_controls",
                        lambda pkg, file: {"character", "pose"} if file == NOVA else None)
    _scene([Block(id="a", kind="gen", prompt="x", start_plan="@Lia reads in @Cafe")])
    out = _told(await elements_server.scene_keyframe("scene-test-0001"))
    assert out["made"][0]["elements"] == [
        "Lia by its image", "Cafe by its words (nova-anime-29b keeps a place by its words)"]
    scene = scenes.load(cfg.data_dir, "scene-test-0001")
    assert scene.blocks[0].keyframes[-1].place_words == "model"
    assert elements_server.picture_with(scene)["follows_place"] is False


# --- the page ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_the_page_saves_a_file_with_its_values(world):  # noqa: F811
    fake, cfg, source = world
    _files(fake)
    elements_server.elements("add", name="Mira", traits="red hair", generation_id=source.id)
    mira = elements_mod.find(cfg.data_dir, "Mira")
    told = json.loads((await elements_page.elements_page(
        "save", id=mira.id, seen=mira.version, fields={"models": {"anima": NOVA}})).content[0].text)
    assert told["code"] == "model_recipe"
    told = json.loads((await elements_page.elements_page(
        "save", id=mira.id, seen=mira.version, fields={"models": {"anima": {
            "file": NOVA, "params": {"steps": 28, "cfg": 5}}}})).content[0].text)
    assert told["status"] == "done" and told["entry"]["models"] == {"anima": NOVA}
    told = json.loads((await elements_page.elements_page(
        "save", id=mira.id, seen=told["entry"]["version"],
        fields={"models": {"anima": "missing.safetensors"}})).content[0].text)
    assert told["code"] == "model_file"
    files = await elements_page._model_files(_anima())
    assert files["files"][0]["own"] and files["files"][0]["recipe"] == {}
    nova = next(f for f in files["files"] if f["file"] == NOVA)
    assert nova["recipe"] == {"steps": 28, "cfg": 5.0} and nova["title"] == "nova-anime-29b"
    assert set(files["asks"]) == {"steps", "cfg"}


@pytest.mark.asyncio
async def test_a_picture_of_the_default_file_is_out_of_date_once_a_character_has_one(world):  # noqa: F811
    fake, cfg, source = world
    _files(fake)
    elements_server.elements("add", name="Mira", traits="red hair", generation_id=source.id)
    _scene([Block(id="a", kind="gen", prompt="x", start_plan="@Mira at the stop")])
    await elements_server.scene_keyframe("scene-test-0001")
    profiles.write(cfg.data_dir, "anima", NOVA, {"params": {"steps": 28}, "source": "given"})
    elements_server.elements("update", name="Mira", model={"file": NOVA})
    scene = scenes.load(cfg.data_dir, "scene-test-0001")
    why = elements_server.stale_reasons(scene.blocks[0], scene.elements,
                                        elements_server.scene_model(scene))
    assert [c for c, _, _ in why] == ["model"]


def test_the_file_can_be_chosen_before_the_first_picture(world):  # noqa: F811
    _, cfg, source = world
    _two_characters(cfg, source)
    scene = _scene([Block(id="a", kind="gen", prompt="x", start_plan="@Mira and @Nora")])
    assert scene.image_model is None
    scene_server._choose_image_file(scene, OTHER)
    assert scene.image_file == OTHER
    assert elements_server.scene_file(scene, _anima())["by"] == "Nora"
    # Nora takes another file: the scene goes back to its first character's.
    nora = elements_mod.find(cfg.data_dir, "Nora")
    nora.models = {"anima": NOVA}
    elements_mod.save(cfg.data_dir, nora)
    found = elements_server.scene_file(scene, _anima())
    assert (found["file"], found["chosen"]) == (NOVA, False)


def test_a_refused_file_leaves_nothing_saved(world):  # noqa: F811
    _, cfg, _source = world
    out = _told(elements_server.elements("add", name="Mira", traits="red hair",
                                         model={"file": NOVA}))
    assert out["status"] == "error"
    assert elements_mod.find(cfg.data_dir, "Mira") is None
    elements_server.elements("add", name="Mira", traits="red hair")
    out = _told(elements_server.elements("update", name="Mira", traits="blue hair",
                                         model={"file": NOVA, "params": {"steps": "many"}}))
    assert out["status"] == "error"
    assert elements_mod.find(cfg.data_dir, "Mira").traits == "red hair"
