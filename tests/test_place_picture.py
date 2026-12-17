"""A place of the elements kept by its picture: on Anima, the lines of the picture at 1.0
together with the character's picture (measured on an RTX 3070), and by its words where
the model, the files or the shapes do not allow it."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from arthouse import elements_server, modelpkg, scenes, server
from arthouse.render import generate as gen_mod
from arthouse.scenes import Block, Scene
from tests.test_edit import world  # noqa: F401  (a fixture)

ROLE_REF = "anima-role-ref-kv-v2.0.safetensors"
LINES = "anima-lllite-any-test-like-v2.safetensors"
SNAPREF = "snapref_v2s_pre1_fp8.safetensors"


def _told(result) -> dict:
    return json.loads(result[0])


def _picture(cfg, gen_id: str, size: tuple[int, int], color=(120, 90, 60)) -> str:
    path = Path(cfg.images_dir) / f"{gen_id}.png"
    Image.new("RGB", size, color).save(path)
    gen_mod.save_generation(cfg.generations_dir, gen_mod.Generation(
        id=gen_id, model="anima", status="done", prompt_id="x", prompt="a cafe", seed=1,
        size=f"{size[0]}x{size[1]}", width=size[0], height=size[1], images=[str(path)]))
    return gen_id


def _scene(text: str, aspect: str = "16:9") -> None:
    scenes.save(server.settings().data_dir, Scene(
        id="scene-test-0001", model="wan22", aspect=aspect,
        blocks=[Block(id="a", kind="gen", prompt="she reads", start_plan=text)]))


def _cafe_and_lia(cfg, source, place_size=(1600, 900)) -> None:
    elements_server.elements("add", name="Lia", traits="silver bob, amber eyes",
                             generation_id=source.id)
    elements_server.elements("add", name="Cafe", kind="place", traits="small wooden cafe",
                             generation_id=_picture(cfg, "20260101-000001-cafe", place_size))


def _applies(graph: dict) -> list[str]:
    """The control nodes of a graph, in the order they sit on the model wire."""
    wanted = {"AnimaRoleRefKVApply", "AnimaLLLiteApply", "SnapRefApply"}
    by_id = {k: v for k, v in graph.items() if v["class_type"] in wanted}
    order: list[str] = []
    for nid, node in by_id.items():
        model_in = node["inputs"].get("model")
        if not (isinstance(model_in, list) and model_in[0] in by_id):
            order.insert(0, nid)
    while len(order) < len(by_id):
        nxt = next(k for k, v in by_id.items()
                   if isinstance(v["inputs"].get("model"), list) and v["inputs"]["model"][0] == order[-1])
        order.append(nxt)
    return [by_id[k]["class_type"] for k in order]


@pytest.mark.asyncio
async def test_a_place_with_a_picture_goes_by_its_lines_with_the_character(world):  # noqa: F811
    fake, cfg, source = world
    fake.files += [ROLE_REF, LINES]
    _cafe_and_lia(cfg, source)
    _scene("@Lia reads by the window in @Cafe")
    out = _told(await elements_server.scene_keyframe("scene-test-0001"))
    assert out["status"] == "done"
    assert out["made"][0]["elements"] == ["Lia by its image", "Cafe by its image"]
    sent = fake.submitted[-1]
    assert _applies(sent) == ["AnimaRoleRefKVApply", "AnimaLLLiteApply"]
    lines = next(n for n in sent.values() if n["class_type"] == "AnimaLLLiteApply")
    assert lines["inputs"]["strength"] == 1.0
    # The place's picture goes whole (the render crops it), the character's padded.
    loaded = [n["inputs"]["image"].removeprefix("arthouse-").rsplit("-", 1)[0]
              for n in sent.values() if n["class_type"] == "LoadImage"]
    refs = [gen_mod.load_generation(cfg.generations_dir, g) for g in loaded]
    assert sorted((r.width, r.height) for r in refs) == [(1344, 768), (1600, 900)]
    assert {r.operation for r in refs} == {elements_server.CAST_REF}


@pytest.mark.asyncio
async def test_a_missing_lines_file_leaves_the_place_to_its_words(world):  # noqa: F811
    fake, cfg, source = world
    fake.files[:] = [f for f in fake.files if f != LINES] + [ROLE_REF]
    _cafe_and_lia(cfg, source)
    _scene("@Lia reads in @Cafe")
    out = _told(await elements_server.scene_keyframe("scene-test-0001"))
    assert out["status"] == "done"
    assert out["made"][0]["elements"] == [
        "Lia by its image", "Cafe by its words (the lines control is not installed)"]
    assert _applies(fake.submitted[-1]) == ["AnimaRoleRefKVApply"]


@pytest.mark.asyncio
async def test_the_style_gives_way_to_the_character_and_the_place(world):  # noqa: F811
    fake, cfg, source = world
    fake.files += [ROLE_REF, LINES, SNAPREF]
    elements_server.elements("add", name="Ink", kind="style", traits="ink lines",
                             generation_id=_picture(cfg, "20260101-000002-inkk", (768, 768)))
    _cafe_and_lia(cfg, source)
    # The style is named first: the order of the text does not decide.
    _scene("@Ink @Lia reads in @Cafe")
    out = _told(await elements_server.scene_keyframe("scene-test-0001"))
    said = out["made"][0]["elements"]
    assert "Lia by its image" in said and "Cafe by its image" in said
    assert any(s.startswith("Ink by its words (anima cannot add it to") for s in said)
    assert _applies(fake.submitted[-1]) == ["AnimaRoleRefKVApply", "AnimaLLLiteApply"]


@pytest.mark.asyncio
async def test_a_wide_place_in_a_tall_scene_goes_by_its_words(world):  # noqa: F811
    fake, cfg, source = world
    fake.files += [ROLE_REF, LINES]
    _cafe_and_lia(cfg, source)
    _scene("@Lia reads in @Cafe", aspect="9:16")
    out = _told(await elements_server.scene_keyframe("scene-test-0001"))
    assert out["made"][0]["elements"][1].startswith("Cafe by its words (its image is not")
    assert _applies(fake.submitted[-1]) == ["AnimaRoleRefKVApply"]


@pytest.mark.asyncio
async def test_a_place_alone_follows_its_lines(world):  # noqa: F811
    fake, cfg, _ = world
    fake.files += [LINES]
    elements_server.elements("add", name="Cafe", kind="place", traits="small wooden cafe",
                             generation_id=_picture(cfg, "20260101-000001-cafe", (1344, 768)))
    _scene("@Cafe at dusk, empty")
    out = _told(await elements_server.scene_keyframe("scene-test-0001"))
    assert out["made"][0]["elements"] == ["Cafe by its image"]
    assert _applies(fake.submitted[-1]) == ["AnimaLLLiteApply"]


@pytest.mark.asyncio
async def test_a_new_picture_of_the_place_dates_the_block(world):  # noqa: F811
    fake, cfg, source = world
    fake.files += [ROLE_REF, LINES]
    _cafe_and_lia(cfg, source)
    _scene("@Lia reads in @Cafe")
    await elements_server.scene_keyframe("scene-test-0001")
    told = _told(elements_server.elements("update", name="Cafe", generation_id=_picture(
        cfg, "20260101-000003-caf2", (1344, 768), color=(10, 200, 30)), view="anchor"))
    assert told["status"] == "done", told
    scene = scenes.load(cfg.data_dir, "scene-test-0001")
    assert elements_server.keyframe_stale(scene, scene.blocks[0]) == "Cafe changed"


def test_krea2_keeps_a_place_alone_by_its_words_and_says_so(world):  # noqa: F811
    _, cfg, source = world
    _cafe_and_lia(cfg, source)
    from arthouse import elements as elements_mod
    pkg = modelpkg.load_package(Path(__file__).parents[1] / "models" / "krea2")
    cafe = elements_mod.find(cfg.data_dir, "Cafe")
    controls, why = elements_server._choose_controls([(cafe, None)], pkg, (1792, 1024), None)
    assert controls == []
    assert why[(cafe.id, None)] == ("by its words (on krea2 a place follows its image only "
                                    "with a character that has one)")


def test_follows_are_checked_against_the_controls(tmp_path):
    root = Path(__file__).parents[1] / "models" / "anima"
    text = (root / "model.yaml").read_text(encoding="utf-8")
    bad = text.replace("place: {control: lines, strength: 1.0}",
                       "place: {control: nowhere, strength: 1.0}")
    assert bad != text
    copy = tmp_path / "anima"
    copy.mkdir()
    for f in root.iterdir():
        if f.is_file():
            (copy / f.name).write_bytes(f.read_bytes())
    (copy / "model.yaml").write_text(bad, encoding="utf-8")
    with pytest.raises(modelpkg.PackageError, match="not one of its controls"):
        modelpkg.load_package(copy)
    pkg = modelpkg.load_package(root)
    assert modelpkg.follows(pkg)["place"] == modelpkg.Follow(control="lines", strength=1.0)


@pytest.mark.asyncio
async def test_a_folder_comfyui_cannot_list_counts_as_missing(world, monkeypatch):  # noqa: F811
    fake, cfg, source = world
    fake.files += [ROLE_REF]
    from arthouse.render.client import ComfyClient, ComfyError
    listed = ComfyClient.model_files

    async def model_files(self, folder):
        if folder == "model_patches":
            raise ComfyError("404: no such folder")
        return await listed(self, folder)

    monkeypatch.setattr(ComfyClient, "model_files", model_files)
    _cafe_and_lia(cfg, source)
    _scene("@Lia reads in @Cafe")
    out = _told(await elements_server.scene_keyframe("scene-test-0001"))
    assert out["status"] == "done"
    assert out["made"][0]["elements"][1] == "Cafe by its words (the lines control is not installed)"
    assert _applies(fake.submitted[-1]) == ["AnimaRoleRefKVApply"]


@pytest.mark.asyncio
async def test_the_first_character_with_a_picture_follows_it(world):  # noqa: F811
    fake, _, source = world
    fake.files += [ROLE_REF]
    elements_server.elements("add", name="Nora", traits="red hair")
    elements_server.elements("add", name="Lia", traits="silver bob", generation_id=source.id)
    _scene("@Nora and @Lia wave")
    out = _told(await elements_server.scene_keyframe("scene-test-0001"))
    assert out["made"][0]["elements"] == ["Nora by its words", "Lia by its image"]
    assert "warnings" not in out
    assert _applies(fake.submitted[-1]) == ["AnimaRoleRefKVApply"]
