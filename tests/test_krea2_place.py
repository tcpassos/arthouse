"""A place of the elements kept by its picture on Krea 2: the place and the character go
in together through `character_in_place`, Identity Edit with two pictures (the place
first, then who goes into it), measured on a pod (A40)."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from PIL import Image

from arthouse import elements as elements_mod
from arthouse import elements_server, modelpkg, server
from arthouse.render import control
from arthouse.render import generate as gen_mod
from tests.test_edit import world  # noqa: F401  (a fixture)
from tests.test_place_picture import _cafe_and_lia, _picture

MODELS = Path(__file__).parents[1] / "models"


def _krea2() -> modelpkg.ModelPackage:
    return modelpkg.load_package(MODELS / "krea2")


def _by_type(graph: dict) -> dict[str, dict]:
    return {node["class_type"]: node for node in graph.values()}


def _package_copy(tmp_path: Path, name: str, old: str, new: str) -> Path:
    root = MODELS / name
    text = (root / "model.yaml").read_text(encoding="utf-8")
    changed = text.replace(old, new)
    assert changed != text
    copy = tmp_path / name
    copy.mkdir()
    for f in root.iterdir():
        if f.is_file():
            (copy / f.name).write_bytes(f.read_bytes())
    (copy / "model.yaml").write_text(changed, encoding="utf-8")
    return copy


# --- The control ---------------------------------------------------------------------

def test_the_place_is_the_scene_and_the_person_the_reference_beside_it():
    pkg = _krea2()
    spec = pkg.controls["character_in_place"]
    assert control.second(spec) and not control.dialed(spec)
    assert next(iter(pkg.controls)) != "character_in_place"   # not the default kind
    graph, _ = gen_mod.build_graph(pkg, prompt="she sits at a table", seed=1)
    control.apply(graph, spec, "arthouse-place.png", None,
                  operation=pkg.operation(gen_mod.OPERATION), second_name="arthouse-lia.png")
    loads = {nid: n["inputs"]["image"] for nid, n in graph.items() if n["class_type"] == "LoadImage"
             and n["inputs"]["image"].startswith("arthouse-")}
    assert sorted(loads.values()) == ["arthouse-lia.png", "arthouse-place.png"]
    place = next(k for k, v in loads.items() if v == "arthouse-place.png")
    lia = next(k for k, v in loads.items() if v == "arthouse-lia.png")
    nodes = _by_type(graph)
    patch = nodes["Krea2EditModelPatch"]["inputs"]
    assert patch["source_image"] == [place, 0] and patch["source_image_b"] == [lia, 0]
    assert graph[patch["source_latent"][0]]["inputs"]["pixels"] == [place, 0]
    assert patch["ref_position"].startswith("beside") and patch["ref_position_a"].startswith("aligned")
    assert patch["ref_boost"] == 1.0 and patch["ref_boost_a"] == 1.0
    sampler = nodes["KSampler"]["inputs"]
    for wire in ("positive", "negative"):
        enc = graph[sampler[wire][0]]["inputs"]
        assert enc["image"] == [place, 0] and enc["image_b"] == [lia, 0]
    assert not any(isinstance(value, str) and value.startswith("$")
                   for each in graph.values() for value in each["inputs"].values())


def test_a_second_image_is_asked_for_only_where_it_is_read():
    pkg = _krea2()
    both = control.parse({"generation_id": "a", "kind": "character_in_place",
                          "second_generation_id": "b"}, pkg.controls)
    assert control.settle(both, pkg.controls, drawing=False)["second_generation_id"] == "b"
    with pytest.raises(ValueError, match="second_generation_id"):
        control.settle(control.parse({"generation_id": "a", "kind": "character_in_place"},
                                     pkg.controls), pkg.controls, drawing=False)
    with pytest.raises(ValueError, match="follows one image"):
        control.settle(control.parse({"generation_id": "a", "kind": "character",
                                      "second_generation_id": "b"}, pkg.controls),
                       pkg.controls, drawing=False)
    with pytest.raises(ValueError, match="names the second image"):
        control.parse({"generation_id": "a", "second_generation_id": ""}, pkg.controls)
    graph, _ = gen_mod.build_graph(pkg, prompt="p", seed=1)
    with pytest.raises(ValueError, match="second image"):
        control.apply(graph, pkg.controls["character_in_place"], "x.png", None,
                      operation=pkg.operation(gen_mod.OPERATION))


def test_the_second_image_keeps_its_shape_and_shrinks_to_the_render(tmp_path):
    path = tmp_path / "big.png"
    Image.new("RGB", (4000, 3000)).save(path)
    import io
    with Image.open(io.BytesIO(control.whole(str(path), (1792, 1024)))) as img:
        assert img.width * img.height <= 1792 * 1024
        assert abs(img.width / img.height - 4 / 3) < 0.01
    small = tmp_path / "small.png"
    Image.new("RGB", (512, 512)).save(small)
    with Image.open(io.BytesIO(control.whole(str(small), (1792, 1024)))) as img:
        assert img.size == (512, 512)


# --- The package ---------------------------------------------------------------------

def test_krea2_follows_a_place_with_the_character():
    follows = modelpkg.follows(_krea2())
    assert follows["place"].control == "character_in_place"
    assert follows["character"].control == "character"
    assert modelpkg.place_needs_character(_krea2())
    assert not modelpkg.place_needs_character(modelpkg.load_package(MODELS / "anima"))


def test_only_a_place_follows_a_control_with_a_second_image(tmp_path):
    copy = _package_copy(tmp_path, "krea2", "  character: {control: character}\n  place:",
                         "  character: {control: character_in_place}\n  place:")
    with pytest.raises(modelpkg.PackageError, match="second image"):
        modelpkg.load_package(copy)


def test_a_drawing_is_never_the_second_image(tmp_path):
    copy = _package_copy(tmp_path, "krea2",
                         "    file: krea2_identity_edit_v1_2_r64.safetensors\n    nodes:\n"
                         "      lora:\n        class_type: LoraLoaderModelOnly\n"
                         "        inputs: {model: $model, lora_name: $file, strength_model: 1.0}\n"
                         "      source:\n        class_type: VAEEncode\n"
                         "        inputs: {pixels: $image, vae: $vae}\n      told:\n"
                         "        class_type: Krea2EditGroundedEncode\n"
                         "        inputs: {clip: $clip, prompt: $prompt, image: $image, image_b:",
                         "    file: krea2_identity_edit_v1_2_r64.safetensors\n"
                         "    drawing_strength: 0.7\n    nodes:\n"
                         "      lora:\n        class_type: LoraLoaderModelOnly\n"
                         "        inputs: {model: $model, lora_name: $file, strength_model: 1.0}\n"
                         "      source:\n        class_type: VAEEncode\n"
                         "        inputs: {pixels: $image, vae: $vae}\n      told:\n"
                         "        class_type: Krea2EditGroundedEncode\n"
                         "        inputs: {clip: $clip, prompt: $prompt, image: $image, image_b:")
    with pytest.raises(modelpkg.PackageError, match="follows no drawing"):
        modelpkg.load_package(copy)


def test_an_instruct_reads_one_image():
    with pytest.raises(ValueError, match="no '\\$second_image'"):
        modelpkg.Instruct(folder="loras", file="x.safetensors", max_pixels=1,
                          nodes={"a": {"class_type": "X", "inputs": {
                              "model": "$model", "image": "$image", "b": "$second_image"}}})


# --- The elements ----------------------------------------------------------------------

def test_the_place_and_the_character_go_in_as_one_control(world):  # noqa: F811
    _, cfg, source = world
    _cafe_and_lia(cfg, source)
    lia = elements_mod.find(cfg.data_dir, "Lia")
    cafe = elements_mod.find(cfg.data_dir, "Cafe")
    controls, why = elements_server._choose_controls([(lia, None), (cafe, None)], _krea2(),
                                                     (1792, 1024), None)
    assert why == {(lia.id, None): "by its image", (cafe.id, None): "by its image"}
    assert len(controls) == 1 and controls[0]["kind"] == "character_in_place"
    place = gen_mod.load_generation(cfg.generations_dir, controls[0]["generation_id"])
    person = gen_mod.load_generation(cfg.generations_dir, controls[0]["second_generation_id"])
    # Both whole: the place is cropped by the render, the portrait fitted by the node.
    assert (place.width, place.height) == (1600, 900)
    assert (person.width, person.height) == (source.width, source.height)
    # Only the pictures in use were made: no padded copy of the portrait.
    made = [g for g in (gen_mod.load_generation(cfg.generations_dir, f.stem)
                        for f in Path(cfg.generations_dir).glob("*.json"))
            if g is not None and g.operation == elements_server.CAST_REF]
    assert len(made) == 2


def test_the_style_gives_way_to_the_character_and_the_place_on_krea2(world):  # noqa: F811
    _, cfg, source = world
    _cafe_and_lia(cfg, source)
    elements_server.elements("add", name="Ink", kind="style", traits="ink lines",
                             generation_id=_picture(cfg, "20260101-000002-inkk", (768, 768)))
    wanted = [(elements_mod.find(cfg.data_dir, n), None) for n in ("Ink", "Lia", "Cafe")]
    controls, why = elements_server._choose_controls(wanted, _krea2(), (1792, 1024), None)
    assert [c["kind"] for c in controls] == ["character_in_place"]
    assert why[(wanted[0][0].id, None)] == (
        "by its words (krea2 cannot add it to the character and the place)")


def test_a_place_of_the_other_shape_leaves_the_character_alone(world):  # noqa: F811
    _, cfg, source = world
    _cafe_and_lia(cfg, source)
    lia = elements_mod.find(cfg.data_dir, "Lia")
    cafe = elements_mod.find(cfg.data_dir, "Cafe")
    controls, why = elements_server._choose_controls([(lia, None), (cafe, None)], _krea2(),
                                                     (1024, 1792), None)
    assert [c["kind"] for c in controls] == ["character"]
    assert "second_generation_id" not in controls[0]
    assert why[(cafe.id, None)].startswith("by its words (its image is not the scene's shape")


def test_a_missing_identity_file_leaves_both_to_their_words(world):  # noqa: F811
    _, cfg, source = world
    _cafe_and_lia(cfg, source)
    lia = elements_mod.find(cfg.data_dir, "Lia")
    cafe = elements_mod.find(cfg.data_dir, "Cafe")
    controls, why = elements_server._choose_controls([(lia, None), (cafe, None)], _krea2(),
                                                     (1792, 1024), set())
    assert controls == []
    assert why[(cafe.id, None)] == "by its words (the character_in_place control is not installed)"


# --- The render ------------------------------------------------------------------------

def _krea2_world(fake, monkeypatch) -> None:
    pkg = _krea2()
    fake.files += [f for _, f in pkg.controls["character_in_place"].files()]
    fake.files += ["krea2_turbo_fp8_scaled.safetensors", "krea2_turbo_nvfp4.safetensors"]


@pytest.mark.asyncio
async def test_render_uploads_the_place_cropped_and_the_person_whole(world, monkeypatch):  # noqa: F811
    fake, cfg, source = world
    _krea2_world(fake, monkeypatch)
    place = _picture(cfg, "20260101-000001-cafe", (1600, 900))
    pkg = server.packages()["krea2"]
    size, follow = await server._follow_all(server._client(), pkg, [control.parse(
        {"generation_id": place, "kind": "character_in_place", "second_generation_id": source.id},
        pkg.controls)], "wide")
    assert size == "wide"
    assert [img.size for img in fake.uploaded] == [(1792, 1024), (source.width, source.height)]
    record = follow["record"]["control"]
    assert record["second_generation_id"] == source.id
    gen = gen_mod.Generation(id="20260101-000009-done", model="krea2", status="done",
                             prompt_id="x", prompt="p", seed=1, size="wide", width=1792,
                             height=1024, images=[], control=record)
    assert server._made_from(gen, source.id) and server._made_from(gen, place)


@pytest.mark.asyncio
async def test_a_drawing_is_refused_as_the_second_image(world, monkeypatch):  # noqa: F811
    fake, cfg, source = world
    _krea2_world(fake, monkeypatch)
    place = _picture(cfg, "20260101-000001-cafe", (1600, 900))
    source.operation = server.SKETCH
    gen_mod.save_generation(cfg.generations_dir, source)
    pkg = server.packages()["krea2"]
    with pytest.raises(server.RenderInputError, match="second image is a drawing"):
        await server._follow_all(server._client(), pkg, [control.parse(
            {"generation_id": place, "kind": "character_in_place",
             "second_generation_id": source.id}, pkg.controls)], "wide")
    assert fake.uploaded == []


@pytest.mark.asyncio
async def test_an_older_node_without_the_second_input_is_refused(world, monkeypatch):  # noqa: F811
    fake, cfg, source = world
    _krea2_world(fake, monkeypatch)
    place = _picture(cfg, "20260101-000001-cafe", (1600, 900))
    old = {"Krea2EditModelPatch": {"input": {"required": {"model": [], "source_latent": []},
                                             "optional": {"source_image": []}}},
           "Krea2EditGroundedEncode": {"input": {"required": {"clip": []},
                                                 "optional": {"image": [], "image_b": []}}}}
    inner = fake.__call__

    def answer(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/object_info":
            return httpx.Response(200, json=old)
        return inner(request)
    monkeypatch.setattr(server, "_client", lambda: server.ComfyClient(
        "http://comfy.test", transport=httpx.MockTransport(answer)))
    pkg = server.packages()["krea2"]
    with pytest.raises(server.RenderInputError, match="source_image_b"):
        await server._follow_all(server._client(), pkg, [control.parse(
            {"generation_id": place, "kind": "character_in_place",
             "second_generation_id": source.id}, pkg.controls)], "wide")


def test_the_guide_says_how_to_pass_the_second_image():
    lines = "\n".join(server._control_lines(_krea2()))
    assert "`character_in_place`" in lines and "second_generation_id" in lines
    assert json.dumps(lines)  # plain text
