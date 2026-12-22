"""Following an earlier image: the package declares a control, `render` puts its nodes
on the model wire for the one render that asks and records what it followed."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import yaml

from arthouse import server
from arthouse.modelpkg import PackageError, load_package
from arthouse.render import control, edit
from arthouse.render import generate as gen_mod
from tests.test_edit import MODELS, _summary, world  # noqa: F401  (a fixture)

ONLY_PACKAGE = "anima"
FILE = "anima-lllite-any-test-like-v2.safetensors"


def _by_type(graph: dict) -> dict:
    return {node["class_type"]: node for node in graph.values()}


def test_the_nodes_go_on_the_model_wire_over_a_lora():
    pkg = load_package(MODELS / "anima")
    graph, _ = gen_mod.build_graph(pkg, prompt="p", seed=1,
                                   params={"loras": [{"name": "a.safetensors"}]})
    before = dict(graph)
    control.apply(graph, pkg.controls["lines"], "arthouse-x.png", 0.7)
    nodes = _by_type(graph)
    applied = graph[nodes["KSampler"]["inputs"]["model"][0]]
    assert applied["class_type"] == "AnimaLLLiteApply"
    assert applied["inputs"]["strength"] == 0.7
    assert graph[applied["inputs"]["model"][0]]["class_type"] == "LoraLoaderModelOnly"
    assert graph[applied["inputs"]["model_patch"][0]]["inputs"] == {"name": FILE}
    edges = graph[applied["inputs"]["image"][0]]
    assert edges["class_type"] == "Canny"
    assert graph[edges["inputs"]["image"][0]]["inputs"] == {"image": "arthouse-x.png"}
    assert all(graph[key] == node for key, node in before.items() if key != "7")


def test_without_a_control_nothing_is_asked_of_the_package():
    assert control.parse(None, {}) is None
    with pytest.raises(ValueError, match="no controls"):
        control.parse({"generation_id": "x"}, {})


@pytest.mark.parametrize("value, message", [
    ("x", "an object"),
    ({"generation_id": "x", "image": "y"}, "unknown field"),
    ({"generation_id": "x", "kind": "nope"}, "unknown kind 'nope'. This model has: lines, depth, pose"),
    ({"kind": "lines"}, "names the image"),
    ({"generation_id": "x", "strength": 0}, "strength"),
    ({"generation_id": "x", "strength": True}, "strength"),
])
def test_a_bad_control_is_refused(value, message):
    kinds = load_package(MODELS / "anima").controls
    with pytest.raises(ValueError, match=message):
        control.parse(value, kinds)


def test_the_first_kind_and_its_strength_are_the_defaults():
    kinds = load_package(MODELS / "anima").controls
    asked = control.parse({"generation_id": "x"}, kinds)
    assert asked == {"kind": None, "generation_id": "x", "strength": None}
    assert control.settle(asked, kinds, drawing=False) == {
        "kind": "lines", "generation_id": "x", "strength": 0.5}
    assert control.settle(asked, kinds, drawing=True)["strength"] == 1.0


def _copy(tmp_path, change) -> Path:
    root = tmp_path / "anima"
    shutil.copytree(MODELS / "anima", root)
    manifest = yaml.safe_load((root / "model.yaml").read_text(encoding="utf-8"))
    change(manifest["controls"]["lines"])
    (root / "model.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    return root


@pytest.mark.parametrize("change, message", [
    (lambda c: c["nodes"]["apply"]["inputs"].update(model="$modle"), "unknown value"),
    (lambda c: c["nodes"]["apply"]["inputs"].update(model=["7", 0]), "a link is"),
    (lambda c: c["nodes"]["apply"]["inputs"].pop("model"), "never uses \\$model"),
    (lambda c: c["nodes"]["edges"].pop("class_type"), "class_type"),
    (lambda c: c.update(folder="../x"), "folder"),
    (lambda c: c.update(into={"class_type": "Nope", "input": "model"}), "control 'lines'"),
])
def test_a_control_that_cannot_be_placed_fails_at_load(tmp_path, change, message):
    with pytest.raises(PackageError, match=message):
        load_package(_copy(tmp_path, change))


def test_krea2_depth_encodes_the_map_with_the_vae_and_the_latent_of_the_workflow():
    pkg = load_package(MODELS / "krea2")
    spec = pkg.controls["depth"]
    assert spec.drawing_strength is None
    assert spec.files() == [("loras", "depth-control-lora.safetensors"),
                            ("geometry_estimation", "depth_anything_3_small.safetensors")]
    graph, _ = gen_mod.build_graph(pkg, prompt="p", seed=1,
                                   params={"loras": [{"name": "a.safetensors"}]})
    control.apply(graph, spec, "arthouse-x.png", 0.6,
                  operation=pkg.operation(gen_mod.OPERATION))
    nodes = _by_type(graph)
    applied = graph[nodes["KSampler"]["inputs"]["model"][0]]
    assert applied["class_type"] == "Krea2ControlApply"
    loader = graph[applied["inputs"]["model"][0]]
    assert loader["inputs"]["lora_name"] == "depth-control-lora.safetensors"
    assert loader["inputs"]["strength"] == 0.6
    assert graph[loader["inputs"]["model"][0]]["class_type"] == "LoraLoaderModelOnly"
    encode = graph[applied["inputs"]["control_latent"][0]]
    assert graph[encode["inputs"]["vae"][0]]["class_type"] == "VAELoader"
    assert encode["inputs"]["latent"] == nodes["KSampler"]["inputs"]["latent_image"]
    assert graph[encode["inputs"]["control_image"][0]]["class_type"] == "DA3Render"


def test_krea2_pose_goes_in_through_the_prompt_as_well_as_the_model():
    pkg = load_package(MODELS / "krea2")
    spec = pkg.controls["pose"]
    graph, _ = gen_mod.build_graph(pkg, prompt="a knight", seed=1,
                                   params={"loras": [{"name": "a.safetensors"}]})
    control.apply(graph, spec, "arthouse-x.png", 1.0, operation=pkg.operation(gen_mod.OPERATION))
    nodes = _by_type(graph)
    sampler = nodes["KSampler"]["inputs"]
    lora = graph[sampler["model"][0]]
    assert lora["inputs"]["lora_name"] == "krea2_turbo_openpose_controlnet.safetensors"
    patch = graph[lora["inputs"]["model"][0]]
    assert patch["class_type"] == "Krea2OstrisEditModelPatch" and patch["inputs"]["kv_cache"] is True
    assert graph[patch["inputs"]["model"][0]]["inputs"]["lora_name"] == "a.safetensors"
    reference = graph[sampler["positive"][0]]
    assert reference["class_type"] == "FluxKontextMultiReferenceLatentMethod"
    assert nodes["ConditioningZeroOut"]["inputs"]["conditioning"] == sampler["positive"]
    encode = nodes["TextEncodeKrea2OstrisEdit"]["inputs"]
    assert encode["prompt"] == "a knight"
    assert graph[encode["clip"][0]]["class_type"] == "CLIPLoader"
    assert graph[encode["vae"][0]]["class_type"] == "VAELoader"
    assert graph[encode["image1"][0]]["class_type"] == "SDPoseDrawKeypoints"
    assert nodes["SDPoseKeypointExtractor"]["inputs"]["image"][0] in graph


@pytest.mark.parametrize("change, message", [
    (lambda c: c["also"][0].update(node="nope"), "'also' names a node"),
    (lambda c: c["also"][0]["into"].update(class_type="Nope"), "control 'pose'"),
])
def test_a_wire_replaced_along_with_the_model_has_to_exist(tmp_path, change, message):
    root = tmp_path / "krea2"
    shutil.copytree(MODELS / "krea2", root)
    manifest = yaml.safe_load((root / "model.yaml").read_text(encoding="utf-8"))
    change(manifest["controls"]["pose"])
    (root / "model.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    with pytest.raises(PackageError, match=message):
        load_package(root)


def test_a_control_that_reads_the_vae_needs_the_workflow_to_have_one(tmp_path):
    root = tmp_path / "krea2"
    shutil.copytree(MODELS / "krea2", root)
    manifest = yaml.safe_load((root / "model.yaml").read_text(encoding="utf-8"))
    manifest["operations"]["generate"]["anchors"] = {"vae": {"class_type": "Nope", "input": "vae"}}
    (root / "model.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    with pytest.raises(PackageError, match="Nope"):
        load_package(root)


@pytest.mark.asyncio
async def test_the_guide_says_how_to_follow_an_image():
    guide = await server.get_guide()
    assert "## Following an earlier image" in guide and "- `lines`:" in guide


@pytest.mark.asyncio
async def test_render_follows_an_image_and_records_it(world, monkeypatch):  # noqa: F811
    fake, _, source = world
    result = await server.render("1boy, armor", control={"generation_id": source.id})
    summary = _summary(result)
    assert summary["status"] == "done"
    assert summary["control"] == {"kind": "lines", "generation_id": source.id, "strength": 0.5}
    assert summary["size"] == "portrait" and "source_generation_id" not in summary
    assert fake.uploaded[0].size == (896, 1152)
    nodes = _by_type(fake.submitted[0])
    assert "AnimaLLLiteApply" in nodes and nodes["KSampler"]["inputs"]["denoise"] == 1
    assert nodes["LoadImage"]["inputs"]["image"].startswith(f"arthouse-{source.id}-")


@pytest.mark.asyncio
async def test_the_image_is_cropped_to_the_size_asked_for(world):  # noqa: F811
    fake, _, source = world
    summary = _summary(await server.render("p", size="landscape",
                                           control={"generation_id": source.id}))
    assert (summary["width"], summary["height"]) == (1152, 896)
    assert fake.uploaded[0].size == (1152, 896)


@pytest.mark.asyncio
async def test_a_missing_file_is_said_before_anything_is_sent(world, monkeypatch):  # noqa: F811
    fake, _, source = world
    monkeypatch.setattr(fake, "files", ["anima-turbo-v1.2b.safetensors"])
    summary = _summary(await server.render("p", control={"generation_id": source.id}))
    assert summary["status"] == "error" and FILE in summary["error"]
    assert not fake.uploaded and not fake.submitted


@pytest.mark.asyncio
async def test_an_image_that_does_not_exist_is_refused(world):  # noqa: F811
    summary = _summary(await server.render("p", control={"generation_id": "20260101-000000-ffff"}))
    assert summary["status"] == "error" and "no generation" in summary["error"]


def test_krea2_lines_reads_edges_as_a_picture_of_the_prompt():
    pkg = load_package(MODELS / "krea2")
    spec = pkg.controls["lines"]
    assert next(iter(pkg.controls)) == "depth"        # the default kind is as before
    assert (spec.drawing_strength, spec.thin_drawing) == (0.7, True)
    operation = pkg.operation(gen_mod.OPERATION)
    graph, _ = gen_mod.build_graph(pkg, prompt="a cottage", seed=1)
    control.apply(graph, spec, "arthouse-x.png", 1.0, operation=operation)
    nodes = _by_type(graph)
    sampler = nodes["KSampler"]["inputs"]
    assert graph[sampler["model"][0]]["inputs"]["lora_name"] == "krea2_lineart_edit_v1.safetensors"
    encode = nodes["TextEncodeKrea2OstrisEdit"]["inputs"]
    assert encode["prompt"] == "a cottage"
    assert graph[encode["image1"][0]]["class_type"] == "Canny"
    assert nodes["ConditioningZeroOut"]["inputs"]["conditioning"] == sampler["positive"]

    graph, _ = gen_mod.build_graph(pkg, prompt="a cottage", seed=1)
    control.apply(graph, spec, "arthouse-x.png", 0.7, drawing=True, operation=operation)
    nodes = _by_type(graph)
    assert "Canny" not in nodes
    assert graph[nodes["TextEncodeKrea2OstrisEdit"]["inputs"]["image1"][0]]["class_type"] == "LoadImage"


@pytest.mark.parametrize("pen", [3, 9, 31])
def test_a_drawing_is_made_thin_whatever_the_pen(tmp_path, pen):
    import io

    from PIL import Image, ImageDraw
    sheet = Image.new("RGB", (400, 300), "white")
    ImageDraw.Draw(sheet).line([(40, 150), (360, 150)], fill="black", width=pen)
    sheet.save(tmp_path / "d.png")
    as_drawn = Image.open(io.BytesIO(control.drawn(str(tmp_path / "d.png"), (400, 300)))).convert("L")
    thin = Image.open(io.BytesIO(control.drawn(str(tmp_path / "d.png"), (400, 300), True))).convert("L")
    column = lambda image: sum(image.getpixel((200, y)) > 127 for y in range(300))
    assert column(as_drawn) == pen and column(thin) == control.THIN_LINE
    row = [thin.getpixel((x, 150)) > 127 for x in range(400)]
    assert all(row[60:340]) and not any(row[:20]) and not any(row[380:])   # still one line


def test_a_drawing_goes_in_without_the_edge_detector():
    pkg = load_package(MODELS / "anima")
    graph, _ = gen_mod.build_graph(pkg, prompt="p", seed=1)
    control.apply(graph, pkg.controls["lines"], "arthouse-x.png", 0.5, drawing=True)
    nodes = _by_type(graph)
    assert "Canny" not in nodes
    applied = graph[nodes["KSampler"]["inputs"]["model"][0]]
    assert applied["class_type"] == "AnimaLLLiteApply"
    assert graph[applied["inputs"]["image"][0]]["class_type"] == "LoadImage"


@pytest.mark.parametrize("extract", ["nope", "apply"])
def test_extract_names_a_node_that_can_be_left_out(tmp_path, extract):
    with pytest.raises(PackageError, match="extract"):
        load_package(_copy(tmp_path, lambda c: c.update(extract=extract)))


STROKES = "5:100,100 400,600 600,300"


@pytest.mark.asyncio
async def test_the_user_draws_and_render_follows_the_drawing(world):  # noqa: F811
    fake, cfg, _ = world
    opened = json.loads((await server.sketch(size="landscape")).content[0].text)
    sheet = opened["mcp-canvas"]
    assert opened["status"] == "waiting" and (sheet["width"], sheet["height"]) == (1024, 796)
    assert sheet["mode"] == "sketch" and sheet["saveTool"]["name"] == "save_sketch"
    sketch_id = opened["sketch_id"]

    early = _summary(await server.render("p", control={"generation_id": sketch_id}))
    assert "has not been saved yet" in early["error"]

    saved = json.loads(server.save_sketch(sketch_id, STROKES))
    assert (saved["width"], saved["height"]) == (1152, 896)
    stored = _summary(await server.get_generation(sketch_id))
    assert stored["operation"] == "sketch" and stored["status"] == "done"
    from PIL import Image
    with Image.open(stored["image_path"]) as img:      # dark lines on white, as drawn
        assert img.size == (1152, 896) and img.getpixel((5, 5)) == (255, 255, 255)
        assert img.getpixel((112, 112))[0] < 50

    summary = _summary(await server.render("1girl", control={"generation_id": sketch_id}))
    assert summary["status"] == "done" and summary["size"] == "landscape"
    assert "Canny" not in _by_type(fake.submitted[0])
    assert summary["control"]["strength"] == 1.0        # a drawing's own default
    sent = fake.uploaded[0]                             # white lines on black for the model
    assert sent.size == (1152, 896) and sent.getpixel((5, 5)) == (0, 0, 0)

    refused = _summary(await server.edit(sketch_id, "redraw"))
    assert "this is a drawing" in refused["error"]

    # The page reads the drawing back when the chat shows it again, and a sheet the
    # user cleared is no drawing any more.
    assert sheet["strokesResource"] == f"arthouse://strokes/{sketch_id}"
    assert server.saved_strokes(sketch_id) == STROKES
    assert "empty now" in json.loads(server.save_sketch(sketch_id, ""))["message"]
    assert server.saved_strokes(sketch_id) == ""
    assert not Path(stored["image_path"]).exists()
    gone = _summary(await server.render("p", control={"generation_id": sketch_id}))
    assert "has not been saved yet" in gone["error"]


@pytest.mark.asyncio
async def test_a_sheet_arthouse_did_not_open_is_not_saved(world):  # noqa: F811
    _, _, source = world
    assert "no longer open" in json.loads(server.save_sketch(source.id, STROKES))["error"]
    assert "a mark is not" in json.loads(server.save_sketch(
        json.loads((await server.sketch()).content[0].text)["sketch_id"], "scribble"))["error"]
    assert (await server.sketch(size="huge")).is_error


def test_depth_reads_the_picture_with_its_own_model():
    pkg = load_package(MODELS / "anima")
    spec = pkg.controls["depth"]
    assert spec.files() == [("model_patches", "anima-lllite-depth-1.safetensors"),
                            ("geometry_estimation", "depth_anything_3_small.safetensors")]
    graph, _ = gen_mod.build_graph(pkg, prompt="p", seed=1)
    control.apply(graph, spec, "arthouse-x.png", 0.7)
    nodes = _by_type(graph)
    applied = graph[nodes["KSampler"]["inputs"]["model"][0]]
    assert graph[applied["inputs"]["image"][0]]["class_type"] == "DA3Render"
    assert nodes["LoadDA3Model"]["inputs"]["model_name"] == "depth_anything_3_small.safetensors"
    assert graph[nodes["DA3Inference"]["inputs"]["image"][0]]["class_type"] == "LoadImage"


def test_anima_pose_hands_the_picture_itself_to_the_adapter():
    pkg = load_package(MODELS / "anima")
    spec = pkg.controls["pose"]
    assert spec.files() == [("loras", "anima-role-ref-kv-v3.1.safetensors")]
    graph, _ = gen_mod.build_graph(pkg, prompt="p", seed=1)
    control.apply(graph, spec, "arthouse-x.png", 1.0, operation=pkg.operation(gen_mod.OPERATION))
    nodes = _by_type(graph)
    applied = graph[nodes["KSampler"]["inputs"]["model"][0]]
    assert applied["class_type"] == "AnimaRoleRefKVApply"
    assert graph[applied["inputs"]["pose_image"][0]]["inputs"] == {"image": "arthouse-x.png"}
    assert graph[applied["inputs"]["vae"][0]]["class_type"] == "VAELoader"
    assert "image" not in applied["inputs"]


def test_a_drawing_is_followed_by_lines_only():
    kinds = load_package(MODELS / "anima").controls
    asked = control.parse({"generation_id": "x", "kind": "depth"}, kinds)
    with pytest.raises(ValueError, match="'depth' does not follow a drawing; use lines"):
        control.settle(asked, kinds, drawing=True)


@pytest.mark.asyncio
async def test_depth_needs_both_of_its_files(world, monkeypatch):  # noqa: F811
    fake, _, source = world
    summary = _summary(await server.render("p", control={"generation_id": source.id, "kind": "depth"}))
    assert summary["status"] == "error" and "anima-lllite-depth-1.safetensors" in summary["error"]
    monkeypatch.setattr(fake, "files", fake.files + ["anima-lllite-depth-1.safetensors"])
    summary = _summary(await server.render("p", control={"generation_id": source.id, "kind": "depth"}))
    assert "depth_anything_3_small.safetensors" in summary["error"] and not fake.submitted
    monkeypatch.setattr(fake, "files", fake.files + ["depth_anything_3_small.safetensors"])
    summary = _summary(await server.render("p", control={"generation_id": source.id, "kind": "depth"}))
    assert summary["status"] == "done" and summary["control"]["strength"] == 0.7


def test_a_control_without_a_dial_takes_no_strength():
    kinds = load_package(MODELS / "krea2").controls
    plain = control.parse({"generation_id": "x", "kind": "style"}, kinds)
    assert control.settle(plain, kinds, drawing=False)["strength"] is None
    forced = control.parse({"generation_id": "x", "kind": "style", "strength": 0.5}, kinds)
    with pytest.raises(ValueError, match="'style' takes no strength"):
        control.settle(forced, kinds, drawing=False)
    guide = "\n".join(server._control_lines(load_package(MODELS / "krea2")))
    assert "- `style`:" in guide and "It takes no `strength`." in guide
    anima = "\n".join(server._control_lines(load_package(MODELS / "anima")))
    character = next(line for line in anima.splitlines() if line.startswith("- `character`"))
    assert "Strength defaults to 1." in character


@pytest.mark.parametrize("package, kind, node, wire", [
    ("anima", "character", "AnimaRoleRefKVApply", "image"),
    ("anima", "style", "SnapRef", "image"),
    ("krea2", "character", "Krea2EditModelPatch", "source_image"),
    ("krea2", "style", "TextEncodeKrea2OstrisEdit", "image1"),
])
def test_a_reference_reads_the_picture_itself(package, kind, node, wire):
    pkg = load_package(MODELS / package)
    spec = pkg.controls[kind]
    assert spec.drawing_strength is None and spec.extract is None
    assert next(iter(pkg.controls)) not in ("character", "style")
    graph, _ = gen_mod.build_graph(pkg, prompt="a fox", seed=1)
    asked = control.settle(control.parse({"generation_id": "x", "kind": kind}, pkg.controls),
                           pkg.controls, drawing=False)
    control.apply(graph, spec, "arthouse-x.png", asked["strength"],
                  operation=pkg.operation(gen_mod.OPERATION))
    reader = _by_type(graph)[node]
    assert graph[reader["inputs"][wire][0]]["inputs"] == {"image": "arthouse-x.png"}
    assert not any(isinstance(value, str) and value.startswith("$")
                   for each in graph.values() for value in each["inputs"].values())


def test_krea2_character_sets_the_reference_beside_the_new_picture():
    pkg = load_package(MODELS / "krea2")
    graph, _ = gen_mod.build_graph(pkg, prompt="the same woman on a beach", seed=1)
    control.apply(graph, pkg.controls["character"], "arthouse-x.png", None,
                  operation=pkg.operation(gen_mod.OPERATION))
    nodes = _by_type(graph)
    patch = nodes["Krea2EditModelPatch"]["inputs"]
    assert patch["ref_position"] == "beside (right of target)"
    assert graph[patch["target_latent"][0]]["class_type"] != "VAEEncode"
    sampler = nodes["KSampler"]["inputs"]
    told, untold = graph[sampler["positive"][0]], graph[sampler["negative"][0]]
    assert told["inputs"]["prompt"] == "the same woman on a beach" and untold["inputs"]["prompt"] == ""


def test_two_controls_go_on_the_model_wire_one_over_the_other():
    pkg = load_package(MODELS / "anima")
    assert ("lines", "depth") in pkg.control_pairs
    asked = control.parse_all([{"generation_id": "x", "kind": "lines"},
                               {"generation_id": "x", "kind": "depth", "strength": 0.5}],
                              pkg.controls)
    control.check_pair(asked, pkg.control_pairs)
    graph, _ = gen_mod.build_graph(pkg, prompt="p", seed=1)
    for item in asked:
        item = control.settle(item, pkg.controls, drawing=False)
        control.apply(graph, pkg.controls[item["kind"]], "arthouse-x.png", item["strength"])
    outer = graph[_by_type(graph)["KSampler"]["inputs"]["model"][0]]
    inner = graph[outer["inputs"]["model"][0]]
    assert outer["class_type"] == inner["class_type"] == "AnimaLLLiteApply"
    assert (inner["inputs"]["strength"], outer["inputs"]["strength"]) == (0.5, 0.5)
    assert graph[outer["inputs"]["image"][0]]["class_type"] == "DA3Render"
    assert graph[inner["inputs"]["image"][0]]["class_type"] == "Canny"


@pytest.mark.parametrize("value, package, message", [
    ([{"generation_id": "x", "kind": "lines"}, {"generation_id": "x", "kind": "pose"}],
     "anima", "two at once only as: lines \\+ depth; depth \\+ pose"),
    ([{"generation_id": "x", "kind": "depth"}, {"generation_id": "x", "kind": "pose"}],
     "krea2", "one control at a time"),
    ([{"generation_id": "x", "kind": "lines"}, {"generation_id": "x"}], "anima", "each names its 'kind'"),
    ([{"generation_id": "x"}] * 3, "anima", "a list of two"),
    ([], "anima", "a list of two"),
])
def test_two_controls_that_do_not_go_together_are_refused(value, package, message):
    pkg = load_package(MODELS / package)
    with pytest.raises(ValueError, match=message):
        control.check_pair(control.parse_all(value, pkg.controls), pkg.control_pairs)


def test_a_pair_names_two_controls_that_can_share_a_graph(tmp_path):
    root = tmp_path / "krea2"
    shutil.copytree(MODELS / "krea2", root)
    manifest = yaml.safe_load((root / "model.yaml").read_text(encoding="utf-8"))
    for pair, message in (([["pose", "lines"]], "both replace the same wire"),
                          ([["depth", "nope"]], "two different controls"),
                          ([["depth", "depth"]], "two different controls")):
        manifest["control_pairs"] = pair
        (root / "model.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
        with pytest.raises(PackageError, match=message):
            load_package(root)


@pytest.mark.asyncio
async def test_render_follows_two_and_records_both(world):  # noqa: F811
    fake, _, source = world
    fake.files = [FILE, "anima-lllite-depth-1.safetensors", "depth_anything_3_small.safetensors",
                  "anima-turbo-v1.2b.safetensors"]
    both = [{"generation_id": source.id, "kind": "lines"}, {"generation_id": source.id, "kind": "depth"}]
    done = _summary(await server.render("1boy, armor", control=both))
    assert done["status"] == "done", done
    assert [item["kind"] for item in done["control"]] == ["lines", "depth"]
    assert (done["width"], done["height"]) == (896, 1152) and len(fake.uploaded) == 2
    types = [node["class_type"] for node in fake.submitted[-1].values()]
    assert types.count("AnimaLLLiteApply") == 2
    uploads = len(fake.uploaded)
    refused = _summary(await server.render("1boy", control=[both[0], {**both[1], "kind": "pose"}]))
    assert "two at once only as" in refused["error"] and len(fake.uploaded) == uploads
    guide = "\n".join(server._control_lines(load_package(MODELS / "anima")))
    assert "takes `lines` with `depth`; `depth` with `pose`" in guide
    assert "Two at once" not in "\n".join(server._control_lines(load_package(MODELS / "krea2")))


def _model_wire(graph: dict) -> list[dict]:
    """The nodes the model goes through, from the sampler back to the file."""
    sampler, = (n for n in graph.values() if n["class_type"] == "KSampler")
    wire, node = [], sampler
    while isinstance(node["inputs"].get("model"), list):
        node = graph[node["inputs"]["model"][0]]
        wire.append(node)
    return wire


@pytest.mark.parametrize("change", ["generate", "inpaint", "redraw", "instruct",
                                    *load_package(MODELS / "krea2").controls])
def test_krea2_runs_with_plain_attention_in_everything_it_does(change):
    """With ComfyUI's --use-sage-attention Krea 2 was black on an RTX 3070: the model's
    own attention is set once, under whatever a LoRA, an edit or a control adds."""
    pkg = load_package(MODELS / "krea2")
    operation = pkg.operation(gen_mod.OPERATION)
    graph, _ = gen_mod.build_graph(pkg, prompt="p", seed=1,
                                   params={"loras": [{"name": "a.safetensors"}]})
    if change == "instruct":
        edit.instruct(graph, operation, pkg.instruct(), "x.png", "do it", (1024, 1024))
    elif change in pkg.controls:
        spec = pkg.controls[change]
        control.apply(graph, spec, "x.png", spec.strength, operation=operation,
                      second_name="y.png" if control.second(spec) else None)
    elif change != "generate":
        edit.apply(graph, operation.anchors, change, "x.png", 0.5)
    *added, attention, loader = _model_wire(graph)
    assert loader["class_type"] == "UNETLoader"
    assert attention["class_type"] == "ModelAttentionBackend"
    assert attention["inputs"]["attention"] == "pytorch attention"
    assert any(n["inputs"].get("lora_name") == "a.safetensors" for n in added)
    assert all(n["class_type"] != "ModelAttentionBackend" for n in added)
