"""Operations on an earlier image: the package declares them, `edit` builds them on
the generate workflow and records what it did."""
from __future__ import annotations

import io
import json
import shutil
from pathlib import Path

import httpx
import pytest
from PIL import Image

from arthouse import canvas, server
from arthouse.modelpkg import PackageError, load_package
from arthouse.render import edit
from arthouse.render import generate as gen_mod
from arthouse.render.client import ComfyClient

MODELS = Path(__file__).parents[1] / "models"
ONLY_PACKAGE = "anima"


def _filled(model: str):
    pkg = load_package(MODELS / model)
    graph, _ = gen_mod.build_graph(pkg, prompt="p", seed=1)
    return pkg, graph, pkg.operation("generate").anchors


@pytest.mark.parametrize("model", ["anima", "krea2"])
def test_inpaint_changes_only_the_marked_area(model):
    _, graph, anchors = _filled(model)
    edit.apply(graph, anchors, "inpaint", "arthouse-x.png", 0.8)
    by_type = {node["class_type"]: node for node in graph.values()}
    sampler = by_type["KSampler"]["inputs"]
    assert sampler["denoise"] == 0.8
    assert graph[sampler["latent_image"][0]]["class_type"] == "SetLatentNoiseMask"
    assert graph[sampler["model"][0]]["class_type"] == "DifferentialDiffusion"
    assert by_type["LoadImage"]["inputs"]["image"] == "arthouse-x.png"
    assert by_type["VAEEncode"]["inputs"]["vae"] == by_type["VAEDecode"]["inputs"]["vae"]
    paste = graph[by_type["SaveImage"]["inputs"]["images"][0]]
    assert paste["class_type"] == "ImageCompositeMasked"
    assert graph[paste["inputs"]["source"][0]]["class_type"] == "VAEDecode"


@pytest.mark.parametrize("model", ["anima", "krea2"])
@pytest.mark.parametrize("kind", ["redraw", "upscale"])
def test_redraw_and_upscale_start_from_the_image(model, kind):
    _, graph, anchors = _filled(model)
    edit.apply(graph, anchors, kind, "arthouse-x.png", 0.4)
    by_type = {node["class_type"]: node for node in graph.values()}
    sampler = by_type["KSampler"]["inputs"]
    assert sampler["denoise"] == 0.4
    assert graph[sampler["latent_image"][0]]["class_type"] == "VAEEncode"
    assert graph[by_type["SaveImage"]["inputs"]["images"][0]]["class_type"] == "VAEDecode"
    assert "DifferentialDiffusion" not in by_type and "SetLatentNoiseMask" not in by_type


def test_a_lora_stays_under_the_inpaint_model_patch():
    pkg = load_package(MODELS / "anima")
    graph, _ = gen_mod.build_graph(pkg, prompt="p", seed=1,
                                   params={"loras": [{"name": "a.safetensors"}]})
    edit.apply(graph, pkg.operation("generate").anchors, "inpaint", "x.png", 1.0)
    by_type = {node["class_type"]: node for node in graph.values()}
    gradual = graph[by_type["KSampler"]["inputs"]["model"][0]]
    assert graph[gradual["inputs"]["model"][0]]["class_type"] == "LoraLoaderModelOnly"


@pytest.mark.parametrize("strength", [0, -0.1, 1.01, True])
def test_strength_out_of_range_is_refused(strength):
    with pytest.raises(ValueError):
        edit.check_strength(strength)


def test_upscale_size_is_a_multiple_of_16_and_stops_at_the_limit():
    assert edit.enlarged_size((896, 1152), 1.5, 2048) == (1344, 1728)
    assert edit.enlarged_size((1024, 1792), 1.5, 2048) == (1168, 2048)
    with pytest.raises(ValueError, match="stops at 2048"):
        edit.enlarged_size((2048, 2048), 1.5, 2048)


def _copy(tmp_path, change) -> Path:
    root = tmp_path / "pkg"
    shutil.copytree(MODELS / "anima", root)
    change(root)
    return root


def test_an_unknown_operation_fails_at_load(tmp_path):
    def change(root):
        text = (root / "model.yaml").read_text()
        (root / "model.yaml").write_text(text.replace("  redraw:\n", "  repaint:\n"))
    with pytest.raises(PackageError, match="repaint"):
        load_package(_copy(tmp_path, change))


def test_scale_belongs_to_upscale_only(tmp_path):
    def change(root):
        text = (root / "model.yaml").read_text()
        (root / "model.yaml").write_text(
            text.replace("  redraw:\n    strength: 0.6", "  redraw:\n    scale: 2"))
    with pytest.raises(PackageError, match="for upscale"):
        load_package(_copy(tmp_path, change))


def test_a_workflow_the_edits_cannot_be_built_on_fails_at_load(tmp_path):
    def change(root):
        graph = json.loads((root / "generate.json").read_text())
        graph["88"] = json.loads(json.dumps(graph["8"]))        # a second VAEDecode
        (root / "generate.json").write_text(json.dumps(graph))
    with pytest.raises(PackageError, match="anchors"):
        load_package(_copy(tmp_path, change))


def test_the_guide_lists_the_operations():
    lines = server._edit_lines(load_package(MODELS / "anima"))
    text = "\n".join(lines)
    assert "`inpaint`" in text and "`redraw`" in text and "up to 2048 px" in text
    assert "`expand`" in text and "30%" in text and "Up to 1.4 megapixels" in text


# ----- `edit` against a fake ComfyUI -------------------------------------------

def _png(size=(896, 1152)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, (200, 40, 90)).save(buffer, format="PNG")
    return buffer.getvalue()


class FakeComfy:
    def __init__(self):
        self.submitted, self.uploaded = [], []
        self.types = None
        self.files = ["anima-turbo-v1.2b.safetensors",
                      "anima-lllite-any-test-like-v2.safetensors"]

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/api/upload/image":
            body = request.read()
            start = body.index(b"\r\n\r\n", body.index(b'name="image"')) + 4
            self.uploaded.append(Image.open(io.BytesIO(body[start:])).copy())
            name = body.split(b'filename="')[1].split(b'"')[0].decode()
            return httpx.Response(200, json={"name": name, "subfolder": "", "type": "input"})
        if path == "/api/prompt":
            self.submitted.append(json.loads(request.content)["prompt"])
            return httpx.Response(200, json={"prompt_id": "pid-1", "node_errors": {}})
        if path == "/api/history/pid-1":
            return httpx.Response(200, json={"pid-1": {
                "status": {"status_str": "success", "completed": True},
                "outputs": {"9": {"images": [{"filename": "o.png", "subfolder": "", "type": "output"}]}}}})
        if path == "/api/view":
            return httpx.Response(200, content=_png())
        if path.startswith("/api/models/"):
            return httpx.Response(200, json=self.files)
        if path == "/api/object_info" and self.types is not None:
            return httpx.Response(200, json={name: {} for name in self.types})
        return httpx.Response(404)


@pytest.fixture
def world(monkeypatch, tmp_path):
    monkeypatch.setenv("ARTHOUSE_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(server, "_settings", None)
    monkeypatch.setattr(server, "_packages", None)
    fake = FakeComfy()
    monkeypatch.setattr(server, "_client", lambda: ComfyClient(
        "http://comfy.test", transport=httpx.MockTransport(fake)))
    cfg = server.settings()
    cfg.images_dir.mkdir(parents=True, exist_ok=True)
    image = cfg.images_dir / "src.png"
    image.write_bytes(_png())
    source = gen_mod.Generation(
        id="20260101-000000-abcd", model="anima", status="done", prompt_id="x",
        prompt="1girl, hat", negative_prompt="bad", seed=5, size="portrait", width=896,
        height=1152, params={"steps": 10, "loras": []}, images=[str(image)])
    gen_mod.save_generation(cfg.generations_dir, source)
    return fake, cfg, source


def _summary(result) -> dict:
    return json.loads(result[0])


def test_mark_area_opens_the_canvas_on_the_image(world):
    _, _, source = world
    result = server.mark_area(source.id)
    told = json.loads(result.content[0].text)
    assert told["status"] == "waiting" and told["generation_id"] == source.id
    # The language model reads the text: the picture is only in `_meta`, for the page.
    assert "image" not in told["mcp-canvas"]
    config = result.meta["mcp-canvas"]
    assert (config["mode"], config["width"], config["height"]) == ("mask", 796, 1024)
    assert config["image"]["mimeType"] == "image/jpeg" and config["image"]["data"]
    assert config["imageTool"] == {"name": "canvas_image", "arguments": {"generation_id": source.id}}
    assert config["saveTool"]["name"] == "save_mask"
    asked = config["saveTool"]["arguments"]
    sheet = asked["sheet_id"]
    assert asked == {"generation_id": source.id, "sheet_id": sheet}
    saved = json.loads(server.save_mask(strokes="60:100,100 200,200", **asked))
    assert config["strokesResource"] == f"arthouse://strokes/{sheet}"
    assert server.saved_strokes(sheet) == "60:100,100 200,200"
    assert server.saved_strokes("never-saved") == "" and server.saved_strokes("../x") == ""
    assert saved["painted_percent"] > 0 and "Area saved" in saved["message"]
    cleared = json.loads(server.save_mask(strokes="", **asked))   # the user cleared the sheet
    assert "No area is marked" in cleared["message"] and server.saved_strokes(sheet) == ""
    assert not canvas.mask_path(server.settings().data_dir, source.id).is_file()
    assert server.canvas_image(source.id)[1].data
    gone = server.canvas_image("nothing-here")
    assert gone.is_error and "no generation" in gone.content[0].text
    page = server.canvas_page()
    assert "http://" not in page and "https://" not in page and "ui/initialize" in page


@pytest.mark.asyncio
async def test_a_page_counts_on_itself_only_once_one_ran_in_that_chat(world, monkeypatch):
    """A chat that says it shows pages gets the canvas, and the text way too, until one
    of arthouse's pages asks arthouse for something in that same chat (here, the strokes
    the canvas reads). Another chat starts over; ARTHOUSE_PAGES=on trusts the chat."""
    from mcp import Client

    from tests.test_player import UI

    _, _, source = world
    fallback = "If the person says no page appeared"
    async with Client(server.mcp, extensions=[UI], mode="legacy") as client:
        first = json.loads((await client.call_tool(
            "mark_area", {"generation_id": source.id})).content[0].text)
        assert first["status"] == "waiting" and fallback in first["next"]
        await client.read_resource(server.canvas.RESOURCE_URI)  # its HTML proves nothing
        again = json.loads((await client.call_tool(
            "mark_area", {"generation_id": source.id})).content[0].text)
        assert fallback in again["next"]
        await client.read_resource(f"arthouse://strokes/{source.id}")
        again = json.loads((await client.call_tool(
            "mark_area", {"generation_id": source.id})).content[0].text)
        assert fallback not in again["next"]
    async with Client(server.mcp, extensions=[UI], mode="legacy") as other:
        told = json.loads((await other.call_tool(
            "mark_area", {"generation_id": source.id})).content[0].text)
        assert fallback in told["next"]
    monkeypatch.setenv("ARTHOUSE_PAGES", "on")
    async with Client(server.mcp, extensions=[UI], mode="legacy") as client:
        told = json.loads((await client.call_tool(
            "mark_area", {"generation_id": source.id})).content[0].text)
        assert fallback not in told["next"]


@pytest.mark.asyncio
async def test_inpaint_needs_a_marked_area_then_keeps_the_mask(world):
    fake, cfg, source = world
    missing = _summary(await server.edit(source.id, "inpaint", prompt="1girl, straw hat"))
    assert missing["status"] == "error" and "mark_area" in missing["error"]

    canvas.save_mask(cfg.data_dir, source.id, source.images[0], "60:100,100 200,200")
    done = _summary(await server.edit(source.id, "inpaint", prompt="1girl, straw hat"))
    assert done["status"] == "done" and done["operation"] == "inpaint"
    assert done["source_generation_id"] == source.id and done["strength"] == 1.0
    assert (done["width"], done["height"], done["size"]) == (896, 1152, "portrait")
    assert fake.uploaded[0].mode == "RGBA"
    stored = gen_mod.load_generation(cfg.generations_dir, done["generation_id"])
    assert Path(stored.mask).is_file() and stored.prompt == "1girl, straw hat"
    # The copy is the new image's record, not an area marked on the new image.
    assert not canvas.mask_path(cfg.data_dir, stored.id).is_file()
    # A second image made from the same marked area does not reuse the uploaded name.
    await server.edit(source.id, "inpaint")
    names = [node["inputs"]["image"] for graph in fake.submitted
             for node in graph.values() if node["class_type"] == "LoadImage"]
    assert len(set(names)) == 2


@pytest.mark.asyncio
async def test_the_assistant_is_told_where_the_area_is(world):
    _, cfg, source = world
    before = await server.get_generation(source.id)
    assert "marked_area" not in _summary(before)
    # The canvas is 796x1024: a dab near its right edge, a third of the way down.
    canvas.save_mask(cfg.data_dir, source.id, source.images[0], "80:700,200", "s1")
    told = await server.get_generation(source.id)
    area = _summary(told)["marked_area"]
    assert area["where"] == ["upper right of the image"] and area["regions"] == 1
    assert told[1].data != before[1].data                    # the preview has the outline
    done = _summary(await server.edit(source.id, "inpaint", prompt="1girl, bird"))
    assert done["area"]["where"] == ["upper right of the image"]


@pytest.mark.asyncio
async def test_a_used_area_is_gone_when_the_image_is_opened_again(world):
    fake, cfg, source = world

    def sheet():
        return server.mark_area(source.id).meta["mcp-canvas"]["saveTool"]["arguments"]["sheet_id"]
    first = sheet()
    canvas.save_mask(cfg.data_dir, source.id, source.images[0], "60:100,100", first)
    # An edit of a part found by name, or one that fails, does not use the painting.
    failed = _summary(await server.edit(source.id, "inpaint", prompt="x", strength=5))
    assert failed["status"] == "error" and sheet() == first
    lost = _summary(await server.edit(source.id, "inpaint", prompt="1girl, bird"))
    gen = gen_mod.load_generation(cfg.generations_dir, lost["generation_id"])
    gen.status = "failed"
    gen_mod.save_generation(cfg.generations_dir, gen)
    assert sheet() == first                                  # nothing came of it
    await server.edit(source.id, "inpaint", prompt="1girl, bird")     # the same area again
    assert len(fake.submitted) == 2
    assert sheet() != first
    gone = _summary(await server.edit(source.id, "inpaint", prompt="1girl, bird"))
    assert "no area is marked" in gone["error"]


UPSCALER = "2x-AnimeSharpV4_RCAN.safetensors"


def _upscaler_ready(fake):
    fake.files = [*fake.files, UPSCALER]
    fake.types = list(edit.UPSCALER_NODES)


KREA2_UPSCALER = "2xNomosUni_esrgan_multijpg.safetensors"


@pytest.mark.parametrize("model, file", [("anima", UPSCALER), ("krea2", KREA2_UPSCALER)])
def test_each_image_package_upscales_with_its_own_model(model, file):
    assert load_package(MODELS / model).edit("upscale").upscaler.files() == [
        ("upscale_models", file)]
    configs = sorted((MODELS / model).glob("comfyforge*.json"))
    assert configs
    for config in configs:                            # every variant installs it
        listed = json.loads(config.read_text())["models"]
        assert any(m["url"].endswith("/" + file) and m["category"] == "upscale_models"
                   for m in listed), config.name


def test_the_upscale_graph_enlarges_by_the_model_then_resizes():
    graph = edit.upscale_graph("in.png", UPSCALER, (1344, 1728))
    by_type = {node["class_type"]: node["inputs"] for node in graph.values()}
    assert by_type["UpscaleModelLoader"]["model_name"] == UPSCALER
    assert (by_type["ImageScale"]["width"], by_type["ImageScale"]["height"]) == (1344, 1728)
    resize = graph[by_type["SaveImage"]["images"][0]]
    assert resize["class_type"] == "ImageScale"
    assert graph[resize["inputs"]["image"][0]]["class_type"] == "ImageUpscaleWithModel"


def test_an_upscale_with_a_strength_redraws_what_the_model_enlarged():
    _, graph, anchors = _filled("anima")
    edit.apply(graph, anchors, "upscale", "in.png", 0.2, (UPSCALER, (1344, 1728)))
    by_type = {node["class_type"]: node for node in graph.values()}
    pixels = graph[by_type["VAEEncode"]["inputs"]["pixels"][0]]
    assert pixels["class_type"] == "ImageScale" and pixels["inputs"]["width"] == 1344
    assert by_type["KSampler"]["inputs"]["denoise"] == 0.2


def test_upscaler_belongs_to_upscale_only(tmp_path):
    def change(root):
        text = (root / "model.yaml").read_text()
        (root / "model.yaml").write_text(text.replace(
            "  redraw:\n    strength: 0.6",
            f"  redraw:\n    upscaler:\n      file: {UPSCALER}"))
    with pytest.raises(PackageError, match="for upscale"):
        load_package(_copy(tmp_path, change))


@pytest.mark.asyncio
async def test_upscale_keeps_the_picture_and_records_the_new_size(world):
    fake, cfg, source = world
    _upscaler_ready(fake)
    done = _summary(await server.edit(source.id, "upscale"))
    assert done["status"] == "done" and "strength" not in done
    assert (done["width"], done["height"], done["size"]) == (1344, 1728, "1344x1728")
    assert fake.uploaded[0].size == (896, 1152)       # the model enlarges it, not PIL
    types = [node["class_type"] for node in fake.submitted[0].values()]
    assert "KSampler" not in types and set(edit.UPSCALER_NODES) <= set(types)
    kept = gen_mod.load_generation(cfg.generations_dir, done["generation_id"])
    assert kept.prompt == "1girl, hat" and kept.negative_prompt == "bad"
    assert kept.params == source.params and kept.seed == source.seed
    assert kept.strength is None and kept.source_id == source.id
    refused = _summary(await server.edit(source.id, "upscale", seed=3))
    assert refused["status"] == "error" and "runs no sampler" in refused["error"]


@pytest.mark.asyncio
async def test_upscale_with_a_strength_also_redraws(world):
    fake, _, source = world
    _upscaler_ready(fake)
    done = _summary(await server.edit(source.id, "upscale", strength=0.3))
    assert done["status"] == "done" and done["strength"] == 0.3
    assert (done["width"], done["height"]) == (1344, 1728)
    assert fake.uploaded[0].size == (896, 1152)
    graph = fake.submitted[0]
    assert graph["4"]["inputs"]["text"] == "1girl, hat" and graph["5"]["inputs"]["text"] == "bad"
    assert graph["7"]["inputs"]["denoise"] == 0.3 and graph["7"]["inputs"]["steps"] == 10
    assert any(node["class_type"] == "ImageUpscaleWithModel" for node in graph.values())


@pytest.mark.asyncio
async def test_upscale_says_what_this_comfyui_lacks(world, monkeypatch):
    fake, _, source = world
    fake.types = list(edit.UPSCALER_NODES)
    for strength in (None, 0.3):
        told = _summary(await server.edit(source.id, "upscale", strength=strength))
        assert told["status"] == "error" and f"needs the file {UPSCALER}" in told["error"]
        assert "cannot install here" in told["error"] and "install_package(" not in told["error"]
    monkeypatch.setattr(server, "_install_unavailable", lambda: None)
    told = _summary(await server.edit(source.id, "upscale"))
    assert 'install_package(package="anima")' in told["error"]
    fake.files, fake.types = [*fake.files, UPSCALER], ["UpscaleModelLoader"]
    told = _summary(await server.edit(source.id, "upscale"))
    assert "ImageUpscaleWithModel" in told["error"] and "update it" in told["error"]
    assert fake.submitted == []


@pytest.mark.asyncio
async def test_a_package_with_no_upscale_model_resizes_and_redraws(world, monkeypatch, tmp_path):
    fake, _, source = world

    def change(root):
        text = (root / "model.yaml").read_text()
        (root / "model.yaml").write_text(text.replace(
            f"    upscaler:\n      folder: upscale_models\n      file: {UPSCALER}\n", ""))
    pkg = load_package(_copy(tmp_path, change))
    assert pkg.edit("upscale").upscaler is None
    monkeypatch.setattr(server, "_packages", {**server.packages(), "anima": pkg})
    done = _summary(await server.edit(source.id, "upscale"))
    assert done["status"] == "done", done
    assert done["strength"] == 0.2
    assert fake.uploaded[0].size == (1344, 1728)      # already enlarged when it is sent
    types = [node["class_type"] for node in fake.submitted[0].values()]
    assert "KSampler" in types and "ImageUpscaleWithModel" not in types


@pytest.mark.asyncio
@pytest.mark.parametrize("model, file", [("anima", UPSCALER), ("krea2", KREA2_UPSCALER)])
async def test_the_guide_says_upscale_keeps_the_picture(world, monkeypatch, model, file):
    monkeypatch.setattr(server, "_packages", {model: load_package(MODELS / model)})
    guide = await server.get_guide(package=model)
    line = next(l for l in guide.splitlines() if l.startswith("- `upscale`:"))
    assert file in line and "leave `strength`" in line


@pytest.mark.asyncio
async def test_redraw_takes_a_strength_and_refuses_a_bad_one(world):
    fake, _, source = world
    done = _summary(await server.edit(source.id, "redraw", strength=0.45, seed=9))
    assert done["strength"] == 0.45 and done["seed"] == 9
    assert fake.submitted[0]["7"]["inputs"]["denoise"] == 0.45
    bad = _summary(await server.edit(source.id, "redraw", strength=1.5))
    assert bad["status"] == "error"
    unknown = _summary(await server.edit(source.id, "outpaint"))
    assert unknown["status"] == "error" and "it can: inpaint, redraw, upscale" in unknown["error"]


def test_expand_adds_a_part_of_each_side_asked_on_the_grid():
    assert edit.expansion((1024, 1024), ["right"]) == (0, 0, 304, 0)
    assert edit.expansion((896, 1152), ["left", "top"]) == (272, 352, 0, 0)
    for bad in ([], None, "right", ["up"]):
        with pytest.raises(ValueError):
            edit.expansion((1024, 1024), bad)
    with pytest.raises(ValueError, match="multiples of 16"):
        edit.expansion((1000, 1024), ["right"])


def test_the_expanded_image_keeps_the_picture_and_marks_all_the_new_area(tmp_path):
    source = tmp_path / "old.png"
    old = Image.new("RGB", (320, 256), (10, 200, 30))
    old.putpixel((319, 100), (250, 0, 0))
    old.save(source)
    made = Image.open(io.BytesIO(edit.expanded(str(source), (0, 80, 96, 0))))
    assert made.size == (416, 336) and made.mode == "RGBA"
    # The old picture is where it was, to the pixel. Its edge fills the new area
    # blurred: the colours, and no shape for the model to continue.
    assert made.convert("RGB").crop((0, 80, 320, 336)).tobytes() == old.tobytes()
    red, green, _ = made.getpixel((400, 180))[:3]
    assert green > red > 10
    alpha = made.getchannel("A")
    # Transparent is repainted: all of the new area, to its last pixel...
    assert alpha.crop((320, 0, 416, 336)).getextrema() == (0, 0)
    assert alpha.crop((0, 0, 416, 80)).getextrema() == (0, 0)
    # ...fading inside the old picture, which past the band is kept whole.
    assert 0 < alpha.getpixel((319, 200)) < alpha.getpixel((290, 200)) < 255
    assert 0 < alpha.getpixel((100, 80)) < alpha.getpixel((100, 110)) < 255
    assert alpha.crop((0, 80 + 64, 320 - 64, 336)).getextrema() == (255, 255)


@pytest.mark.asyncio
async def test_expand_paints_the_new_side_at_the_strength_the_package_gives(world):
    fake, _, source = world
    done = _summary(await server.edit(source.id, "expand", sides=["right"], prompt="1girl, room"))
    assert done["status"] == "done" and done["operation"] == "expand"
    assert done["sides"] == ["right"] and done["source_generation_id"] == source.id
    assert (done["width"], done["height"], done["size"]) == (1168, 1152, "1168x1152")
    assert fake.uploaded[0].size == (1168, 1152) and fake.uploaded[0].mode == "RGBA"
    graph = fake.submitted[0]
    assert graph["7"]["inputs"]["denoise"] == 0.8 and graph["4"]["inputs"]["text"] == "1girl, room"
    kinds = {node["class_type"] for node in graph.values()}
    assert {"SetLatentNoiseMask", "DifferentialDiffusion", "ImageCompositeMasked"} <= kinds


@pytest.mark.asyncio
async def test_expand_refuses_what_it_cannot_do(world):
    _, _, source = world
    for call, said in (
            ({"sides": ["right"], "strength": 0.5}, "no strength"),
            ({}, "'sides' says where"),
            ({"sides": ["left", "right"]}, "fewer sides")):
        refused = _summary(await server.edit(source.id, "expand", **call))
        assert refused["status"] == "error" and said in refused["error"], refused
    other = _summary(await server.edit(source.id, "redraw", sides=["right"]))
    assert other["status"] == "error" and "'sides' is for" in other["error"]


@pytest.mark.asyncio
async def test_each_edit_says_how_the_image_was_made(world):
    fake, cfg, source = world
    _upscaler_ready(fake)

    async def made(generation_id: str, operation: str, **kw) -> tuple[str | None, str]:
        done = _summary(await server.edit(generation_id, operation, **kw))
        gen = gen_mod.load_generation(cfg.generations_dir, done["generation_id"])
        return gen.technique, gen.parameters or ""

    # An image saved before this was recorded: enlarged, it is still not known.
    for kw in ({}, {"strength": 0.3}):
        assert (await made(source.id, "upscale", **kw))[0] is None
    source.technique = "txt2img:controlnet"
    source.sampler = {"steps": 10, "cfg": 1.0, "sampler_name": "euler"}
    gen_mod.save_generation(cfg.generations_dir, source)
    for kw in ({}, {"strength": 0.3}):
        key, text = await made(source.id, "upscale", **kw)
        assert key == "txt2img:controlnet" and 'workflow: "txt2img:controlnet"' in text
    key, text = await made(source.id, "redraw")
    assert key == "img2img" and "workflow: img2img" in text
    key, text = await made(source.id, "expand", sides=["right"])
    assert key == "img2img:inpainting" and 'workflow: "img2img:inpainting"' in text
