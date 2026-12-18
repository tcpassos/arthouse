"""`instruct`: an earlier image changed by a written instruction, where the package
declares how (Krea 2 does, with an edit LoRA and its two nodes)."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import httpx
import pytest
from test_edit import FakeComfy, _png, _summary

from arthouse import server
from arthouse.modelpkg import PackageError, load_package
from arthouse.render import edit
from arthouse.render import generate as gen_mod
from arthouse.render.client import ComfyClient

MODELS = Path(__file__).parents[1] / "models"


def _filled(model: str):
    pkg = load_package(MODELS / model)
    graph, _ = gen_mod.build_graph(pkg, prompt="p", seed=1)
    return pkg, graph


EDIT_LORA = "krea2_identity_edit_v1_2_r64.safetensors"
EDIT_NODES = ["LoraLoaderModelOnly", "VAEEncode", "Krea2EditGroundedEncode", "Krea2EditModelPatch"]


def test_instruct_gives_the_image_to_the_model_and_to_the_text_encoder():
    pkg, graph = _filled("krea2")
    operation = pkg.operation("generate")
    edit.instruct(graph, operation, pkg.instruct(), "arthouse-x.png", "make the car red", (1024, 768))
    by_type = {node["class_type"]: node for node in graph.values()}
    sampler = by_type["KSampler"]["inputs"]
    patch = graph[sampler["model"][0]]
    assert patch["class_type"] == "Krea2EditModelPatch" and sampler["denoise"] == 1.0
    lora = graph[patch["inputs"]["model"][0]]
    assert lora["class_type"] == "LoraLoaderModelOnly" and lora["inputs"]["lora_name"] == EDIT_LORA
    assert graph[patch["inputs"]["source_latent"][0]]["class_type"] == "VAEEncode"
    # The image is made again from an empty latent of the source's own size.
    empty = graph[sampler["latent_image"][0]]
    assert (empty["inputs"]["width"], empty["inputs"]["height"]) == (1024, 768)
    assert patch["inputs"]["target_latent"] == sampler["latent_image"]
    told, untold = graph[sampler["positive"][0]], graph[sampler["negative"][0]]
    assert told["class_type"] == untold["class_type"] == "Krea2EditGroundedEncode"
    assert told["inputs"]["prompt"] == "make the car red" and untold["inputs"]["prompt"] == ""
    load = by_type["LoadImage"]
    assert load["inputs"]["image"] == "arthouse-x.png"
    assert graph[told["inputs"]["image"][0]] is load


def test_a_lora_of_the_user_stays_under_the_edit_lora():
    pkg = load_package(MODELS / "krea2")
    graph, _ = gen_mod.build_graph(pkg, prompt="p", seed=1, params={
        "loras": [{"name": "mine.safetensors", "strength": 0.7}]})
    edit.instruct(graph, pkg.operation("generate"), pkg.instruct(), "x.png", "do it", (1024, 1024))
    sampler = next(n for n in graph.values() if n["class_type"] == "KSampler")["inputs"]
    patch = graph[sampler["model"][0]]["inputs"]
    own = graph[patch["model"][0]]["inputs"]
    assert own["lora_name"] == EDIT_LORA
    assert graph[own["model"][0]]["inputs"]["lora_name"] == "mine.safetensors"


def test_only_the_operation_named_instruct_is_declared_that_way(tmp_path):
    def change(root):
        text = (root / "model.yaml").read_text()
        (root / "model.yaml").write_text(text.replace("  instruct:\n", "  redraw2:\n"))
    root = tmp_path / "pkg"
    shutil.copytree(MODELS / "krea2", root)
    change(root)
    with pytest.raises(PackageError):
        load_package(root)


def test_the_guide_lists_instruct_where_the_model_has_it(tmp_path):
    for model in ("krea2", "anima"):
        text = "\n".join(server._edit_lines(load_package(MODELS / model)))
        assert "`instruct`" in text and "megapixel" in text
    root = tmp_path / "pkg"
    shutil.copytree(MODELS / "anima", root)
    yaml = (root / "model.yaml").read_text()
    start, end = yaml.index("  instruct:\n"), yaml.index("# Folders ComfyUI can list")
    (root / "model.yaml").write_text(yaml[:start] + "\n" + yaml[end:])
    assert "`instruct`" not in "\n".join(server._edit_lines(load_package(root)))


def test_a_model_that_reads_the_instruction_as_its_prompt():
    pkg, graph = _filled("anima")
    edit.instruct(graph, pkg.operation("generate"), pkg.instruct(), "arthouse-x.png",
                  "safe, 1girl\n\nChange the coat to red.", (896, 1152))
    by_type = {node["class_type"]: node for node in graph.values()}
    sampler = by_type["KSampler"]["inputs"]
    adapter = graph[sampler["model"][0]]
    assert adapter["class_type"] == "AnimaRefAdapter"
    assert adapter["inputs"]["lora_name"] == "AnimaEdit_v4_pre.safetensors"
    assert graph[adapter["inputs"]["image"][0]]["inputs"]["image"] == "arthouse-x.png"
    assert graph[adapter["inputs"]["clip"][0]]["class_type"] == "CLIPLoader"
    assert graph[sampler["positive"][0]]["inputs"]["text"].endswith("Change the coat to red.")
    assert sampler["denoise"] == 1.0
    empty = graph[sampler["latent_image"][0]]["inputs"]
    assert (empty["width"], empty["height"]) == (896, 1152)


@pytest.fixture
def krea(monkeypatch, tmp_path):
    monkeypatch.setenv("ARTHOUSE_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(server, "_settings", None)
    monkeypatch.setattr(server, "_packages", None)
    fake = FakeComfy()
    fake.files, fake.types = [EDIT_LORA], EDIT_NODES
    monkeypatch.setattr(server, "_client", lambda: ComfyClient(
        "http://comfy.test", transport=httpx.MockTransport(fake)))
    cfg = server.settings()
    cfg.images_dir.mkdir(parents=True, exist_ok=True)
    made = []
    for model, name in (("krea2", "kkkk"), ("anima", "aaaa")):
        image = cfg.images_dir / f"{name}.png"
        image.write_bytes(_png((1152, 896)))
        made.append(gen_mod.Generation(
            id=f"20260101-000000-{name}", model=model, status="done", prompt_id="x",
            prompt="A red car on a street.", seed=5, size="landscape", width=1152,
            height=896, params={}, images=[str(image)]))
        gen_mod.save_generation(cfg.generations_dir, made[-1])
    return fake, cfg, made[0], made[1]


@pytest.mark.asyncio
async def test_instruct_changes_what_it_is_told_and_keeps_a_description_as_prompt(krea):
    fake, cfg, source, _ = krea
    done = _summary(await server.edit(source.id, "instruct", instruction=" Make the car blue. "))
    assert done["status"] == "done" and done["operation"] == "instruct", done
    assert done["instruction"] == "Make the car blue." and done.get("strength") is None
    assert (done["width"], done["height"], done["source_generation_id"]) == (1152, 896, source.id)
    assert fake.uploaded[0].size == (1152, 896)
    graph = fake.submitted[0]
    sampler = next(n for n in graph.values() if n["class_type"] == "KSampler")["inputs"]
    assert graph[sampler["positive"][0]]["inputs"]["prompt"] == "Make the car blue."
    stored = gen_mod.load_generation(cfg.generations_dir, done["generation_id"])
    # The prompt stays a description of the image, so a later upscale is given one.
    assert stored.prompt == "A red car on a street." and stored.instruction == "Make the car blue."
    described = _summary(await server.edit(source.id, "instruct", instruction="Make the car blue.",
                                           prompt="A blue car on a street."))
    assert gen_mod.load_generation(cfg.generations_dir,
                                   described["generation_id"]).prompt == "A blue car on a street."


@pytest.mark.asyncio
async def test_instruct_refuses_what_it_cannot_do(krea):
    fake, cfg, source, other = krea

    async def error(*args, **kwargs):
        told = _summary(await server.edit(*args, **kwargs))
        assert told["status"] == "error", told
        return told["error"]

    assert "'instruction'" in await error(source.id, "instruct")
    assert "'instruction'" in await error(source.id, "instruct", instruction="  ")
    assert "no strength" in await error(source.id, "instruct", instruction="x", strength=0.5)
    assert "'instruct'" in await error(source.id, "redraw", instruction="x")
    assert "'instruct'" in await error(other.id, "redraw", instruction="x")
    big = source.model_copy(update={"id": "20260101-000000-bbbb", "width": 2048, "height": 1536,
                                    "operation": "upscale", "source_id": source.id})
    gen_mod.save_generation(cfg.generations_dir, big)
    refused = await error(big.id, "instruct", instruction="x")
    assert "2048x1536" in refused and source.id in refused
    fake.types = EDIT_NODES[:3]
    assert "Krea2EditModelPatch" in await error(source.id, "instruct", instruction="x")
    fake.types = EDIT_NODES
    fake.files = [f for f in fake.files if f != EDIT_LORA]
    assert EDIT_LORA in await error(source.id, "instruct", instruction="x")
    assert not fake.submitted


@pytest.mark.asyncio
async def test_check_environment_says_what_instruct_lacks(monkeypatch, tmp_path):
    monkeypatch.setenv("ARTHOUSE_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(server, "_settings", None)
    monkeypatch.setattr(server, "_packages", None)
    pkg = load_package(MODELS / "krea2")
    needed = {n["class_type"] for g in pkg.graphs.values() for n in g.values()
              if isinstance(n, dict) and "class_type" in n}

    class Client:
        async def node_types(self):
            return needed | {"LoraLoaderModelOnly", "VAEEncode"}

        async def model_files(self, folder):
            return []

    monkeypatch.setattr(server, "_client", Client)
    report = json.loads(await server.check_environment(package="krea2"))
    # The model renders without the edit nodes: they are said apart from `ready`.
    assert report["ready"] is True, report.get("missing_node_types")
    assert report["edits_unavailable"]["instruct"] == [
        "Krea2EditGroundedEncode", "Krea2EditModelPatch"]
    remedy = next(r for r in report["to_get_the_missing_nodes"]
                  if "Krea2EditModelPatch" in r["node_types"])
    assert remedy["custom_node"]["url"] == "https://github.com/lbouaraba/comfyui-krea2edit"
    weight = next(w for w in report["weights"] if w["kind"] == "edit:instruct")
    assert weight["file"] == EDIT_LORA and weight["installed"] is False
    assert weight["url"].endswith("/" + EDIT_LORA)


ANIMA_LORA = "AnimaEdit_v4_pre.safetensors"


@pytest.fixture
def anima(krea):
    fake, cfg, _, source = krea
    fake.files, fake.types = [ANIMA_LORA], ["AnimaRefAdapter"]
    base = source.model_copy(update={
        "negative_prompt": "blurry", "params": {"cfg": 4.5, "steps": 28}})
    gen_mod.save_generation(cfg.generations_dir, base)
    return fake, cfg, base


def _sampler(graph):
    return next(n for n in graph.values() if n["class_type"] == "KSampler")["inputs"]


def _negative(graph):
    return graph[_sampler(graph)["negative"][0]]["inputs"]["text"]


INSTRUCT_FILE = "    max_pixels: 1100000\n    nodes:\n"


def _with_instruct_params(root: Path, params: str) -> None:
    """Give the instruct of the anima package copied to `root` these `params` lines."""
    text = (root / "model.yaml").read_text()
    assert INSTRUCT_FILE in text
    (root / "model.yaml").write_text(text.replace(
        INSTRUCT_FILE, "    max_pixels: 1100000\n    params:\n" + params + "    nodes:\n"))


def test_instruct_params_name_real_generate_params_and_no_file(tmp_path):
    for bad in ("      steps: many\n", "      model: other.safetensors\n", "      nope: 1\n"):
        root = tmp_path / str(len(list(tmp_path.iterdir())))
        shutil.copytree(MODELS / "anima", root)
        _with_instruct_params(root, bad)
        with pytest.raises(PackageError, match="instruct"):
            load_package(root)
    root = tmp_path / "good"
    shutil.copytree(MODELS / "anima", root)
    _with_instruct_params(root, "      cfg: 1.0\n")
    assert load_package(root).instruct().params == {"cfg": 1.0}


def test_anima_instruct_reads_the_image_in_both_branches_of_the_cfg():
    # Above cfg 1 the negative branch needs the reference too, or the cfg multiplies it
    # and burns the picture; so anima keeps the image's own cfg (see model.yaml).
    pkg = load_package(MODELS / "anima")
    assert pkg.instruct().params == {}
    _, graph = _filled("anima")
    edit.instruct(graph, pkg.operation("generate"), pkg.instruct(), "x.png", "do it", (896, 1152))
    adapter = next(n for n in graph.values() if n["class_type"] == "AnimaRefAdapter")
    assert adapter["inputs"]["snapref_guidance"] is True


@pytest.mark.asyncio
async def test_anima_instruct_runs_at_the_image_cfg(anima):
    fake, cfg, base = anima
    done = _summary(await server.edit(base.id, "instruct", instruction="Make her smile."))
    assert done["status"] == "done", done
    sampler = _sampler(fake.submitted[-1])
    assert sampler["cfg"] == 4.5 and sampler["steps"] == 28
    stored = gen_mod.load_generation(cfg.generations_dir, done["generation_id"])
    assert stored.params["cfg"] == 4.5 and stored.replaced_params is None


@pytest.mark.asyncio
async def test_an_instruct_result_made_at_cfg_1_goes_back_to_the_image_cfg(anima):
    # Made before anima's instruct ran at the image's cfg: its own cfg 1 is not handed on.
    fake, cfg, base = anima
    old = base.model_copy(update={
        "id": "20260101-000000-cccc", "operation": "instruct", "source_id": base.id,
        "instruction": "Make her smile.", "params": {"cfg": 1.0, "steps": 28},
        "replaced_params": {"cfg": 4.5}})
    gen_mod.save_generation(cfg.generations_dir, old)
    done = _summary(await server.edit(old.id, "instruct", instruction="Add a hat."))
    assert done["status"] == "done", done
    assert _sampler(fake.submitted[-1])["cfg"] == 4.5


@pytest.fixture
def fixed_cfg(anima, monkeypatch, tmp_path):
    """`anima`, with a package whose instruct sets its own cfg (as anima's did)."""
    models = tmp_path / "models"
    for name in ("krea2", "anima"):
        shutil.copytree(MODELS / name, models / name)
    _with_instruct_params(models / "anima", "      cfg: 1.0\n")
    monkeypatch.setenv("ARTHOUSE_MODELS_DIR", str(models))
    monkeypatch.setattr(server, "_settings", None)
    monkeypatch.setattr(server, "_packages", None)
    return anima


@pytest.mark.asyncio
async def test_instruct_runs_at_its_own_cfg_and_keeps_the_negative(fixed_cfg):
    fake, cfg, base = fixed_cfg
    done = _summary(await server.edit(base.id, "instruct", instruction="Make her smile."))
    assert done["status"] == "done", done
    sampler = _sampler(fake.submitted[-1])
    assert sampler["cfg"] == 1.0 and sampler["steps"] == 28
    assert _negative(fake.submitted[-1]) == "blurry"
    stored = gen_mod.load_generation(cfg.generations_dir, done["generation_id"])
    assert stored.negative_prompt == "blurry" and stored.params["cfg"] == 1.0
    # What the caller passes wins over the package's instruct params and the negative.
    asked = _summary(await server.edit(base.id, "instruct", instruction="Make her smile.",
                                       negative_prompt="lowres", params={"cfg": 2.0}))
    assert _sampler(fake.submitted[-1])["cfg"] == 2.0
    assert _negative(fake.submitted[-1]) == "lowres"
    assert gen_mod.load_generation(cfg.generations_dir,
                                   asked["generation_id"]).negative_prompt == "lowres"


@pytest.mark.asyncio
async def test_a_later_change_of_an_instruct_result_goes_back_to_the_image_cfg(fixed_cfg):
    fake, cfg, base = fixed_cfg
    first = _summary(await server.edit(base.id, "instruct", instruction="Make her smile."))
    second = _summary(await server.edit(first["generation_id"], "instruct",
                                        instruction="Add a hat."))
    assert _sampler(fake.submitted[-1])["cfg"] == 1.0
    redone = _summary(await server.edit(second["generation_id"], "redraw"))
    assert redone["status"] == "done", redone
    assert _sampler(fake.submitted[-1])["cfg"] == 4.5
    assert gen_mod.load_generation(cfg.generations_dir,
                                   redone["generation_id"]).params["cfg"] == 4.5
    # Asked for, the cfg is the caller's. The value is kept on the result itself, so it
    # does not need the first image any more.
    _summary(await server.edit(second["generation_id"], "redraw", params={"cfg": 3.0}))
    assert _sampler(fake.submitted[-1])["cfg"] == 3.0
    (cfg.generations_dir / f"{base.id}.json").unlink()
    fake.files = [*fake.files, "2x-AnimeSharpV4_RCAN.safetensors"]
    fake.types = [*fake.types, "UpscaleModelLoader", "ImageUpscaleWithModel", "ImageScale"]
    _summary(await server.edit(second["generation_id"], "upscale", strength=0.2))
    assert _sampler(fake.submitted[-1])["cfg"] == 4.5


@pytest.mark.asyncio
async def test_a_cfg_asked_for_on_the_instruct_is_the_one_handed_on(fixed_cfg):
    fake, cfg, base = fixed_cfg
    asked = _summary(await server.edit(base.id, "instruct", instruction="Make her smile.",
                                       params={"cfg": 2.0}))
    assert gen_mod.load_generation(cfg.generations_dir,
                                   asked["generation_id"]).replaced_params is None
    _summary(await server.edit(asked["generation_id"], "redraw"))
    assert _sampler(fake.submitted[-1])["cfg"] == 2.0
