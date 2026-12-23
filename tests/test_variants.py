"""Variants: the files of a model a package knows, and which one a render uses."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from arthouse import server
from arthouse.catalog import _needs, build_index
from arthouse.modelpkg import PackageError, Requirements, load_package
from arthouse.render import generate as gen_mod

GRAPH = {
    "1": {"class_type": "Loader", "inputs": {"unet_name": "x"}},
    "2": {"class_type": "Text", "inputs": {"value": ""}},
    "3": {"class_type": "Sampler", "inputs": {"seed": 0, "steps": 1, "cfg": 1.0}},
    "4": {"class_type": "Latent", "inputs": {"width": 1, "height": 1}},
}

MANIFEST = """
name: demo
operations:
  generate:
    workflow: wf.json
    slots: {positive: "2.value", seed: "3.seed", width: "4.width", height: "4.height"}
    params:
      model: {slot: "1.unet_name", default: demo_turbo_fp8.safetensors}
      steps: {slot: "3.steps", default: 8}
      cfg: {slot: "3.cfg", default: 1.0}
    sizes:
      square: [64, 64]
requirements:
  min_vram_gb: 16
  container_disk_gb: 20
  volume_gb: 40
  comfyforge_config: deploy.json
library:
  model: {folder: diffusion_models, param: model}
variants:
  turbo_fp8: {}
  turbo_fp4:
    params: {model: demo_turbo_fp4.safetensors}
    requirements: {min_vram_gb: 12, comfyforge_config: deploy.fp4.json}
  raw_fp8:
    params: {model: demo_raw_fp8.safetensors, steps: 52, cfg: 3.5}
"""

FP8, FP4, RAW = "demo_turbo_fp8.safetensors", "demo_turbo_fp4.safetensors", "demo_raw_fp8.safetensors"


def _write(root: Path, manifest: str = MANIFEST) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "model.yaml").write_text(manifest, encoding="utf-8")
    (root / "guide.md").write_text("# Demo guide. Describe the picture.", encoding="utf-8")
    (root / "wf.json").write_text(json.dumps(GRAPH), encoding="utf-8")
    for name, file in (("deploy.json", FP8), ("deploy.fp4.json", FP4)):
        (root / name).write_text(json.dumps(
            {"models": [{"category": "diffusion_models", "url": f"https://example.test/m/{file}"}]}),
            encoding="utf-8")
    return root


class _Comfy:
    def __init__(self, files):
        self.files = files

    async def model_files(self, folder):
        assert folder == "diffusion_models"
        return list(self.files)

    async def node_types(self):
        return {"Loader", "Text", "Sampler", "Latent"}


@pytest.fixture
def demo(monkeypatch, tmp_path):
    """Serve the demo package alone; returns a function that sets the files ComfyUI
    lists."""
    _write(tmp_path / "models" / "demo")
    monkeypatch.setenv("ARTHOUSE_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("ARTHOUSE_DATA_DIR", str(tmp_path / "data"))

    def use(files=()):
        monkeypatch.setattr(server, "_settings", None)
        monkeypatch.setattr(server, "_packages", None)
        monkeypatch.setattr(server, "_client", lambda: _Comfy(files))

    return use


def _defaults(pkg) -> dict:
    return {name: spec.default for name, spec in pkg.operation("generate").params.items()}


def test_a_variant_overrides_defaults_and_requirements(tmp_path):
    pkg = load_package(_write(tmp_path / "demo"))
    assert list(pkg.variants) == ["turbo_fp8", "turbo_fp4", "raw_fp8"]
    assert pkg.variant_files["turbo_fp8"] == {"model": FP8}     # an empty variant is the defaults
    fp4 = pkg.with_variant("turbo_fp4")
    assert _defaults(fp4) == {"model": FP4, "steps": 8, "cfg": 1.0}
    assert (fp4.requirements.min_vram_gb, fp4.requirements.volume_gb) == (12, 40)
    assert fp4.requirements.comfyforge_config == "deploy.fp4.json"
    assert _defaults(pkg.with_variant("raw_fp8")) == {"model": RAW, "steps": 52, "cfg": 3.5}
    assert _defaults(pkg)["model"] == FP8                        # the loaded package is untouched
    graph, _ = gen_mod.build_graph(fp4, prompt="p", seed=1)
    assert graph["1"]["inputs"]["unet_name"] == FP4
    with pytest.raises(PackageError, match="no variant 'light'.*turbo_fp8, turbo_fp4, raw_fp8"):
        pkg.with_variant("light")


@pytest.mark.parametrize("old, new, fragment", [
    ("turbo_fp4:", "Turbo FP4:", "the name may hold"),
    ("steps: 52,", "stepz: 52,", "'stepz' is not a generate param"),
    ("steps: 52,", "steps: many,", "param 'steps'"),
    ("model: demo_raw_fp8.safetensors,", "", "same file\\(s\\) as variant 'turbo_fp8'"),
    ("deploy.fp4.json", "nowhere.json", "comfyforge config for demo variant 'turbo_fp4' not found"),
    ("library:\n  model: {folder: diffusion_models, param: model}\n", "", "library kind"),
])
def test_a_broken_variant_fails_at_load(tmp_path, old, new, fragment):
    assert old in MANIFEST
    with pytest.raises(PackageError, match=fragment):
        load_package(_write(tmp_path / "demo", MANIFEST.replace(old, new)))


@pytest.mark.asyncio
@pytest.mark.parametrize("files, variant, source", [
    ([], "turbo_fp8", "default"),
    ([FP4], "turbo_fp4", "installed"),
    ([RAW, FP4, FP8], "turbo_fp8", "installed"),                # declared order, not listed order
])
async def test_the_variant_in_effect(demo, files, variant, source):
    demo(files)
    pkg, decided = await server.active_package()
    assert (pkg.variant, decided) == (variant, source)


@pytest.mark.asyncio
async def test_the_file_a_render_names_brings_its_values(demo, monkeypatch):
    demo([FP8, FP4, RAW, "demo_finetune.safetensors"])
    seen: list[dict] = []

    async def fake_start(client, pkg, gens, **kw):
        _, resolved = gen_mod.build_graph(pkg, prompt="p", seed=1, params=kw["params"])
        seen.append(resolved["params"])
        raise server.RenderInputError("stop here")

    monkeypatch.setattr(server.gen_mod, "start", fake_start)
    await server.render("a lighthouse")
    await server.render("a lighthouse", params={"model": RAW})
    await server.render("a lighthouse", params={"model": RAW, "steps": 30})
    await server.render("a lighthouse", params={"model": "demo_finetune.safetensors"})
    assert seen == [
        {"model": FP8, "steps": 8, "cfg": 1.0},
        {"model": RAW, "steps": 52, "cfg": 3.5},
        {"model": RAW, "steps": 30, "cfg": 3.5},                 # a value passed still wins
        {"model": "demo_finetune.safetensors", "steps": 8, "cfg": 1.0},
    ]

    chosen = json.loads(await server.use_file("model", RAW))
    assert chosen["also_applied"] == {"steps": 52, "cfg": 3.5}
    await server.render("a lighthouse")
    assert seen[-1] == {"model": RAW, "steps": 52, "cfg": 3.5}
    guide = await server.get_guide()
    assert f"`model` `{RAW}`, `steps` `52`, `cfg` `3.5` (in use)" in guide
    assert "- `steps`: default `52`" in guide

    assert json.loads(await server.use_file("model"))["in_use"] == FP8
    assert "also_applied" not in json.loads(
        await server.use_file("model", "demo_finetune.safetensors"))


@pytest.mark.asyncio
async def test_check_environment_reports_the_variant_and_a_missing_file(demo):
    demo([FP4])
    report = json.loads(await server.check_environment())
    assert report["ready"] is True
    assert (report["variant"], report["variant_source"]) == ("turbo_fp4", "installed")
    assert report["variants"] == ["turbo_fp8", "turbo_fp4", "raw_fp8"]
    assert report["requirements"]["min_vram_gb"] == 12
    assert "ran_on" not in report["requirements"]            # this package says nothing of RAM
    assert report["requirements"]["comfyforge_config"].endswith("deploy.fp4.json")
    assert report["weights"] == [
        {"kind": "model", "param": "model", "file": FP4, "installed": True}]

    demo([])
    report = json.loads(await server.check_environment())
    assert report["ready"] is True                               # a missing file never clears it
    assert (report["variant"], report["variant_source"]) == ("turbo_fp8", "default")
    assert report["weights"] == [{"kind": "model", "param": "model", "file": FP8,
                                  "installed": False, "url": f"https://example.test/m/{FP8}"}]


def test_the_catalog_lists_variants_and_keeps_the_package_entry(tmp_path):
    _write(tmp_path / "demo")
    entry = build_index(tmp_path)["packages"][0]
    assert entry["requirements"]["min_vram_gb"] == 16
    assert entry["config"]["models"][0]["url"].endswith(FP8)
    by_name = {v["name"]: v for v in entry["variants"]}
    assert list(by_name) == ["turbo_fp8", "turbo_fp4", "raw_fp8"]
    assert by_name["turbo_fp4"]["files"] == {"model": FP4}
    assert by_name["turbo_fp4"]["requirements"]["min_vram_gb"] == 12
    assert by_name["turbo_fp4"]["config"]["models"][0]["url"].endswith(FP4)
    assert by_name["raw_fp8"]["params"] == {"model": RAW, "steps": 52, "cfg": 3.5}


def test_krea2_ships_both_files():
    pkg = load_package(Path(__file__).resolve().parents[1] / "models" / "krea2")
    assert pkg.variant_files == {
        "turbo_fp8_scaled": {"model": "krea2_turbo_fp8_scaled.safetensors"},
        "turbo_nvfp4": {"model": "krea2_turbo_nvfp4.safetensors"}}
    assert pkg.with_variant("turbo_nvfp4").requirements.min_vram_gb == 8


def test_the_catalog_gives_the_ram_only_where_a_package_says_it(tmp_path):
    pkg = load_package(_write(tmp_path / "demo", MANIFEST.replace(
        "requirements: {min_vram_gb: 12,", "requirements: {min_vram_gb: 12, ran_on: [{vram_gb: 12, ram_gb: 32}],")))
    assert _needs(pkg.with_variant("turbo_fp4"))["requirements"]["ran_on"] == [
        {"vram_gb": 12, "ram_gb": 32}]
    assert "ran_on" not in _needs(pkg)["requirements"]


def test_the_whole_model_is_never_smaller_than_the_smallest_card():
    needs = dict(min_vram_gb=8, container_disk_gb=20, volume_gb=40)
    assert Requirements(**needs, full_vram_gb=24).full_vram_gb == 24
    with pytest.raises(ValueError, match="full_vram_gb"):
        Requirements(**needs, full_vram_gb=6)


@pytest.mark.parametrize("rows", [
    [{"vram_gb": 12, "ram_gb": 32}],                                 # not the smallest card
    [{"vram_gb": 8, "ram_gb": 32}, {"vram_gb": 8, "ram_gb": 16}],    # the same card twice
    [{"vram_gb": 8, "ram_gb": 16}, {"vram_gb": 24, "ram_gb": 16}],   # a row that says nothing
])
def test_the_measured_machines_go_from_the_smallest_card_up(rows):
    with pytest.raises(ValueError, match="ran_on"):
        Requirements(min_vram_gb=8, container_disk_gb=20, volume_gb=40, ran_on=rows)


def test_the_catalog_lists_the_main_model_and_how_to_recognise_the_package(tmp_path):
    _write(tmp_path / "demo")
    entry = build_index(tmp_path)["packages"][0]
    assert entry["main"] == [{
        "kind": "model", "param": "model", "pair": None, "single": False,
        "folder": "diffusion_models", "subfolders": True, "extensions": [".safetensors"], "loaders": {},
        "max_mb": None, "replaces": [f"diffusion_models/{FP8}"]}]
    assert entry["identity"] == [[f"diffusion_models/{f}"] for f in (FP8, FP4, RAW)]


def test_an_optional_file_does_not_tell_the_package():
    """The video package has no model of its own: its files tell it, but not FILM,
    which came later and which a config made before it does not hold."""
    from arthouse.settings import PROJECT_ROOT
    video = next(p for p in build_index(PROJECT_ROOT / "models")["packages"]
                 if p["name"] == "video")
    assert any("film_net" in m["url"] for m in video["config"]["models"])
    assert video["identity"] == [sorted([
        "diffusion_models/seedvr2_3b_fp8_e4m3fn.safetensors",
        "frame_interpolation/rife_v4.26.safetensors",
        "vae/seedvr2_ema_vae_fp16.safetensors"])]
