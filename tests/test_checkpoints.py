"""Other kinds of video checkpoint: GGUF, not distilled, and single-file (wan22)."""
import json

import pytest

from arthouse import server
from arthouse.render import workflow as workflow_mod

pytestmark = pytest.mark.asyncio

DIFFUSION = ["wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors",
             "wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors"]
GGUF = ["Wan2.2-I2V-A14B-HighNoise-Q4_K_M.gguf", "Wan2.2-I2V-A14B-LowNoise-Q4_K_M.gguf"]
CHECKPOINTS = ["wan2.2-i2v-rapid-aio-v10.safetensors"]


class Client:
    def __init__(self, gguf=True):
        self.gguf = gguf

    async def model_files(self, folder):
        if folder == "unet_gguf":
            if not self.gguf:
                raise server.ComfyError("HTTP 404")
            return GGUF
        return {"diffusion_models": DIFFUSION, "checkpoints": CHECKPOINTS,
                "loras": ["anime_high.safetensors", "anime_low.safetensors"]}[folder]


@pytest.fixture(autouse=True)
def home(monkeypatch, tmp_path):
    monkeypatch.setenv("ARTHOUSE_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(server, "_settings", None)
    monkeypatch.setattr(server, "_packages", None)
    monkeypatch.setattr(server, "_client", lambda *_: Client())


def graph_now(**extra) -> dict:
    pkg, name = server._workflows()["wan22.image_to_video"]
    values = {key: spec.default for key, spec in workflow_mod.inputs_of(pkg, name).items()
              if spec.default is not None}
    values.update(extra)
    return workflow_mod.build(pkg, name, values, {})


async def use(kind, name=None, params=None) -> dict:
    return json.loads(await server.use_file(kind=kind, name=name, package="wan22",
                                            params=params))


async def test_a_gguf_pair_is_listed_and_loaded_by_its_own_node():
    out = json.loads(await server.list_library(kind="model", package="wan22"))
    assert GGUF[0] in out["files"] and GGUF[1] not in out["files"]  # the low half comes along
    out = await use("model", GGUF[0])
    assert out["low"] == GGUF[1] and out["loader"] == "UnetLoaderGGUF"
    graph = graph_now()
    assert graph["1"] == {"class_type": "UnetLoaderGGUF", "_meta": {"title": "model high"},
                          "inputs": {"unet_name": GGUF[0]}}
    assert graph["2"]["inputs"] == {"unet_name": GGUF[1]}


async def test_without_the_gguf_node_its_files_are_not_listed_and_a_run_says_what_to_install(
        monkeypatch):
    monkeypatch.setattr(server, "_client", lambda *_: Client(gguf=False))
    out = json.loads(await server.list_library(kind="model", package="wan22"))
    assert not any(f.endswith(".gguf") for f in out["files"])
    pkg, _ = server._workflows()["wan22.image_to_video"]
    lines = server._lacking_lines(pkg, "wan22.image_to_video",
                                  {"node_types": ["UnetLoaderGGUF"]})
    assert "install_node" in lines[0] and "city96/ComfyUI-GGUF" in lines[0]


async def test_a_single_file_checkpoint_runs_the_single_form():
    out = await use("checkpoint", CHECKPOINTS[0], {"steps": 4, "sampler": "euler_ancestral",
                                                     "scheduler": "beta"})
    assert out["status"] == "ok" and "single-file" in out["form"]
    assert out["params"]["sampler"] == "euler_ancestral" and "speed_lora" not in out["params"]
    pkg, name = server._workflows()["wan22.image_to_video"]
    assert pkg.form == "single"
    inputs = workflow_mod.inputs_of(pkg, name)
    assert "model_high" not in inputs and "speed_lora" not in inputs and "cfg" in inputs
    graph = graph_now(loras=[{"name": "anime_high.safetensors", "strength": 1.0,
                              "low": "anime_low.safetensors"}])
    assert graph["1"]["class_type"] == "CheckpointLoaderSimple"
    assert graph["1"]["inputs"]["ckpt_name"] == CHECKPOINTS[0]
    assert graph["17"]["inputs"]["sampler_name"] == "euler_ancestral"
    # the LoRA's low-noise file goes on the one model
    lora = next(n for n in graph.values() if n["class_type"] == "LoraLoaderModelOnly")
    assert lora["inputs"]["lora_name"] == "anime_low.safetensors"
    assert graph["6"]["inputs"]["model"][0] != "1"

    # a high-noise LoRA alone is left out, and said
    values, notes = workflow_mod.check(
        pkg, name, {"prompt": "x", "image": "g1",
                    "loras": [{"name": "zoom_high.safetensors"}]},
        lookup=lambda gid: _image(gid), recent=lambda kind: [])
    assert "loras" not in values or values["loras"] == []
    assert any("high-noise LoRA" in note for note in notes)

    # choosing the model pair again leaves the single form
    out = await use("model", DIFFUSION[0])
    pkg, _ = server._workflows()["wan22.image_to_video"]
    assert pkg.form == "pair"


async def test_many_steps_need_the_speed_lora_off():
    pkg, name = server._workflows()["wan22.image_to_video"]
    with pytest.raises(workflow_mod.InputProblems) as exc:
        workflow_mod.check(pkg, name, {"prompt": "x", "image": "g1", "steps": 30},
                           lookup=_image, recent=lambda kind: [])
    assert "speed_lora" in exc.value.problems[0]
    values, _ = workflow_mod.check(
        pkg, name, {"prompt": "x", "image": "g1", "steps": 30, "speed_lora": 0, "cfg": 4,
                    "negative_prompt": "blurry"}, lookup=_image, recent=lambda kind: [])
    graph = workflow_mod.build(pkg, name, values, {"image": "a.png"})
    assert graph["10"]["inputs"]["text"] == "blurry"
    assert graph["17"]["inputs"]["cfg"] == graph["18"]["inputs"]["cfg"] == 4


def _image(gid):
    from arthouse.render.generate import Generation
    return Generation(id=gid, model="anima", status="done", prompt_id="p", prompt="", seed=1,
                      size="square", width=832, height=832, images=["/tmp/a.png"])


async def test_nag_at_zero_leaves_the_graph_and_above_zero_needs_kjnodes():
    pkg, name = server._workflows()["wan22.image_to_video"]
    off = graph_now()
    assert "52" not in off and "53" not in off
    assert off["17"]["inputs"]["model"] == ["5", 0] and off["18"]["inputs"]["model"] == ["6", 0]
    on = graph_now(nag=11.0)
    assert on["52"]["inputs"]["nag_scale"] == on["53"]["inputs"]["nag_scale"] == 11.0
    assert on["17"]["inputs"]["model"] == ["52", 0]
    lacking = workflow_mod.missing(pkg, name, {}, {"nag": 11.0})
    assert "WanVideoNAG" in lacking["node_types"]
    lines = server._lacking_lines(pkg, "wan22.image_to_video", {"node_types": ["WanVideoNAG"]})
    assert "install_node" in lines[0] and "kijai/ComfyUI-KJNodes" in lines[0]


async def test_extend_svi_joins_the_new_clip_over_the_last_frames():
    pkg, name = server._workflows()["wan22.extend_svi"]
    values = {key: spec.default for key, spec in workflow_mod.inputs_of(pkg, name).items()
              if spec.default is not None}
    graph = workflow_mod.build(pkg, name, {**values, "add_seconds": 3}, {"video": "v.mp4"})
    svi = graph["16"]["inputs"]
    assert graph[svi["anchor_samples"][0]]["inputs"]["pixels"] == ["40", 0]  # first frame
    assert graph["42"]["inputs"]["batch_index"] == -5
    assert svi["motion_latent_count"] == 1
    join = next(n for n in graph.values() if n["class_type"] == "ImageBatchExtendWithOverlap")
    assert join["inputs"]["overlap"] == 5
    assert {graph["50"]["inputs"]["lora_name"], graph["51"]["inputs"]["lora_name"]} == {
        "SVI_v2_PRO_Wan2.2-I2V-A14B_HIGH_lora_rank_128_fp16.safetensors",
        "SVI_v2_PRO_Wan2.2-I2V-A14B_LOW_lora_rank_128_fp16.safetensors"}
    single = pkg.single_form()
    graph = workflow_mod.build(single, name, values, {"video": "v.mp4"})
    assert "50" not in graph and graph["51"]["inputs"]["model"] == ["1", 0]


async def test_going_back_to_the_package_file_leaves_every_other_form():
    await use("checkpoint", CHECKPOINTS[0])
    out = await use("model", None)
    pkg, _ = server._workflows()["wan22.image_to_video"]
    assert pkg.form == "pair" and out["in_use"] == DIFFUSION[0]
    await use("model", GGUF[0])
    out = await use("checkpoint", None)
    pkg, _ = server._workflows()["wan22.image_to_video"]
    assert pkg.form == "pair" and out["in_use"] == DIFFUSION[0]


async def test_a_suggestion_the_caps_refuse_is_left_out():
    pkg, _ = server._workflows()["wan22.image_to_video"]
    recipe = {k: v for k, v in pkg.params.items() if k in ("steps", "speed_lora", "high_steps")}
    merged = {"steps": 30, "speed_lora": 1.0, "high_steps": 0}
    assert server._break_limits(recipe, merged) == {"steps"}
    assert server._break_limits(recipe, {**merged, "speed_lora": 0.0}) == set()
    assert server._break_limits(recipe, {"steps": 4, "high_steps": 4, "speed_lora": 1.0}) == {
        "high_steps"}


async def test_a_config_role_applies_a_pair_and_a_checkpoint(monkeypatch, tmp_path):
    from arthouse import choices
    config = tmp_path / "config.json"
    monkeypatch.setenv("ARTHOUSE_COMFYUI_CONFIG", str(config))
    monkeypatch.setattr(server, "_settings", None)
    config.write_text(json.dumps({"models": [
        {"category": "diffusion_models", "url": f"https://x.test/{GGUF[0]}",
         "role": "arthouse:wan22.model_high"},
        {"category": "diffusion_models", "url": f"https://x.test/{GGUF[1]}",
         "role": "arthouse:wan22.model_low"}]}), encoding="utf-8")
    await server.available()
    assert choices.read(tmp_path, "wan22") == {"model_high": GGUF[0]}
    out = await use("model", GGUF[0])
    assert out["low"] == GGUF[1]
    config.write_text(json.dumps({"models": [
        {"category": "checkpoints", "url": f"https://x.test/{CHECKPOINTS[0]}",
         "role": "arthouse:wan22.checkpoint"}]}), encoding="utf-8")
    await server.available()
    assert choices.read(tmp_path, "wan22").get("checkpoint") == CHECKPOINTS[0]


async def test_a_config_role_for_the_low_half_alone_pairs_it_with_the_high_in_use(monkeypatch, tmp_path):
    from arthouse import choices, profiles
    config = tmp_path / "config.json"
    monkeypatch.setenv("ARTHOUSE_COMFYUI_CONFIG", str(config))
    monkeypatch.setattr(server, "_settings", None)
    config.write_text(json.dumps({"models": [
        {"category": "diffusion_models", "url": f"https://x.test/{DIFFUSION[1]}",
         "role": "arthouse:wan22.model_low"}]}), encoding="utf-8")
    await server.available()
    assert choices.read(tmp_path, "wan22") == {"model_high": DIFFUSION[0]}
    assert profiles.read(tmp_path, "wan22", DIFFUSION[0])["low"] == DIFFUSION[1]
