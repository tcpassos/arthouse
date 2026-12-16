"""A checkpoint chosen with use_file brings its own recipe (wan22 as shipped)."""
import json

import pytest

from arthouse import server
from arthouse.render import workflow as workflow_mod

pytestmark = pytest.mark.asyncio

FILES = ["wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors",
         "wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors",
         "SmoothMix_I2V_6steps_High.safetensors", "SmoothMix_I2V_6steps_Low.safetensors",
         "odd_name.safetensors", "other.safetensors"]


class Client:
    async def model_files(self, folder):
        if folder == "unet_gguf":
            return []
        assert folder == "diffusion_models"
        return FILES


@pytest.fixture(autouse=True)
def home(monkeypatch, tmp_path):
    monkeypatch.setenv("ARTHOUSE_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(server, "_settings", None)
    monkeypatch.setattr(server, "_packages", None)
    monkeypatch.setattr(server, "_client", lambda *_: Client())


async def use(name=None, params=None) -> dict:
    return json.loads(await server.use_file(kind="model", name=name, package="wan22",
                                            params=params))


def graph_now() -> dict:
    pkg, name = server._workflows()["wan22.image_to_video"]
    values = {key: spec.default for key, spec in workflow_mod.inputs_of(pkg, name).items()
              if spec.default is not None}
    return workflow_mod.build(pkg, name, values, {})


async def test_a_file_brings_its_pair_and_what_its_name_says():
    out = await use("SmoothMix_I2V_6steps_Low.safetensors")  # either half names it
    assert out["in_use"] == "SmoothMix_I2V_6steps_High.safetensors"
    assert out["low"] == "SmoothMix_I2V_6steps_Low.safetensors"
    assert out["source"] == "suggested" and out["defaults"] == {"steps": 4}
    assert out["params"]["steps"] == 6 and out["cost"].startswith("about 1.5 times")
    graph = graph_now()
    assert graph["1"]["inputs"]["unet_name"] == "SmoothMix_I2V_6steps_High.safetensors"
    assert graph["2"]["inputs"]["unet_name"] == "SmoothMix_I2V_6steps_Low.safetensors"
    assert graph["22"]["inputs"]["value"] == 6

    out = await use("SmoothMix_I2V_6steps_High.safetensors", {"speed_lora": 0, "shift": 8})
    assert out["source"] == "given"
    assert out["defaults"] == {"steps": 4, "shift": 5.0, "speed_lora": 1.0}
    assert "3" not in graph_now() and "4" not in graph_now()  # speed LoRA 0: loaders bypassed
    out = await use("SmoothMix_I2V_6steps_High.safetensors", {"shift": 5})  # the default: dropped
    assert "shift" not in out["defaults"] and out["params"]["speed_lora"] == 0

    out = await use()  # back to the package's own
    assert out["in_use"] == FILES[0] and graph_now()["22"]["inputs"]["value"] == 4
    out = await use("SmoothMix_I2V_6steps_High.safetensors")  # the profile was kept
    assert out["params"]["speed_lora"] == 0 and out["source"] == "given"


async def test_what_is_refused_and_why():
    out = await use("odd_name.safetensors")
    assert out["status"] == "error" and "params.low" in out["problems"][0]
    out = await use("odd_name.safetensors", {"low": "other.safetensors"})
    assert out["low"] == "other.safetensors" and "own recipe" in out["note"]
    out = await use("odd_name.safetensors", {"steps": 41, "color": 3, "high_steps": 9})
    assert len(out["problems"]) == 3  # no such value, out of range, and not silently brought in
    assert any("steps: out of range" in line for line in out["problems"])
    out = await use("odd_name.safetensors", {"steps": 30, "cfg": 4})
    assert "speed_lora" in out["problems"][0]  # many steps are for a checkpoint not distilled
    out = await use("odd_name.safetensors", {"steps": 30, "cfg": 4, "speed_lora": 0})
    assert out["params"]["steps"] == 30 and out["params"]["cfg"] == 4
    out = await use("odd_name.safetensors", {"steps": 6, "high_steps": 6})
    assert "fewer than steps" in out["problems"][0]
    assert json.loads(await server.use_file(kind="lora", name="x", package="wan22"))
    assert "gone.safetensors" in await server.use_file(kind="model", name="gone.safetensors",
                                                       package="wan22")


async def test_list_library_leaves_out_what_is_not_to_be_named(monkeypatch):
    loras = ["wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors",
             "wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors",
             "anime_high.safetensors", "anime_low.safetensors", "glow.safetensors",
             "zoom_low.safetensors"]

    class Both:
        async def model_files(self, folder):
            return loras if folder == "loras" else [] if folder == "unet_gguf" else FILES

    monkeypatch.setattr(server, "_client", lambda *_: Both())
    out = json.loads(await server.list_library(kind="lora", package="wan22"))
    # The speed LoRAs and the paired low half are out; a low half alone stays.
    assert out["files"] == ["anime_high.safetensors", "glow.safetensors", "zoom_low.safetensors"]
    assert out["hidden"] == 3
    out = json.loads(await server.list_library(kind="model", package="wan22"))
    assert out["files"] == ["odd_name.safetensors", "other.safetensors",
                            "SmoothMix_I2V_6steps_High.safetensors", FILES[0]]


async def test_wan22_sets_how_large_a_download_may_be():
    library_ = server.packages()["wan22"].library
    assert (library_["model"].max_mb, library_["lora"].max_mb) == (16384, 2048)


async def test_a_merged_speed_lora_has_no_natural_pace_in_scenes():
    from arthouse import scenes
    pkg = server.profiled_package("wan22")
    assert "natural" in scenes.runnable_motions(pkg)
    await use("SmoothMix_I2V_6steps_High.safetensors", {"speed_lora": 0})
    pkg = server.profiled_package("wan22")
    assert pkg.params["speed_lora"].default == 0
    assert scenes.runnable_motions(pkg) == ["fast"]
    assert not workflow_mod.runs_with(pkg, "image_to_video", "motion", "natural")
    assert workflow_mod.runs_with(pkg, "image_to_video", "motion", "fast")


async def test_a_new_scene_takes_a_pace_the_file_can_run():
    from arthouse import scene_server
    await use("SmoothMix_I2V_6steps_High.safetensors", {"speed_lora": 0})
    tl = server.packages()["wan22"].timeline
    assert tl.motion_default == "natural"
    assert scene_server._default_pace("wan22", tl) == "fast"
