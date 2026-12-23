"""What a run used, read from its graph, for the media page's settings tab
(arthouse.render.runinfo)."""
from arthouse import modelpkg
from arthouse.render import generate as gen_mod, runinfo, workflow as workflow_mod
from arthouse.render.generate import Generation
from tests.test_checkpoints import graph_now
from arthouse.modelpkg import load_package
from tests.test_render import MODELS_DIR

PKG = load_package(MODELS_DIR / "anima")


def gen(gid: str, **kw) -> Generation:
    base = dict(id=gid, model="anima", status="done", prompt_id="p", prompt="a cat", seed=7, size="portrait",
                width=896, height=1152)
    base.update(kw)
    return Generation(**base)


def test_a_render_records_its_model_its_loras_and_its_sampler():
    graph, _ = gen_mod.build_graph(PKG, prompt="a cat", seed=42,
                                   params={"loras": [{"name": "style/ink.safetensors", "strength": 0.8},
                                                     {"name": "off.safetensors", "strength": 0}]},
                                   swap={"style/ink.safetensors": "arthouse-40/ink.safetensors"})
    run = runinfo.read_run(graph, {"style/ink.safetensors": "arthouse-40/ink.safetensors"})
    files = run["files"]
    assert {"kind": "lora", "folder": "loras", "name": "style/ink.safetensors", "strength": 0.8} in files
    assert not any(f["name"] == "off.safetensors" for f in files)
    assert [f["kind"] for f in files].count("model") == 1
    assert len(run["samplers"]) == 1 and run["samplers"][0]["seed"] == 42
    assert {"steps", "cfg", "sampler_name"} <= run["samplers"][0].keys()


def test_wan_shows_both_samplers_as_the_preset_set_them():
    run = runinfo.read_run(graph_now(motion="natural"))
    high, low = run["samplers"]
    # natural: the high-noise sampler at cfg 2 and its speed LoRA off (weight 0, left out).
    assert (high["cfg"], low["cfg"]) == (2.0, 1.0) and high["steps"] == low["steps"] == 10
    assert [f["name"] for f in run["files"] if f["kind"] == "lora"] == [
        "wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors"]
    rows = runinfo.fields(gen("w", model="wan22", workflow="image_to_video"), run)
    # What the two share is said once; what differs, once for each.
    assert ("cfg", 1, "2", None) in rows and ("cfg", 2, "1", None) in rows
    assert ("sampler", None, "euler", None) in rows and ("steps", None, "10", None) in rows
    assert [r[:2] for r in rows if r[0] == "model"] == [("model", 1), ("model", 2)]


def test_the_fields_say_only_what_is_known():
    run = {"files": [{"kind": "model", "name": "diffusion/anima-turbo-v1.2b.safetensors"},
                     {"kind": "lora", "name": "ink.safetensors", "strength": 0.75}],
           "samplers": [{"steps": 8, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple",
                         "denoise": 0.55, "seed": 42}]}
    assert runinfo.fields(gen("a"), run) == [
        ("model", None, "anima-turbo-v1.2b", None), ("lora", None, "ink", "0.75"),
        ("sampler", None, "euler", None), ("scheduler", None, "simple", None), ("steps", None, "8", None),
        ("cfg", None, "1", None), ("denoise", None, "0.55", None), ("seed", None, "42", None),
        ("size", None, "896 \u00d7 1152", None)]
    video = gen("v", width=0, height=0, duration_seconds=5.0625, fps=16.0)
    assert runinfo.fields(video, {}) == [("duration", None, "5.1 s", None), ("fps", None, "16", None)]


def test_what_ran_no_model_takes_its_settings_from_its_source():
    assert runinfo.ran_model(gen("a", run={"files": [], "samplers": [{"steps": 8, "cfg": 1, "sampler_name": "e"}]}))
    assert not runinfo.ran_model(gen("u", operation="upscale", run={"files": [], "samplers": []}))
    assert not runinfo.ran_model(gen("c", operation=modelpkg.CUTOUT, run={"files": [], "samplers": []}))
    # Made before runs were recorded: a render knows its sampler; a plain upscale only copied it.
    assert runinfo.ran_model(gen("old", sampler={"steps": 8, "cfg": 1, "sampler_name": "euler"}))
    assert not runinfo.ran_model(gen("up", operation="upscale", sampler={"steps": 8, "cfg": 1, "sampler_name": "e"}))
    assert not runinfo.ran_model(gen("imp", prompt_id=""))


def test_a_render_made_before_runs_were_recorded_is_rebuilt_from_its_params():
    old = gen("old", sampler={"steps": 8, "cfg": 1.0, "sampler_name": "euler"}, strength=0.6,
              params={"model": "anima-turbo-v1.2b.safetensors", "loras": [{"name": "ink.safetensors", "strength": 0.7}]})
    run = runinfo.run_of(old, lambda name: PKG)
    assert run["samplers"] == [{"steps": 8, "cfg": 1.0, "sampler_name": "euler", "seed": 7, "denoise": 0.6}]
    assert {"kind": "lora", "folder": "loras", "name": "ink.safetensors", "strength": 0.7} in run["files"]
    assert runinfo.run_of(old, lambda name: None)["files"] == []


def test_a_workflow_records_its_seed():
    run = runinfo.read_run(graph_now(seed=5))
    assert [s.get("seed") for s in run["samplers"]] == [5, None]
    assert [r for r in runinfo.fields(gen("w"), run) if r[0] == "seed"] == [("seed", None, "5", None)]


def test_a_sampler_made_of_parts_is_read_through_its_links():
    import json
    graph = json.loads((MODELS_DIR / "h3" / "text_to_video.json").read_text())
    assert runinfo.read_run(graph)["samplers"] == [
        {"sampler_name": "res_multistep", "steps": 8, "scheduler": "simple", "denoise": 1.0, "seed": 42}]
    ltx = runinfo.read_run(json.loads((MODELS_DIR / "ltx25" / "text_to_video.json").read_text()))
    assert len(ltx["samplers"]) == 2 and {s["sampler_name"] for s in ltx["samplers"]} == {"euler_ancestral"}
    assert sorted(s["steps"] for s in ltx["samplers"]) == [3, 8]  # from the sigmas listed


def test_a_workflow_run_made_before_runs_were_recorded_is_not_known():
    old = gen("v", model="wan22", workflow="image_to_video")
    assert runinfo.ran_model(old) is None
    assert runinfo.ran_model(gen("v2", model="wan22", workflow="image_to_video", run={"files": [], "samplers": []})) is False
