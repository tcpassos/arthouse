"""The h3 package (MiniMax H3): its workflows, the clip cut to the seconds asked
for, the files it installs, and extend's guide by the video's last frames and sound."""
import json
import re

import pytest

from arthouse.modelpkg import load_package
from arthouse.render import workflow as workflow_mod
from arthouse.settings import PROJECT_ROOT

DIR = PROJECT_ROOT / "models" / "h3"
OWN = "minimax_h3_fl2va_pruned_w6a8.safetensors"


def _pkg():
    return load_package(DIR)


def _build(name, **values):
    pkg = _pkg()
    full = {key: spec.default for key, spec in workflow_mod.inputs_of(pkg, name).items()
            if spec.default is not None}
    full.update(prompt="a dog barks", seed=3, **values)
    full.update({key: "g1" for key in ("image", "end_image", "video")
                 if key in workflow_mod.inputs_of(pkg, name)})
    return workflow_mod.build(pkg, name, full, {"image": "a.png", "end_image": "b.png",
                                                "video": "v.mp4"})


def _graph(name):
    return json.loads((DIR / f"{name}.json").read_text(encoding="utf-8"))


def test_the_workflows_and_their_inputs():
    pkg = _pkg()
    assert list(pkg.workflows()) == ["image_to_video", "text_to_video", "first_last",
                                     "image_at", "loop", "extend"]
    assert list(workflow_mod.inputs_of(pkg, "text_to_video")) == [
        "prompt", "seed", "model", "megapixels", "steps", "sampler", "speed_lora", "aspect",
        "seconds", "speech"]
    assert [name for name in pkg.workflows() if "speech" in workflow_mod.inputs_of(pkg, name)] == [
        "image_to_video", "text_to_video", "first_last", "extend"]
    assert "megapixels" not in workflow_mod.inputs_of(pkg, "extend")
    assert workflow_mod.inputs_of(pkg, "extend")["video"].fps == 24
    assert pkg.timeline.fps == 24 and pkg.timeline.audio and pkg.timeline.max_seconds == 15
    assert pkg.timeline.ops.loop == "loop"


@pytest.mark.parametrize("name", ["image_to_video", "text_to_video", "first_last", "image_at",
                                  "loop"])
def test_megapixels_reaches_the_picture_size(name):
    graph = _build(name, megapixels=1.0)
    assert graph["31"]["inputs"]["resize_type.megapixels"] == 1.0


ALL = ["image_to_video", "text_to_video", "first_last", "image_at", "loop", "extend"]


@pytest.mark.parametrize("name", ALL)
def test_the_prompt_seed_and_model_reach_their_nodes(name):
    graph = _build(name, seconds=7) if name != "extend" else _build(name, add_seconds=7)
    assert graph["15"]["inputs"]["prompt"] == "a dog barks"
    assert graph["9"]["inputs"]["noise_seed"] == 3
    assert graph["1"]["inputs"]["unet_name"] == OWN
    assert graph["13"]["inputs"]["value"] == 7
    # the turbo LoRA is always on: 8 steps, res_multistep
    assert graph["5"]["inputs"]["strength_model"] == 1
    assert graph["8"]["inputs"]["steps"] == 8
    assert graph["7"]["inputs"]["sampler_name"] == "res_multistep"


@pytest.mark.parametrize("name,low,high", [("image_to_video", 5, 15), ("loop", 5, 15),
                                           ("extend", 4, 14)])
def test_seconds_stay_in_the_models_range(name, low, high):
    key = "add_seconds" if name == "extend" else "seconds"
    spec = workflow_mod.inputs_of(_pkg(), name)[key]
    assert (spec.min, spec.max) == (low, high)


def _frames(expr, a):
    return eval(expr, {}, {"a": a})  # noqa: S307 - the package's own fixed expressions


@pytest.mark.parametrize("name", ["image_to_video", "text_to_video", "first_last", "image_at"])
def test_the_clip_is_cut_to_the_seconds_asked_for(name):
    graph = _graph(name)
    frames = graph["14"]["inputs"]["expression"]
    assert _frames(frames, 5) == 121 and _frames(frames, 15) == 361
    assert graph["16"]["inputs"]["length"] == ["14", 1]
    assert graph["16"]["inputs"]["batch_index"] == 0
    # the sound is cut to the same length, at 24 frames a second
    assert _frames(graph["17"]["inputs"]["expression"], 5) == pytest.approx(121 / 24)
    assert graph["19"]["inputs"]["fps"] == 24


def test_extend_guides_the_new_clip_by_the_last_frames_and_their_sound():
    graph = _graph("extend")
    assert graph["52"]["inputs"]["batch_index"] == -22 and graph["52"]["inputs"]["length"] == 22
    guide = graph["60"]["inputs"]
    assert guide["frame_idx"] == 0
    assert guide["image"] == ["52", 0] and guide["audio"] == ["59", 0]
    assert graph["6"]["inputs"]["conditioning"] == ["60", 0]
    # the new clip is the added seconds plus the 22 frames it continues from
    assert _frames(graph["14"]["inputs"]["expression"], 4) == 4 * 24 + 22
    assert graph["62"]["inputs"]["batch_index"] == 22
    assert graph["66"]["inputs"]["start_index"] == pytest.approx(22 / 24, abs=1e-5)
    assert graph["66"]["inputs"]["duration"] == ["65", 0]  # as long as the added seconds
    assert graph["59"]["inputs"]["start_index"] == pytest.approx(-22 / 24, abs=1e-5)
    # the whole video comes back, longer, with its sound and the new one after it
    assert graph["64"]["inputs"]["images.image0"] == ["51", 0]
    assert graph["19"]["inputs"]["images"] == ["64", 0]
    assert graph["19"]["inputs"]["audio"] == ["67", 0]


def test_first_last_puts_the_end_image_on_the_last_frame_kept():
    # The H3 node's own last_frame sits on the last frame of its 17k+5 grid, which the
    # cut to seconds*24+1 frames drops: the end image is a guide at frame seconds*24.
    graph = _graph("first_last")
    assert graph["15"]["inputs"]["first_frame"] == ["31", 0]
    assert "last_frame" not in graph["15"]["inputs"]
    guide = graph["42"]["inputs"]
    assert graph["42"]["class_type"] == "MiniMaxH3AddGuide"
    assert guide["image"] == ["40", 0] and guide["positive"] == ["15", 0]
    assert guide["latent"] == ["15", 1] and guide["frame_idx"] == ["41", 1]
    assert _frames(graph["41"]["inputs"]["expression"], 7) == 7 * 24
    assert _frames(graph["14"]["inputs"]["expression"], 7) - 1 == 7 * 24
    # exact (the default): the end image guides every step
    built = _build("first_last")
    assert built["43"]["inputs"]["value"] == 1.0


def test_first_last_similar_lets_go_of_the_end_image_between_two_steps():
    graph = _build("first_last", end="similar")
    share = graph["43"]["inputs"]["value"]
    assert 4 < share * 8 < 5   # the first 5 of 8 steps
    # on a step, both conditionings would run: never, whatever the steps
    assert all(abs(share * n - round(share * n)) > 1e-3 for n in range(4, 41))
    with_end, without = graph["44"]["inputs"], graph["45"]["inputs"]
    assert with_end == {"conditioning": ["42", 0], "start": 0.0, "end": ["43", 0]}
    assert without == {"conditioning": ["15", 0], "start": ["43", 0], "end": 1.0}
    assert graph["46"]["inputs"] == {"conditioning_1": ["44", 0], "conditioning_2": ["45", 0]}
    assert graph["6"]["inputs"]["conditioning"] == ["46", 0]


def test_loop_has_one_picture_at_both_ends_and_leaves_the_last_frame_out():
    graph = _build("loop", seconds=7)
    # The two nodes fit an image to the clip differently, so both take it already cut.
    both = graph["15"]["inputs"]["first_frame"]
    assert both == graph["42"]["inputs"]["image"] == ["40", 0]
    fit = graph["40"]["inputs"]
    assert (fit["width"], fit["height"]) == (["33", 1], ["34", 1]) == (
        graph["15"]["inputs"]["width"], graph["15"]["inputs"]["height"])
    # the guide is on frame seconds*24, and the frames before it are kept
    assert graph["42"]["inputs"]["frame_idx"] == graph["16"]["inputs"]["length"] == ["41", 1]
    assert _frames(graph["41"]["inputs"]["expression"], 7) == 7 * 24
    assert _frames(graph["14"]["inputs"]["expression"], 7) == 7 * 24 + 1
    assert graph["18"]["inputs"]["duration"] == ["17", 0]
    assert _frames(graph["17"]["inputs"]["expression"], 7) == 7
    assert graph["6"]["inputs"]["conditioning"] == ["42", 0]


@pytest.mark.parametrize("name", ALL)
def test_loras_go_on_after_the_turbo_one(name):
    graph = _build(name, loras=[{"name": "a.safetensors", "strength": 0.8},
                                {"name": "b.safetensors", "strength": 0.5}])
    second = graph[graph["6"]["inputs"]["model"][0]]["inputs"]
    assert second["lora_name"] == "b.safetensors" and second["strength_model"] == 0.5
    first = graph[second["model"][0]]["inputs"]
    assert first["lora_name"] == "a.safetensors" and first["model"] == ["5", 0]
    assert graph["5"]["inputs"]["strength_model"] == 1


def test_text_to_video_takes_its_proportions_from_the_aspect():
    graph = _build("text_to_video", aspect="9:16 (Portrait Widescreen)")
    assert graph["35"]["inputs"]["aspect_ratio"] == "9:16 (Portrait Widescreen)"
    assert "first_frame" not in graph["15"]["inputs"]


def test_every_file_is_pinned_to_a_revision_with_its_hash():
    config = json.loads((DIR / "comfyforge.json").read_text(encoding="utf-8"))
    assert len(config["models"]) == 5 and config["nodes"] == []
    for model in config["models"]:
        assert re.search(r"/resolve/[0-9a-f]{40}/", model["url"]), model["url"]
        assert re.fullmatch(r"[0-9a-f]{64}", model["sha256"])
    assert any(m["url"].endswith("/" + OWN) for m in config["models"])
    names = {m["url"].rsplit("/", 1)[1] for m in config["models"]}
    for name in workflow_mod_names():
        assert name in names, name


def workflow_mod_names():
    """Every file a loader in the graphs asks for."""
    keys = ("unet_name", "clip_name", "vae_name", "lora_name")
    found = set()
    for name in _pkg().workflows():
        for node in _graph(name).values():
            found.update(v for k, v in node["inputs"].items() if k in keys)
    return found


def test_the_prompt_is_in_the_models_own_fields():
    """MiniMax's prompt guide (docs/VIDEO_PROMPT_WRITING_GUIDE_base_en.md): N/A for no music.
    A scene's style goes in the description, not after the music."""
    from arthouse import scenes
    pkg = _pkg()
    order = [pkg.guide.text.index(f) for f in ("integrated_multimodal_description: [Shot 1]",
                                          "overall_soundscape: Rain", "non_diegetic_music: N/A")]
    assert order == sorted(order)
    before = pkg.timeline.words_before
    fields = "overall_soundscape: Rain.\n\nnon_diegetic_music: N/A"
    assert scenes.with_words(f"d: [Shot 1] She waves.\n\n{fields}", "Watercolor", before) == \
        f"d: [Shot 1] She waves. Watercolor\n\n{fields}"
    assert scenes.with_words("She waves", "Watercolor", before) == "She waves. Watercolor"
    assert scenes.with_words("", "Watercolor", before) == "Watercolor"


def test_the_chat_is_told_there_is_no_clip_shorter_than_5_s():
    from arthouse import server
    pkg = _pkg()
    facts = server._video_facts(pkg, list(pkg.workflows()))
    assert "No clip shorter than 5 s." in facts
    wan = load_package(PROJECT_ROOT / "models" / "wan22")
    assert "shorter" not in server._video_facts(wan, list(wan.workflows()))


def test_a_scene_block_with_one_picture_at_both_ends_is_the_loop():
    from arthouse import scenes
    scene = scenes.Scene.model_validate({"id": "s", "model": "h3", "blocks": [
        {"id": "a", "kind": "gen", "start": "i1", "end": "i1", "prompt": "x", "seconds": 5},
        {"id": "b", "kind": "gen", "start": "i1", "end": "i2", "prompt": "x", "seconds": 5,
         "joined": False}]})
    assert [p["op"] for p in scenes.plans(scene, _pkg())] == ["loop", "first_last"]


def test_image_at_guides_one_frame_inside_the_clip_and_no_other():
    graph = _build("image_at", position=0.4, seconds=7)
    assert "first_frame" not in graph["15"]["inputs"] and "last_frame" not in graph["15"]["inputs"]
    guides = [n for n in graph.values() if n["class_type"] == "MiniMaxH3AddGuide"]
    assert len(guides) == 1 and guides[0]["inputs"]["image"] == ["31", 0]
    assert guides[0]["inputs"]["frame_idx"] == ["41", 1]
    assert graph["6"]["inputs"]["conditioning"] == ["42", 0]
    where = graph["41"]["inputs"]
    assert where["values.a"] == ["40", 0] and where["values.b"] == ["13", 0]
    assert graph["40"]["inputs"]["value"] == 0.4 and graph["13"]["inputs"]["value"] == 7
    _check_the_frame_is_inside(where["expression"], 5, 15)


def _check_the_frame_is_inside(expression, shortest, longest):
    for seconds in (shortest, longest):
        for position in (0.1, 0.5, 0.9):
            frame = eval(expression, {}, {"a": position, "b": seconds})
            assert 0 < frame < seconds * 24
            assert abs(frame / 24 - position * seconds) <= 0.5 / 24 + 1e-9


@pytest.mark.parametrize("package", ["h3", "ltx25"])
def test_image_at_takes_a_position_inside_the_clip(package):
    spec = workflow_mod.inputs_of(load_package(DIR.parent / package), "image_at")["position"]
    assert (spec.default, spec.min, spec.max) == (0.5, 0.1, 0.9)


@pytest.mark.parametrize("name", ALL)
def test_a_checkpoint_with_its_own_turbo_runs_without_the_lora(name):
    graph = _build(name, speed_lora=0, steps=10, sampler="lcm")
    assert "5" not in graph
    assert graph["6"]["inputs"]["model"] == graph["8"]["inputs"]["model"]
    assert graph["8"]["inputs"]["steps"] == 10 and graph["8"]["inputs"]["scheduler"] == "simple"
    assert graph["7"]["inputs"]["sampler_name"] == "lcm"


def test_many_steps_want_the_turbo_off():
    cap = _pkg().params["steps"].cap
    assert (cap.max, cap.param, cap.value) == (12, "speed_lora", 0)
    assert _build("text_to_video", steps=30, speed_lora=0)["8"]["inputs"]["steps"] == 30
