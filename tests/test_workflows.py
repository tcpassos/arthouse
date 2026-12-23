"""The package contract for a workflow that `run_workflow` runs."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from arthouse.modelpkg import PackageError, load_package
from arthouse.render import workflow as workflow_mod
from arthouse.render.generate import Generation

I2V = {
    "1": {"class_type": "Loader", "inputs": {"unet_name": "hi"}},
    "2": {"class_type": "Loader", "inputs": {"unet_name": "lo"}},
    "3": {"class_type": "Text", "inputs": {"text": ""}},
    "4": {"class_type": "Sampler", "inputs": {"seed": 0, "steps": 4, "model": ["1", 0]}},
    "5": {"class_type": "Sampler", "inputs": {"steps": 4, "model": ["2", 0]}},
    "6": {"class_type": "LoadImage", "inputs": {"image": ""}},
    "7": {"class_type": "Length", "inputs": {"value": 5}},
    "9": {"class_type": "SaveVideo", "inputs": {"video": ["5", 0]}},
}
#: A workflow with no sampler: none of the package's recipe values apply to it.
SMOOTH = {
    "1": {"class_type": "LoadVideo", "inputs": {"file": ""}},
    "9": {"class_type": "SaveVideo", "inputs": {"video": ["1", 0]}},
}

MANIFEST = """
name: clips
params:
  model_high: {slot: "1.unet_name", default: hi.safetensors}
  steps: {slot: ["4.steps", "5.steps"], default: 4, min: 2, max: 12}
  sampler: {slot: {class_type: Text, input: text}, default: euler, allowed: [euler, uni_pc]}
operations:
  image_to_video:
    workflow: i2v.json
    description: A clip that starts at an image.
    slots: {positive: "3.text", seed: "4.seed"}
    params:
      image: {slot: "6.image", type: image, required: true}
      seconds: {slot: "7.value", default: 5, min: 1, max: 5, help: Up to 5 seconds a call.}
    output: {node: "9", type: video}
  smooth:
    workflow: smooth.json
    params:
      video: {slot: "1.file", type: video, required: true, max_seconds: 30, fps: 16}
    output: {node: "9", type: video}
"""


def _load(tmp_path: Path, manifest: str = MANIFEST):
    root = tmp_path / "clips"
    root.mkdir(parents=True, exist_ok=True)
    (root / "model.yaml").write_text(manifest, encoding="utf-8")
    (root / "guide.md").write_text("# Clips guide.", encoding="utf-8")
    (root / "i2v.json").write_text(json.dumps(I2V), encoding="utf-8")
    (root / "smooth.json").write_text(json.dumps(SMOOTH), encoding="utf-8")
    return load_package(root)


def test_a_package_with_no_generate_loads(tmp_path):
    pkg = _load(tmp_path)
    assert list(pkg.workflows()) == ["image_to_video", "smooth"]
    op = pkg.workflows()["image_to_video"]
    assert op.output.node == "9" and op.sizes == {}
    assert op.params["image"].type == "image" and op.params["image"].required
    assert op.params["seconds"].type == "int"
    assert pkg.params["sampler"].type == "text"


def test_a_package_param_applies_where_its_node_is(tmp_path):
    pkg = _load(tmp_path)
    assert list(pkg.workflow_params("image_to_video")) == [
        "model_high", "steps", "sampler", "image", "seconds"]
    assert list(pkg.workflow_params("smooth")) == ["video"]


@pytest.mark.parametrize("old, new, fragment", [
    ('output: {node: "9", type: video}\n  smooth', 'output: {node: "99", type: video}\n  smooth',
     "output node '99' is not in the workflow"),
    ('    output: {node: "9", type: video}\n  smooth', "  smooth", "needs an 'output'"),
    ("seconds: {slot", "seed: {slot", "'seed' is an input of run_workflow itself"),
    ('seconds: {slot: "7.value"', 'steps: {slot: "7.value"', "also a param of the package"),
    ('["4.steps", "5.steps"]', '["4.steps", "5.cfg"]', "has no input 'cfg'"),
    ('model_high: {slot: "1.unet_name"', 'model_high: {slot: "50.unet_name"',
     "its slot is in no workflow"),
    ("model_high: {slot: \"1.unet_name\", ", "model_high: {", "param 'model_high' needs a 'slot'"),
    ("type: image, required: true", "required: true", "needs a 'type'"),
    ("type: image, required: true", "type: image, default: a.png", "takes no 'default'"),
    ("default: 5, min: 1, max: 5", "default: 5, type: text", "is not of type 'text'"),
    ("default: 5, min: 1, max: 5", "default: 9, min: 1, max: 5", "outside 'min' and 'max'"),
    ("default: 5, min: 1, max: 5", "default: 5, required: true", "cannot be 'required'"),
    ("default: euler, allowed", "default: karras, allowed", "not among 'allowed'"),
    ("default: 4, min: 2, max: 12", "default: 4, max_seconds: 3", "are for a param of type video"),
    ("default: 4, min: 2, max: 12", "default: 4, allowed: [a]", "for a param of type text"),
])
def test_a_broken_workflow_fails_at_load(tmp_path, old, new, fragment):
    assert old in MANIFEST
    with pytest.raises(PackageError) as exc:
        _load(tmp_path, MANIFEST.replace(old, new))
    assert fragment in str(exc.value)


GENERATE = """
  generate:
    workflow: i2v.json
    slots: {positive: "3.text", seed: "4.seed", width: "7.value", height: "7.value"}
    params:
      cfg: {slot: "4.steps", default: 4}
    sizes: {square: [64, 64]}
"""


def test_image_and_video_live_in_one_package(tmp_path):
    pkg = _load(tmp_path, MANIFEST + GENERATE)
    assert list(pkg.workflows()) == ["image_to_video", "smooth"]
    assert pkg.operation("generate").params["cfg"].coerce(6.0) == 6


@pytest.mark.parametrize("old, new, fragment", [
    ("    sizes: {square: [64, 64]}\n", "", "at least one entry in 'sizes'"),
    ("seed: \"4.seed\", width", "width", "missing required slot(s): seed"),
    ("cfg: {slot: \"4.steps\", default: 4}", "cfg: {slot: \"4.steps\", type: int}",
     "param 'cfg' needs a 'slot' and a text or number 'default'"),
    ("    sizes:", "    output: {node: \"9\", type: video}\n    sizes:",
     "'output' is for a workflow other than 'generate'"),
])
def test_generate_keeps_its_own_rules(tmp_path, old, new, fragment):
    assert old in GENERATE
    with pytest.raises(PackageError) as exc:
        _load(tmp_path, MANIFEST + GENERATE.replace(old, new))
    assert fragment in str(exc.value)


def test_wan22_as_shipped():
    """The shipped video package: what each workflow takes, and a graph that keeps
    the steps and their split inside itself."""
    from arthouse.render import workflow as workflow_mod
    from arthouse.settings import PROJECT_ROOT

    pkg = load_package(PROJECT_ROOT / "models" / "wan22")
    assert list(pkg.workflows()) == [
        "image_to_video", "extend", "loop", "first_last", "extend_svi"]
    assert list(workflow_mod.inputs_of(pkg, "extend")) == [
        "prompt", "negative_prompt", "seed", "model_high", "model_low", "steps", "high_steps",
        "shift", "sampler", "scheduler", "cfg", "nag", "speed_lora", "video", "add_seconds",
        "motion"]
    graph = workflow_mod.build(pkg, "image_to_video", {
        "prompt": "it walks", "seed": 5, "steps": 6, "shift": 8.0, "seconds": 3}, {"image": "a.png"})
    assert graph["9"]["inputs"]["text"] == "it walks" and graph["22"]["inputs"]["value"] == 6
    assert (graph["5"]["inputs"]["shift"], graph["6"]["inputs"]["shift"]) == (8.0, 8.0)
    assert graph["17"]["inputs"]["steps"] == graph["18"]["inputs"]["steps"] == ["22", 0]
    assert graph["17"]["inputs"]["end_at_step"] == graph["18"]["inputs"]["start_at_step"] == ["24", 1]
    assert graph["14"]["inputs"]["value"] == 3
    assert len(pkg.guide) < 4096


def test_wan22_loop_ends_where_it_starts():
    """loop puts the one image at both ends and leaves the repeated last frame out;
    first_last fits the end image to the first image's size."""
    from arthouse.render import workflow as workflow_mod

    for pkg in (_wan22(), _wan22().single_form()):
        graph = workflow_mod.build(pkg, "loop", {"prompt": "hair in the wind", "seconds": 4}, {})
        flf = graph["16"]
        assert flf["class_type"] == "WanFirstLastFrameToVideo"
        assert flf["inputs"]["start_image"] == flf["inputs"]["end_image"] == ["12", 0]
        assert graph["62"]["inputs"]["expression"] == "a * 16"  # 4 s: 64 of 65 frames
        assert graph["63"]["inputs"] == {"image": ["19", 0], "batch_index": 0, "length": ["62", 1]}
        assert graph["20"]["inputs"]["images"] == ["63", 0]
        assert graph["14"]["inputs"]["value"] == 4

        graph = workflow_mod.build(pkg, "first_last", {"prompt": "she stands up"}, {})
        assert graph["16"]["inputs"]["start_image"] == ["12", 0]
        assert graph["16"]["inputs"]["end_image"] == ["65", 0]
        scale = graph["65"]["inputs"]
        assert (scale["image"], scale["width"], scale["height"], scale["crop"]) == (
            ["64", 0], ["13", 0], ["13", 1], "center")
        assert graph["20"]["inputs"]["images"] == ["19", 0]
        # 720 reaches the image's size the same way as in image_to_video
        graph = workflow_mod.build(pkg, "loop", {"prompt": "x", "resolution": 720}, {})
        assert graph["60"]["inputs"]["value"] == 720 and graph["12"]["inputs"]["megapixels"] == ["61", 0]
        graph = workflow_mod.build(pkg, "first_last", {"prompt": "x", "resolution": 720}, {})
        assert graph["60"]["inputs"]["value"] == 720 and graph["12"]["inputs"]["megapixels"] == ["61", 0]
        assert graph["65"]["inputs"]["width"] == ["13", 0] and graph["13"]["inputs"]["image"] == ["12", 0]
    specs = workflow_mod.inputs_of(_wan22(), "first_last")
    assert specs["end_image"].required and specs["end_image"].type == "image"
    assert workflow_mod.inputs_of(_wan22(), "loop")["seconds"].min == 3


def test_first_last_takes_two_different_images():
    """first_last refuses one image at both ends, and does not fill end_image with
    the image the call already names."""
    from arthouse.render import workflow as workflow_mod
    from arthouse.render.generate import Generation

    def picture(gid):
        return Generation(id=gid, model="anima", operation="generate", status="done",
                          prompt="", seed=0, size="", prompt_id="p", width=576, height=736,
                          images=[f"/x/{gid}.png"])

    pkg = _wan22()

    def run(inputs, recent):
        try:
            return workflow_mod.check(pkg, "first_last", {"prompt": "she stands", **inputs},
                                      lookup=picture, recent=lambda _kind: recent)[0], []
        except workflow_mod.InputProblems as exc:
            return None, exc.problems

    values, _ = run({"image": "g1", "end_image": "g2"}, [])
    assert (values["image"], values["end_image"]) == ("g1", "g2")
    _, problems = run({"image": "g1", "end_image": "g1"}, [])
    assert "two different ones" in problems[0]
    _, problems = run({"image": "g1"}, ["g1"])
    assert problems == ["end_image is required: " + problems[0].split(": ", 1)[1]]
    assert "Ask the person" not in problems[0] and "of its own" in problems[0]


def _wan22():
    from arthouse.settings import PROJECT_ROOT
    return load_package(PROJECT_ROOT / "models" / "wan22")


def _chain(graph: dict, node: str) -> list[tuple[str, float]]:
    """The LoRAs on the way into one node's model input, nearest last."""
    found = []
    link = graph[node]["inputs"]["model"]
    while graph[link[0]]["class_type"] == "LoraLoaderModelOnly":
        inputs = graph[link[0]]["inputs"]
        found.insert(0, (inputs["lora_name"], inputs["strength_model"]))
        link = inputs["model"]
    return found


def test_the_other_half_of_a_lora_is_found_by_its_name():
    from arthouse.render import library

    files = ["anime_v2_high.safetensors", "anime_v2_low.safetensors", "glow.safetensors",
             "Zoom-HighNoise.safetensors", "sub/dolly_LOW.safetensors", "sub/dolly_HIGH.safetensors"]

    def one(name):
        items, notes, problems = library.pair([{"name": name, "strength": 0.8}], files)
        return items[0], notes, problems

    item, notes, _ = one("anime_v2_low.safetensors")  # either half names the pair
    assert item == {"name": "anime_v2_high.safetensors", "strength": 0.8,
                    "low": "anime_v2_low.safetensors"}
    assert notes == ["LoRA applied as a pair: anime_v2_high.safetensors and anime_v2_low.safetensors"]
    assert one("sub/dolly_HIGH.safetensors")[0]["low"] == "sub/dolly_LOW.safetensors"
    item, notes, _ = one("Zoom-HighNoise.safetensors")  # says high, and has no low
    assert library.sides(item) == ("Zoom-HighNoise.safetensors", None)
    assert "high-noise model only" in notes[0]
    item, notes, _ = one("glow.safetensors")  # says neither: both models
    assert library.sides(item) == ("glow.safetensors", "glow.safetensors") and not notes
    given = {"name": "a.safetensors", "strength": 1.0, "low": "b.safetensors"}
    assert library.pair([given], files) == ([given], [], [])
    _, _, problems = library.pair([{"name": "x_high.safetensors", "strength": 1.0}],
                                  ["x_high.safetensors", "x_low.safetensors", "x_Low.safetensors"])
    assert "more than one possible other half" in problems[0]


def test_wan22_takes_loras_after_the_speed_lora_on_each_model():
    from arthouse.render import workflow as workflow_mod

    pkg = _wan22()
    files = {"loras": ["anime_high.safetensors", "anime_low.safetensors", "glow.safetensors"]}
    from arthouse.render import library

    items, notes, problems = library.pair(
        [{"name": "anime_high.safetensors", "strength": 0.6},
         {"name": "glow.safetensors", "strength": 1.0}], files["loras"])
    assert not problems and len(notes) == 1
    for name in ("image_to_video", "extend"):
        graph = workflow_mod.build(pkg, name, {"prompt": "it walks", "loras": items}, {})
        high, low = _chain(graph, "5"), _chain(graph, "6")
        assert [n for n, _ in high[1:]] == ["anime_high.safetensors", "glow.safetensors"]
        assert [n for n, _ in low[1:]] == ["anime_low.safetensors", "glow.safetensors"]
        assert high[1][1] == low[1][1] == 0.6
        assert "lightx2v" in high[0][0] and "lightx2v" in low[0][0]  # the speed LoRA stays first
    plain = workflow_mod.build(pkg, "extend", {"prompt": "it walks"}, {})
    assert len(_chain(plain, "5")) == 1


def test_a_lora_input_is_checked_like_any_other():
    from arthouse.render import workflow as workflow_mod

    pkg = _wan22()

    def check(loras, files=None):
        try:
            return workflow_mod.check(pkg, "image_to_video", {"prompt": "p", "loras": loras},
                                      lookup=lambda _id: None, recent=lambda _kind: [],
                                      files=files)
        except workflow_mod.InputProblems as exc:
            return exc.problems

    problems = check([{"name": "a.safetensors"}] * 5)
    assert any("at most 4" in line for line in problems)
    assert any("'name'" in line for line in check([{"strength": 1}]))
    problems = check([{"name": "a_low.safetensors", "bogus": 1}],
                     {"loras": ["a_low.safetensors", "a_high.safetensors"]})
    # The image is still missing, so the call is refused; the pair is not the reason.
    assert all(line.startswith("image") for line in problems)
    info = {"LoraLoaderModelOnly": {"input": {"required": {
        "lora_name": [["x.safetensors"], {}]}}}}
    assert workflow_mod.offered(pkg, info) == {"loras": ["x.safetensors"]}
    lacking = workflow_mod.missing(pkg, "image_to_video", info,
                                   {"prompt": "p", "loras": [{"name": "gone.safetensors", "strength": 1.0}]})
    assert {"node": "LoraLoaderModelOnly", "input": "lora_name",
            "value": "gone.safetensors"} in lacking["values"]


def test_extend_continues_with_what_made_the_clip():
    from arthouse.render import workflow as workflow_mod
    from arthouse.render.generate import Generation

    pkg = _wan22()
    lora = {"name": "anime_high.safetensors", "strength": 0.6, "low": "anime_low.safetensors"}
    clip = Generation(id="v1", model="wan22", operation="image_to_video",
                      workflow="image_to_video", status="done", prompt="p", seed=1, size="", prompt_id="x",
                      width=0, height=0, images=["/x/v1.mp4"], duration_seconds=5.0, fps=16.0,
                      params={"steps": 6, "shift": 5.0, "loras": [lora],
                              "model_high": "SmoothMix_High.safetensors"})

    def check(**inputs):
        return workflow_mod.check(pkg, "extend", {"prompt": "next", "video": "v1", **inputs},
                                  lookup=lambda _id: clip, recent=lambda _kind: [])

    values, notes = check()
    assert values["steps"] == 6 and values["loras"] == [lora]
    assert values["model_high"] == pkg.params["model_high"].default  # the file in use stays
    assert any("continues with what made v1: loras, steps 6" in note for note in notes)
    assert any("was made with SmoothMix_High.safetensors" in note for note in notes)
    values, notes = check(loras=[], steps=4)  # the call says otherwise
    assert "loras" not in values and values["steps"] == 4
    assert not any("continues with" in note for note in notes)


def test_video_finishing_as_shipped():
    """The package of workflows that take a finished video: no prompt, no seed."""
    from arthouse.render import workflow as workflow_mod
    from arthouse.settings import PROJECT_ROOT

    pkg = load_package(PROJECT_ROOT / "models" / "video")
    assert list(workflow_mod.inputs_of(pkg, "interpolate")) == ["video", "multiplier", "model"]
    assert {name: list(workflow_mod.inputs_of(pkg, name)) for name in pkg.workflows()} == {
        "interpolate": ["video", "multiplier", "model"], "upscale": ["seed", "video", "scale"],
        "trim": ["video", "start", "seconds"], "join": ["first", "second"],
        "upscale_anime": ["video", "scale"]}
    anime = workflow_mod.build(pkg, "upscale_anime", {"video": "v1", "scale": 1.5}, {"video": "v.mp4"})
    # Twice as large by the upscaler, then down to the scale asked.
    assert anime["8"]["inputs"]["value"] == 1.5 and anime["1"]["inputs"]["file"] == "v.mp4"
    assert anime["5"]["inputs"]["expression"] == "a / 2"
    assert anime["6"]["inputs"]["resize_type.multiplier"] == ["5", 0]
    up = workflow_mod.build(pkg, "upscale", {"video": "v1", "scale": 1.5, "seed": 9}, {"video": "v.mp4"})
    assert up["16"]["inputs"]["value"] == 1.5 and up["10"]["inputs"]["seed"] == 9
    assert up["3"]["inputs"]["resize_type.multiplier"] == ["16", 0]
    cut = workflow_mod.build(pkg, "trim", {"video": "v1", "start": 1.0, "seconds": 2.5}, {"video": "v.mp4"})
    assert (cut["2"]["inputs"]["start_time"], cut["2"]["inputs"]["duration"]) == (1.0, 2.5)
    both = workflow_mod.build(pkg, "join", {"first": "a", "second": "b"},
                              {"first": "a.mp4", "second": "b.mp4"})
    assert (both["1"]["inputs"]["file"], both["2"]["inputs"]["file"]) == ("a.mp4", "b.mp4")

    from arthouse.render.generate import Generation

    def clip(gid, width, fps):
        return Generation(id=gid, model="wan22", operation="x", workflow="x", status="done",
                          prompt="", seed=0, size="", prompt_id="p", width=width, height=736,
                          images=[f"/x/{gid}.mp4"], duration_seconds=2.0, fps=fps)

    clips = {"a": clip("a", 576, 16.0), "b": clip("b", 576, 16.0), "big": clip("big", 1152, 16.0)}

    def joined(second):
        return workflow_mod.check(pkg, "join", {"first": "a", "second": second},
                                  lookup=clips.get, recent=lambda _kind: [])

    assert joined("b")[0] == {"first": "a", "second": "b"}
    with pytest.raises(workflow_mod.InputProblems) as refused:
        joined("big")
    assert "They must match" in refused.value.problems[0]
    graph = workflow_mod.build(pkg, "interpolate", {"video": "v1", "multiplier": 3},
                               {"video": "v.mp4"})
    assert graph["1"]["inputs"]["file"] == "v.mp4" and graph["6"]["inputs"]["value"] == 3
    # The new frame rate is the video's own times the multiplier, worked out in the graph.
    assert graph["7"]["inputs"]["fps"] == ["5", 0] and graph["5"]["inputs"]["values.a"] == ["2", 2]
    oi = {"LoadVideo": {"input": {"required": {"file": ["COMBO", {"options": []}]}}},
          "FrameInterpolationModelLoader": {"input": {"required": {"model_name": ["COMBO", {"options": []}]}}},
          **{name: {} for name in ("GetVideoComponents", "PrimitiveInt", "FrameInterpolate",
                                   "ComfyMathExpression", "CreateVideo", "SaveVideo")}}
    lacking = workflow_mod.missing(pkg, "interpolate", oi)
    assert lacking == {"values": [{"node": "FrameInterpolationModelLoader",
                                   "input": "model_name", "value": "rife_v4.26.safetensors"}]}


def test_an_int_param_can_take_only_listed_values():
    from arthouse.modelpkg import ParamSpec
    from arthouse.render.workflow import describe, value_of
    spec = ParamSpec(slot="1.value", default=480, allowed=[480, 720])
    assert spec.type == "int"
    assert value_of("resolution", spec, 720) == (720, None)
    assert value_of("resolution", spec, "720") == (720, None)
    with pytest.raises(ValueError, match="one of 480, 720"):
        value_of("resolution", spec, 600)
    assert describe("resolution", spec) == "resolution: one of 480, 720, default 480"
    for bad in ({"default": 480, "allowed": ["480"]}, {"default": 1.0, "allowed": [1]},
                {"default": 480, "allowed": [True]}, {"default": 600, "allowed": [480, 720]}):
        with pytest.raises(ValueError):
            ParamSpec(slot="1.value", **bad)


def test_wan22_natural_motion_runs_the_high_model_without_the_speed_lora():
    """motion natural is a recipe chosen by name: the high-noise speed LoRA off, cfg 2
    on that model only, 6 of 10 steps; fast leaves the recipe as it is."""
    from arthouse.render import workflow as workflow_mod

    pkg = _wan22()
    graph = workflow_mod.build(pkg, "image_to_video", {"prompt": "it walks", "motion": "natural"},
                               {"image": "a.png"})
    assert graph["3"]["inputs"]["strength_model"] == 0.0
    assert graph["4"]["inputs"]["strength_model"] == 1.0
    assert (graph["17"]["inputs"]["cfg"], graph["18"]["inputs"]["cfg"]) == (2.0, 1.0)
    assert (graph["22"]["inputs"]["value"], graph["23"]["inputs"]["value"]) == (10, 6)
    graph = workflow_mod.build(pkg, "image_to_video", {"prompt": "it walks", "motion": "fast"},
                               {"image": "a.png"})
    assert graph["3"]["inputs"]["strength_model"] == 1.0
    assert (graph["22"]["inputs"]["value"], graph["17"]["inputs"]["cfg"]) == (4, 1.0)


def test_wan22_first_last_end_similar_lets_the_end_image_go_after_the_first_step(tmp_path):
    """Both samplers read the end image's conditioning up to node 86's share of the
    schedule and the start image's alone after it, one value for both edges so no step
    is left without one. exact: 1.0 (the end image all the way, as before); similar:
    0.15 (the first of 4 steps, measured). The single form has not got the nodes."""
    from arthouse.render import workflow as workflow_mod

    pkg = _wan22()
    inputs = {"image": "a.png", "end_image": "b.png"}
    for end, share in (("exact", 1.0), ("similar", 0.15)):
        graph = workflow_mod.build(pkg, "first_last", {"prompt": "it flies", "end": end}, inputs)
        assert graph["86"]["inputs"]["value"] == share
        for sampler in ("17", "18"):
            assert (graph[sampler]["inputs"]["positive"], graph[sampler]["inputs"]["negative"]) == (
                ["82", 0], ["85", 0])
            assert graph[sampler]["inputs"]["latent_image"] in (["16", 2], ["17", 0])
        for with_end, without, combined, out in (("80", "81", "82", 0), ("83", "84", "85", 1)):
            assert graph[with_end]["inputs"] == {"conditioning": ["16", out], "start": 0.0,
                                                 "end": ["86", 0]}
            assert graph[without]["inputs"] == {"conditioning": ["70", out], "start": ["86", 0],
                                                "end": 1.0}
            assert graph[combined]["inputs"] == {"conditioning_1": [with_end, 0],
                                                 "conditioning_2": [without, 0]}
        start_only = graph["70"]["inputs"]
        assert start_only["start_image"] == ["12", 0] and "end_image" not in start_only
        assert all(start_only[k] == graph["16"]["inputs"][k] for k in ("width", "height", "length"))
    image, end_image = (Generation(id=name, model="krea2", operation="generate", status="done",
                                   prompt_id="p", size="", prompt="x", seed=1, width=544,
                                   height=784, images=[str(tmp_path / f"{name}.png")])
                        for name in ("img", "end"))
    base = {"prompt": "it flies", "image": "img", "end_image": "end"}
    values, _ = _check(pkg, "first_last", {**base, "end": "similar"}, [image, end_image])
    assert values["end"] == "similar"
    values, _ = _check(pkg.single_form(), "first_last", base, [image, end_image])
    assert values["end"] == "exact"
    with pytest.raises(workflow_mod.InputProblems) as exc:
        _check(pkg.single_form(), "first_last", {**base, "end": "similar"}, [image, end_image])
    assert any("not available with the checkpoint in use" in p for p in exc.value.problems)


def _check(pkg, name, inputs, gens=()):
    from arthouse.render import workflow as workflow_mod
    found = {gen.id: gen for gen in gens}
    return workflow_mod.check(pkg, name, inputs, lookup=found.get, recent=lambda kind: [])


def test_wan22_natural_motion_refuses_what_it_cannot_go_with(tmp_path):
    from arthouse.render import workflow as workflow_mod

    pkg = _wan22()
    image = Generation(id="img", model="krea2", operation="generate", status="done", prompt_id="p", size="",
                       prompt="x", seed=1, width=544, height=784, images=[str(tmp_path / "a.png")])
    base = {"prompt": "it walks", "image": "img", "motion": "natural"}
    values, _ = _check(pkg, "image_to_video", base, [image])
    assert values["motion"] == "natural"
    with pytest.raises(workflow_mod.InputProblems) as exc:
        _check(pkg, "image_to_video", {**base, "steps": 6, "cfg": 3.0}, [image])
    assert "motion natural sets cfg, steps itself" in exc.value.problems[0]
    with pytest.raises(workflow_mod.InputProblems) as exc:
        _check(pkg, "image_to_video", {**base, "speed_lora": 0.0}, [image])
    assert any("does not go with speed_lora 0.0" in p for p in exc.value.problems)
    with pytest.raises(workflow_mod.InputProblems) as exc:
        _check(pkg.single_form(), "image_to_video", base, [image])
    assert any("not available with the checkpoint in use" in p for p in exc.value.problems)


def test_wan22_extend_keeps_the_motion_of_the_clip_it_continues(tmp_path):
    pkg = _wan22()
    clip = Generation(id="clip", model="wan22", operation="image_to_video",
                      workflow="image_to_video", status="done", prompt_id="p", size="", prompt="x", seed=1,
                      images=[str(tmp_path / "a.mp4")], params={"motion": "natural", "steps": 8},
                      duration_seconds=5.06, fps=16.0, width=544, height=784)
    values, notes = _check(pkg, "extend", {"prompt": "on", "video": "clip"}, [clip])
    assert values["motion"] == "natural"
    assert any("motion natural" in note for note in notes)
    assert "steps" not in values and not any("steps 8" in note for note in notes)
    values, _ = _check(pkg, "extend", {"prompt": "on", "video": "clip", "motion": "fast"}, [clip])
    assert values["motion"] == "fast"


def test_wan22_natural_motion_sent_again_and_what_it_offers(tmp_path):
    """A failed natural call sent again (call_of carries every default) still runs and
    keeps no steps of its own."""
    pkg = _wan22()
    image = Generation(id="img", model="krea2", operation="generate", status="done", prompt_id="p",
                       size="", prompt="x", seed=1, width=544, height=784,
                       images=[str(tmp_path / "a.png")])
    first, _ = _check(pkg, "image_to_video", {"prompt": "go", "image": "img", "motion": "natural"},
                      [image])
    assert "steps" not in first and "high_steps" not in first and first["cfg"] == 1.0
    again, _ = _check(pkg, "image_to_video", {**first, "prompt": "go"}, [image])
    assert again == first


@pytest.mark.parametrize("name", ["h3", "ltx25", "wan22"])
def test_the_larger_size_a_package_offers_is_one_its_workflows_take(name):
    pkg = load_package(Path(__file__).parents[1] / "models" / name)
    key, larger = pkg.draft.size_param, pkg.draft.larger
    assert larger > pkg.timeline.size_default and pkg.draft.larger_times
    specs = [inputs[key] for inputs in (workflow_mod.inputs_of(pkg, w) for w in pkg.workflows())
             if key in inputs]
    assert specs
    for spec in specs:
        assert larger in spec.allowed if spec.allowed else larger <= spec.max


def test_a_larger_size_is_priced_from_the_draft_s_own_size_only():
    from arthouse import scene_server, server
    pkg = load_package(Path(__file__).parents[1] / "models" / "h3")
    assert server.larger_size(pkg, 0.4) == ("megapixels", 1.0, 3)
    assert server.larger_size(pkg, 0.2) == ("megapixels", 1.0, None)
    assert server.larger_size(pkg, 1.0) is None and server.larger_size(pkg, None) is None
    draft, large = (scene_server._typical_seconds("h3", "image_to_video", 10, size, history=False)
                    for size in (0.4, 1.0))
    assert large == 3 * draft
