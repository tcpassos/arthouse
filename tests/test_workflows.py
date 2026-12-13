"""The package contract for a workflow that `run_workflow` runs."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from arthouse.modelpkg import PackageError, load_package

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
    assert list(pkg.workflows()) == ["image_to_video", "extend"]
    assert list(workflow_mod.inputs_of(pkg, "extend")) == [
        "prompt", "seed", "model_high", "model_low", "steps", "high_steps", "shift",
        "sampler", "scheduler", "speed_lora", "video", "add_seconds"]
    graph = workflow_mod.build(pkg, "image_to_video", {
        "prompt": "it walks", "seed": 5, "steps": 6, "shift": 8.0, "seconds": 3}, {"image": "a.png"})
    assert graph["9"]["inputs"]["text"] == "it walks" and graph["22"]["inputs"]["value"] == 6
    assert (graph["5"]["inputs"]["shift"], graph["6"]["inputs"]["shift"]) == (8.0, 8.0)
    assert graph["17"]["inputs"]["steps"] == graph["18"]["inputs"]["steps"] == ["22", 0]
    assert graph["17"]["inputs"]["end_at_step"] == graph["18"]["inputs"]["start_at_step"] == ["24", 1]
    assert graph["14"]["inputs"]["value"] == 3
    assert len(pkg.guide) < 4096
