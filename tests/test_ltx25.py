"""The ltx25 package: its workflows, the distilled LoRA for a dev checkpoint,
and other checkpoints (GGUF, dev) chosen with use_file."""
import json

import pytest

from arthouse import pages, profiles, server
from arthouse.modelpkg import load_package
from arthouse.render import library
from arthouse.render import workflow as workflow_mod
from arthouse.settings import PROJECT_ROOT

OWN = "ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors"
DEV = "LTX25dev-echoVid-070T30-DiT-comfy-int8.safetensors"
GGUF = "LTX25-distilled-DiT-Q8_0.gguf"
LORA = "ltx-2.5-22b-distilled-lora-450-bf16.safetensors"
MOTION = "mvmt_ltx_25_500.safetensors"


def _pkg():
    return load_package(PROJECT_ROOT / "models" / "ltx25")


def _build(name, **values):
    pkg = _pkg()
    full = {key: spec.default for key, spec in workflow_mod.inputs_of(pkg, name).items()
            if spec.default is not None}
    full.update(prompt="a dog barks", seed=3, **values)
    full.update({key: "g1" for key in ("image", "end_image", "video")
                 if key in workflow_mod.inputs_of(pkg, name)})
    return workflow_mod.build(pkg, name, full, {"image": "a.png", "end_image": "b.png",
                                                "video": "v.mp4"})


def _feeds(graph, node, key):
    return graph[node]["inputs"][key]


def test_the_workflows_and_their_inputs():
    pkg = _pkg()
    assert list(pkg.workflows()) == ["image_to_video", "text_to_video", "first_last",
                                     "image_at", "loop", "extend"]
    assert list(workflow_mod.inputs_of(pkg, "text_to_video")) == [
        "prompt", "seed", "model", "megapixels", "speed_lora", "motion_lora", "aspect",
        "seconds"]
    # extend keeps the video's size: megapixels is not one of its inputs
    assert "megapixels" not in workflow_mod.inputs_of(pkg, "extend")
    assert workflow_mod.inputs_of(pkg, "extend")["video"].fps == 24


@pytest.mark.parametrize("name", ["image_to_video", "text_to_video", "first_last", "image_at",
                                  "loop"])
def test_megapixels_reaches_the_picture_size(name):
    graph = _build(name, megapixels=0.5)
    assert graph["351"]["inputs"]["resize_type.megapixels"] == 0.5


@pytest.mark.parametrize("name", ["image_to_video", "text_to_video", "first_last", "image_at",
                                  "loop", "extend"])
def test_the_distilled_lora_is_out_of_the_graph_until_asked_for(name):
    off = _build(name)
    assert "420" not in off and "470" not in off
    assert _feeds(off, "388", "model") == _feeds(off, "391", "model") == ["384", 0]
    on = _build(name, speed_lora=1.0)
    assert on["420"]["inputs"] == {"model": ["384", 0], "lora_name": LORA, "strength_model": 1.0}
    assert _feeds(on, "388", "model") == _feeds(on, "391", "model") == ["420", 0]
    lacking = workflow_mod.missing(_pkg(), name, {"LoraLoaderModelOnly": {"input": {"required": {
        "lora_name": [["other.safetensors"], {}]}}}}, {"speed_lora": 1.0})
    assert {"node": "LoraLoaderModelOnly", "input": "lora_name", "value": LORA} in lacking["values"]


def test_a_lora_goes_on_both_passes_after_the_distilled_one():
    graph = _build("first_last", speed_lora=1.0,
                   loras=[{"name": "style.safetensors", "strength": 0.8}])
    first, second = _feeds(graph, "388", "model"), _feeds(graph, "391", "model")
    assert first == second and graph[first[0]]["inputs"]["lora_name"] == "style.safetensors"
    assert graph[first[0]]["inputs"]["model"] == ["420", 0]
    # with the distilled LoRA off, the user's LoRA reads the model itself
    graph = _build("loop", loras=[{"name": "style.safetensors", "strength": 0.8}])
    lora = _feeds(graph, "388", "model")[0]
    assert graph[lora]["inputs"]["model"] == ["384", 0] and _feeds(graph, "391", "model")[0] == lora


@pytest.mark.parametrize("name,end", [("first_last", ["423", 0]), ("loop", ["350", 0])])
def test_first_last_and_loop_guide_both_ends_in_both_passes(name, end):
    graph = _build(name)
    assert not any(n["class_type"] == "LTXVImgToVideoInplace" for n in graph.values())
    first, last = graph["424"]["inputs"], graph["425"]["inputs"]
    assert (first["frame_idx"], first["strength"], first["image"]) == (0, 0.7, ["350", 0])
    assert (last["frame_idx"], last["strength"], last["image"]) == (-1, 0.7, end)
    assert last["latent"] == ["424", 2] and first["latent"] == ["356", 0]
    assert _feeds(graph, "388", "positive") == ["425", 0]
    # the guides are cropped off before the upscaler, and again before decoding
    assert _feeds(graph, "348", "samples") == ["426", 2]
    assert graph["426"]["inputs"]["latent"] == ["367", 0]
    second = graph["427"]["inputs"], graph["428"]["inputs"]
    assert [(g["frame_idx"], g["strength"]) for g in second] == [(0, 1.0), (-1, 1.0)]
    assert second[0]["latent"] == ["348", 0] and _feeds(graph, "391", "positive") == ["428", 0]
    assert _feeds(graph, "374", "samples") == ["429", 2]
    # the guides go on the video latent, never on the combined one
    assert _feeds(graph, "377", "video_latent") == ["425", 2]
    assert _feeds(graph, "340", "video_latent") == ["428", 2]


def test_first_last_end_similar_loosens_the_end_guide_in_both_passes():
    """end similar: the end image guides both passes at 0.52 (measured: its pose and
    framing, its own details); exact keeps 0.7 then 1.0 and the start guides as they are."""
    graph = _build("first_last", end="similar")
    assert (graph["425"]["inputs"]["strength"], graph["428"]["inputs"]["strength"]) == (0.52, 0.52)
    assert (graph["424"]["inputs"]["strength"], graph["427"]["inputs"]["strength"]) == (0.7, 1.0)
    graph = _build("first_last", end="exact")
    assert (graph["425"]["inputs"]["strength"], graph["428"]["inputs"]["strength"]) == (0.7, 1.0)
    assert "end" not in workflow_mod.inputs_of(_pkg(), "loop")


def test_first_last_fits_the_end_image_to_the_first():
    graph = _build("first_last")
    scale = graph["422"]["inputs"]
    assert (scale["image"], scale["width"], scale["height"], scale["crop"]) == (
        ["421", 0], ["410", 0], ["410", 1], "center")
    assert graph["421"]["inputs"]["image"] == "b.png" and graph["395"]["inputs"]["image"] == "a.png"


def test_loop_leaves_the_last_frame_out_and_cuts_the_sound_with_it():
    graph = _build("loop", seconds=4)
    assert graph["430"]["inputs"]["expression"] == "a * b"  # 96 of 97 frames
    assert graph["431"]["inputs"] == {"image": ["374", 0], "batch_index": 0, "length": ["430", 1]}
    assert graph["433"]["inputs"]["duration"] == ["432", 0]
    assert graph["370"]["inputs"]["images"] == ["431", 0]
    assert graph["370"]["inputs"]["audio"] == ["433", 0]
    assert graph["362"]["inputs"]["value"] == 4


def test_text_to_video_takes_its_proportions_from_the_aspect():
    graph = _build("text_to_video", aspect="9:16 (Portrait Widescreen)", seconds=7)
    assert "395" not in graph and graph["434"]["inputs"]["aspect_ratio"] == "9:16 (Portrait Widescreen)"
    assert graph["351"]["inputs"]["input"] == ["435", 0]
    assert graph["435"]["inputs"]["width"] == ["434", 0]
    assert _feeds(graph, "377", "video_latent") == ["356", 0]
    assert _feeds(graph, "340", "video_latent") == ["348", 0]
    assert graph["362"]["inputs"]["value"] == 7
    with pytest.raises(workflow_mod.InputProblems):
        workflow_mod.check(_pkg(), "text_to_video", {"prompt": "x", "aspect": "5:4"},
                           lookup=lambda _id: None, recent=lambda _kind: [])


def test_extend_guides_the_new_clip_by_the_last_frames_and_adds_what_follows():
    graph = _build("extend", add_seconds=3)
    assert graph["440"]["inputs"]["file"] == "v.mp4"
    assert graph["442"]["inputs"] == {"image": ["441", 0], "batch_index": -17, "length": 17}
    assert graph["378"]["inputs"]["expression"] == "a * b + 17"  # 89 frames: 8n + 1
    for guide in ("445", "447"):
        assert (graph[guide]["inputs"]["frame_idx"], graph[guide]["inputs"]["strength"],
                graph[guide]["inputs"]["image"]) == (0, 1.0, ["442", 0])
    assert graph["449"]["inputs"]["batch_index"] == 17
    assert graph["451"]["inputs"] == {"images.image0": ["441", 0], "images.image1": ["450", 0]}
    assert graph["452"]["inputs"]["start_index"] == round(17 / 24, 6)
    assert graph["452"]["inputs"]["duration"] == ["454", 0]
    # the video's sound over silence as long as its frames, then the new sound
    assert graph["453"]["inputs"]["audio1"] == ["458", 0]
    assert graph["458"]["inputs"] == {"audio1": ["457", 0], "audio2": ["441", 1],
                                      "merge_method": "add"}
    assert graph["457"]["inputs"]["duration"] == ["456", 0]
    assert graph["456"]["inputs"]["expression"] == "a / 24"
    assert graph["456"]["inputs"]["values.a"] == ["455", 2]
    assert graph["370"]["inputs"]["images"] == ["451", 0] and graph["370"]["inputs"]["audio"] == ["453", 0]


def test_a_gguf_file_replaces_the_one_loader_both_passes_read():
    pkg = _pkg()
    graph = _build("image_to_video", model=GGUF)
    used = library.apply_loaders(graph, {"model": ([("384", "unet_name")], GGUF)},
                                 [e for e in pkg.library.values() if e.loaders])
    assert used == ["UnetLoaderGGUF"]
    assert graph["384"]["class_type"] == "UnetLoaderGGUF"
    assert graph["384"]["inputs"] == {"unet_name": GGUF}


def test_a_dev_file_asks_for_the_distilled_lora_by_its_name_and_its_page():
    specs = _pkg().params
    assert profiles.suggest(DEV, specs) == {"speed_lora": 1.0}
    assert profiles.suggest(OWN, specs) == {"speed_lora": 0.0}
    assert profiles.suggest("undistilled-q8.gguf", specs) == {"speed_lora": 1.0}
    assert profiles.suggest("device-cut.safetensors", specs) == {}
    assert pages.extract("DEV merges - bring your own LoRA.", specs)[0] == {"speed_lora": 1.0}
    assert pages.extract("This model is not distilled.", specs)[0] == {"speed_lora": 1.0}
    assert pages.extract("No need for the distilled LoRA: it is baked in.", specs)[0] == {
        "speed_lora": 0.0}
    for denied in ("You do not need the distilled LoRA.", "No need to use the distilled lora"):
        assert "speed_lora" not in pages.extract(denied, specs)[0]
    assert profiles.suggest("ltx25_devQ4.gguf", specs) == {"speed_lora": 1.0}
    assert profiles.suggest("ltx-2.5-dev-distilled-merged.safetensors", specs) == {
        "speed_lora": 0.0}


def test_wan22_still_reads_a_checkpoint_that_is_not_distilled_as_before():
    """There the speed LoRA is on by default: "dev" or "not distilled" asks nothing."""
    specs = load_package(PROJECT_ROOT / "models" / "wan22").params
    assert profiles.suggest("wan2.2_undistilled_high.safetensors", specs) == {"speed_lora": 0.0}
    assert profiles.suggest("wan22_dev_high.safetensors", specs) == {}
    assert pages.extract("This model is not distilled.", specs)[0] == {}


class _Client:
    async def model_files(self, folder):
        return {"diffusion_models": [OWN, DEV], "loras": [LORA]}.get(folder, [])


@pytest.fixture
def home(monkeypatch, tmp_path):
    monkeypatch.setenv("ARTHOUSE_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(server, "_settings", None)
    monkeypatch.setattr(server, "_packages", None)
    monkeypatch.setattr(server, "_client", lambda *_: _Client())


@pytest.mark.asyncio
async def test_choosing_a_dev_file_turns_the_distilled_lora_on_even_when_its_page_says_more(
        home, monkeypatch):
    async def page(_key):
        return {"source": "civitai", "base_model": "LTXV 2.5", "text": "Sampler: euler."}

    monkeypatch.setattr(server, "_read_page", page)
    monkeypatch.setattr(server, "_fits", lambda *_: "yes")
    out = json.loads(await server.use_file(kind="model", name=DEV, package="ltx25"))
    assert "A \"dev\" file needs `speed_lora` 1" in out["guide"]
    assert out["status"] == "ok" and out["params"].get("speed_lora") == 1.0
    pkg, name = server._workflows()["ltx25.image_to_video"]
    assert workflow_mod.inputs_of(pkg, name)["speed_lora"].default == 1.0


@pytest.mark.parametrize("name", ["image_to_video", "text_to_video", "first_last", "image_at",
                                  "loop", "extend"])
def test_the_motion_lora_is_on_the_first_pass_only(name):
    graph = _build(name, motion_lora=0.4)
    assert graph["470"]["inputs"] == {"model": ["384", 0], "strength_model": 0.4,
                                      "lora_name": MOTION}
    assert _feeds(graph, "388", "model") == ["470", 0]
    assert _feeds(graph, "391", "model") == ["384", 0]
    # with the distilled LoRA and a user's LoRA: the stack on both passes, the motion
    # LoRA after it on the first
    graph = _build(name, motion_lora=0.4, speed_lora=1.0,
                   loras=[{"name": "style.safetensors", "strength": 0.8}])
    lora = _feeds(graph, "391", "model")[0]
    assert graph[lora]["inputs"]["lora_name"] == "style.safetensors"
    assert graph[lora]["inputs"]["model"] == ["420", 0]
    assert _feeds(graph, "470", "model") == [lora, 0]
    assert _feeds(graph, "388", "model") == ["470", 0]
    # its file is asked for only when it is on
    listing = {"LoraLoaderModelOnly": {"input": {"required": {
        "lora_name": [["other.safetensors"], {}]}}}}
    want = {"node": "LoraLoaderModelOnly", "input": "lora_name", "value": MOTION}
    assert want in workflow_mod.missing(_pkg(), name, listing, {"motion_lora": 0.4})["values"]
    assert want not in workflow_mod.missing(_pkg(), name, listing, {}).get("values", [])


def test_the_motion_lora_file_is_an_optional_one_of_the_package():
    config = json.loads((PROJECT_ROOT / "models" / "ltx25" / "comfyforge.json").read_text())
    entry = [m for m in config["models"] if m.get("filename") == MOTION]
    assert entry and entry[0]["optional"] and entry[0]["category"] == "loras"


def test_every_gated_repository_is_the_repository_of_a_file_of_the_package():
    from arthouse.modelpkg import list_packages
    root = PROJECT_ROOT / "models"
    for name in list_packages(root):
        pkg = load_package(root / name)
        config = json.loads((pkg.root / pkg.requirements.comfyforge_config).read_text()) \
            if pkg.requirements and pkg.requirements.comfyforge_config else {"models": []}
        repos = {pages.hf_repo_of(m["url"]) for m in config.get("models", [])}
        assert set(pkg.gated) <= repos, name
    assert _pkg().gated == ["Lightricks/LTX-2.5"]


def test_missing_ltx_files_point_to_the_terms_page(monkeypatch):
    monkeypatch.setattr(server, "_install_unavailable", lambda: None)
    remedy = server._package_remedy(_pkg())
    assert "https://huggingface.co/Lightricks/LTX-2.5" in remedy and "HF_TOKEN" in remedy
    assert "huggingface.co" not in server._package_remedy(load_package(PROJECT_ROOT / "models" / "wan22"))


def test_image_at_guides_one_frame_inside_the_clip_in_both_passes():
    graph = _build("image_at", position=0.4, seconds=7)
    guides = {k: n["inputs"] for k, n in graph.items() if n["class_type"] == "LTXVAddGuide"}
    assert set(guides) == {"424", "427"}
    assert all(g["image"] == ["350", 0] and g["frame_idx"] == ["431", 1] for g in guides.values())
    assert (guides["424"]["strength"], guides["427"]["strength"]) == (0.7, 1.0)
    # each pass reads its own guide, cropped off after it
    assert _feeds(graph, "388", "positive") == ["424", 0]
    assert _feeds(graph, "377", "video_latent") == ["424", 2]
    assert _feeds(graph, "426", "positive") == ["424", 0]
    assert _feeds(graph, "391", "positive") == ["427", 0]
    assert _feeds(graph, "340", "video_latent") == ["427", 2]
    assert _feeds(graph, "429", "positive") == ["427", 0]
    assert _feeds(graph, "374", "samples") == ["429", 2]
    where = graph["431"]["inputs"]
    for seconds in (2, 10):
        for position in (0.1, 0.5, 0.9):
            frame = eval(where["expression"], {}, {"a": position, "b": seconds, "c": 24})
            assert 0 < frame < seconds * 24
            assert abs(frame / 24 - position * seconds) <= 0.5 / 24 + 1e-9
    assert [graph[where[f"values.{x}"][0]]["inputs"]["value"] for x in "abc"] == [0.4, 7, 24]
