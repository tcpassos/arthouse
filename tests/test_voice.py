"""The `voice` package and the ready line of speech in H3's clips: what each call is
checked for, and the graph it sends."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from arthouse import nodes, server
from arthouse.modelpkg import PackageError, load_package
from arthouse.render import slots
from arthouse.render import workflow as workflow_mod
from arthouse.render.generate import Generation

MODELS = Path(__file__).parents[1] / "models"
LINE = "Hoje o café ficou pronto."
WITH_SPEECH = ["image_to_video", "text_to_video", "first_last", "extend"]
PROMPT = f"The girl says (S1): <d>[Portuguese] {LINE}</d>"


def _gen(gen_id="a1", file="line.flac", seconds: float | None = 4.0, transcript: str | None = LINE,
         **more) -> Generation:
    return Generation(id=gen_id, model="voice", status=more.pop("status", "done"), prompt_id="p", prompt="", seed=1,
                      size="", width=more.pop("width", 0), height=0, images=[f"/x/{file}"],
                      duration_seconds=seconds, transcript=transcript, **more)


PICTURES = {"i1": _gen("i1", "a.png", None, None), "i2": _gen("i2", "b.png", None, None),
            "v1": _gen("v1", "v.mp4", 5.0, None, fps=24)}


def _check(package: str, name: str, inputs: dict, *audios: Generation, recent=()):
    known = {**PICTURES, **{one.id: one for one in audios}}
    return workflow_mod.check(load_package(MODELS / package), name, inputs, lookup=known.get,
                              recent=lambda kind: list(recent) if kind == "audio" else [])


def _h3(name: str, speech: Generation | None = None, **inputs):
    needs = {"image_to_video": {"image": "i1"}, "text_to_video": {},
             "first_last": {"image": "i1", "end_image": "i2"}, "extend": {"video": "v1"}}[name]
    given = {"prompt": PROMPT, **needs, **inputs}
    return _check("h3", name, {**given, "speech": speech.id} if speech else given,
                  *([speech] if speech else []))


def _graph(name: str, speech: bool, **values) -> dict:
    pkg = load_package(MODELS / "h3")
    files = {"image": "a.png", "end_image": "b.png", "video": "v.mp4"}
    specs = workflow_mod.inputs_of(pkg, name)
    media = {key: file for key, file in {**files, **({"speech": "l.flac"} if speech else {})}.items()
             if key in specs}
    given = {k: s.default for k, s in specs.items() if s.default is not None}
    return workflow_mod.build(pkg, name, {**given, "prompt": PROMPT, "seed": 1,
                                          **{key: "g" for key in media}, **values}, media)


# --- h3: the graph ---------------------------------------------------------------------

@pytest.mark.parametrize("name", WITH_SPEECH)
def test_without_speech_the_nodes_that_serve_it_are_not_sent(name):
    graph = _graph(name, False)
    assert graph["10"]["inputs"]["latent_image"] == ["15", 1]
    assert not {str(n) for n in range(70, 81)} & set(graph)
    assert not {"LoadAudio", "SetLatentNoiseMask"} & {n["class_type"] for n in graph.values()}
    assert "12" in graph and slots.reached(graph, "20") == set(graph)


@pytest.mark.parametrize("name", WITH_SPEECH)
def test_with_speech_the_sound_is_the_line_and_nothing_decodes_another(name):
    graph = _graph(name, True)
    assert graph["70"]["inputs"]["audio"] == "l.flac"
    assert graph["10"]["inputs"]["latent_image"] == ["79", 0]
    assert graph["79"]["inputs"]["video_latent"] == ["15", 1]
    assert "12" not in graph and slots.reached(graph, "20") == set(graph)
    assert graph["77"]["inputs"]["value"] == 0.0
    # Silence to a second past the clip: H3's grid ends up to 16 frames after it.
    assert graph["73"]["inputs"] == {"expression": "a + 1", "values.a": ["13", 0]}
    if name == "extend":
        assert graph["80"]["inputs"]["audio1"] == ["59", 0]
        assert graph["66"]["inputs"]["audio"] == graph["76"]["inputs"]["audio"] == ["80", 0]
    else:
        assert graph["18"]["inputs"]["audio"] == graph["76"]["inputs"]["audio"] == ["75", 0]


def test_whether_it_can_run_looks_at_the_nodes_of_the_speech_too():
    pkg = load_package(MODELS / "h3")
    types = {node["class_type"] for node in pkg.graph("image_to_video").values()}
    assert workflow_mod.missing(pkg, "image_to_video", {t: {} for t in types}) == {}
    lacking = workflow_mod.missing(pkg, "image_to_video",
                                   {t: {} for t in types - {"SetLatentNoiseMask"}})
    assert lacking == {"node_types": ["SetLatentNoiseMask"]}


# --- h3: the call ----------------------------------------------------------------------

@pytest.mark.parametrize("name", WITH_SPEECH)
def test_a_line_that_fits_goes(name):
    values, notes = _h3(name, _gen())
    assert values["speech"] == "a1" and notes == []


def test_a_line_longer_than_the_clip_is_refused_with_the_length_to_use():
    with pytest.raises(workflow_mod.InputProblems) as refused:
        _h3("image_to_video", _gen(seconds=6.9))
    assert "seconds must be 8 or more" in str(refused.value)
    sent = refused.value.send["arguments"]["inputs"]
    assert sent["seconds"] == 8 and sent["speech"] == "a1"
    _h3("image_to_video", _gen(seconds=6.9), seconds=8)


def test_a_line_longer_than_any_clip_is_to_be_split():
    with pytest.raises(workflow_mod.InputProblems) as refused:
        _h3("extend", _gen(seconds=14.5))
    assert "add_seconds goes up to 14" in str(refused.value)
    assert refused.value.send is None  # no call of it would run


@pytest.mark.parametrize("prompt", ["She smiles.", "She says <d></d>", "She says <d>Hoje",
                                    "She says <d>[Portuguese]</d>", "She says <d>Outra coisa.</d>",
                                    f"She says <d>{LINE}</d> and <d>Outra coisa.</d>"])
def test_the_prompt_must_have_the_line(prompt):
    with pytest.raises(workflow_mod.InputProblems) as refused:
        _h3("text_to_video", _gen(), prompt=prompt)
    assert "between <d> and </d>" in str(refused.value) and LINE in str(refused.value)
    assert refused.value.send is None
    _h3("text_to_video", prompt=prompt)  # no speech, no such rule


def test_the_words_are_compared_without_case_punctuation_or_marks():
    _h3("text_to_video", _gen(), prompt="She says <d>[Portuguese] hoje, o CAFÉ</d> and, after a "
        "breath, <d>[Portuguese] ficou pronto!<cutoff></d>")
    _h3("text_to_video", _gen(transcript=None), prompt="She says <d>Something.</d>")


def test_no_call_without_the_refused_speech_is_offered():
    for speech in (_gen("x", seconds=None), _gen("x", status="failed")):
        with pytest.raises(workflow_mod.InputProblems) as refused:
            _h3("text_to_video", speech)
        assert refused.value.send is None
    with pytest.raises(workflow_mod.InputProblems) as refused:
        _check("h3", "text_to_video", {"prompt": PROMPT, "speech": "nothing"})
    assert refused.value.send is None


def test_speech_takes_an_audio_of_a_known_length():
    with pytest.raises(workflow_mod.InputProblems, match="is an image; this input takes an audio"):
        _check("h3", "text_to_video", {"prompt": PROMPT, "speech": "i1"})
    with pytest.raises(workflow_mod.InputProblems, match="no length arthouse could read"):
        _h3("text_to_video", _gen(seconds=None))


# --- voice -----------------------------------------------------------------------------

def test_the_voice_package_is_whole():
    pkg = load_package(MODELS / "voice")
    assert list(pkg.workflows()) == ["design", "speak"] and pkg.works_on == "video"
    assert pkg.model_folder.files[-1] == "model.safetensors" and len(pkg.model_folder.files) == 6
    config = json.loads((MODELS / "voice/comfyforge.json").read_text(encoding="utf-8"))
    assert config["nodes"][0]["requirements"] is False and len(config["nodes"][0]["ref"]) == 40
    for name in pkg.workflows():
        speak = pkg.graph(name)["1"]["inputs"]
        assert speak["force_offload"] is True and speak["normalize_text"] is False


def test_the_words_of_the_sample_go_with_it():
    pkg = load_package(MODELS / "voice")
    values, _ = _check("voice", "speak", {"sample": "a1", "text": "Outra fala."}, _gen())
    graph = workflow_mod.build(pkg, "speak", values, {"sample": "s.flac"},
                               transcripts={"sample": LINE})
    assert graph["4"]["inputs"]["prompt_text"] == LINE
    assert graph["3"]["inputs"]["audio"] == "s.flac"
    assert graph["1"]["inputs"]["text"] == "Outra fala."


@pytest.mark.parametrize("audio, why", [
    (_gen(seconds=2.0), "takes 3 or more"), (_gen(seconds=31.0), "takes up to 30"),
    (_gen(transcript=None), "no record of the words")])
def test_a_sample_it_cannot_use_is_refused(audio, why):
    with pytest.raises(workflow_mod.InputProblems, match=why):
        _check("voice", "speak", {"sample": "a1", "text": "Oi, tudo bem?"}, audio)


def test_a_missing_sample_is_named_when_there_is_one():
    with pytest.raises(workflow_mod.InputProblems) as refused:
        _check("voice", "speak", {"text": "Oi, tudo bem?"}, _gen(), recent=["a1"])
    assert refused.value.send["arguments"]["inputs"] == {"sample": "a1", "text": "Oi, tudo bem?"}
    with pytest.raises(workflow_mod.InputProblems) as refused:  # too short: not offered
        _check("voice", "speak", {"text": "Oi, tudo bem?"}, _gen(seconds=2.0), recent=["a1"])
    assert "sample" not in refused.value.send["arguments"]["inputs"]


# --- the package format ----------------------------------------------------------------

@pytest.mark.parametrize("was, now, why", [
    ('"18.audio": "75.0"', '"18.nothing": "75.0"', "is not a linked input"),
    ('"18.audio": "75.0"', '"18.audio": "99.0"', "is not a node's output"),
    ('{"10.latent_image": "79.0", "18.audio": "75.0"}', '{"18.audio": "12.0"}',
     "does not reach the output"),
    ("within: {param: seconds", "within: {param: length", "'within' needs a number param"),
    ("type: audio\n", "type: audio\n        required: true\n", "that is not required"),
    ("type: audio\n", "type: image\n", "are for a param of type audio"),
])
def test_a_mistake_in_the_manifest_is_told(tmp_path, was, now, why):
    import shutil
    root = tmp_path / "h3"
    shutil.copytree(MODELS / "h3", root)
    text = (root / "model.yaml").read_text(encoding="utf-8")
    assert was in text
    (root / "model.yaml").write_text(text.replace(was, now), encoding="utf-8")
    with pytest.raises(PackageError, match=why):
        load_package(root)


# --- a node that runs without its requirements -----------------------------------------

def test_a_node_without_its_requirements_is_marked(tmp_path):
    ran = []

    def run(args, **_):
        ran.append(args)
        if args[1] == "clone":
            Path(args[-1]).mkdir(parents=True)
            (Path(args[-1]) / "requirements.txt").write_text("huggingface_hub<2")
        import subprocess
        return subprocess.CompletedProcess(args, 0, "", "")

    root = tmp_path / "custom_nodes"
    root.mkdir()
    url = "https://github.com/someone/speaks"
    done = nodes.install(url, root, python=Path("/py"), requirements=False, run=run)
    assert not any("pip" in args for args in ran) and done.requirements.startswith("left out")
    assert (root / "speaks" / nodes.NO_REQUIREMENTS).is_file()


@pytest.mark.anyio
async def test_the_list_of_nodes_to_get_says_so(monkeypatch, tmp_path):
    monkeypatch.setattr(server, "_custom_nodes_dir", lambda: tmp_path)
    url = "https://github.com/someone/speaks"
    lacking = await server._missing_nodes({"nodes": [{"url": url, "requirements": False}, url + "2"]})
    assert lacking == [{"url": url, "requirements": False}, {"url": url + "2"}]


@pytest.mark.anyio
async def test_installing_the_node_by_itself_leaves_them_out_too(monkeypatch, tmp_path):
    asked = []

    async def install(key, title, models, wanted, confirm):
        asked.append(wanted[0])
        return "{}"

    async def ready():
        return None

    monkeypatch.setattr(server, "_custom_nodes_dir", lambda: tmp_path)
    monkeypatch.setattr(server, "_ask_comfyui_folders", ready)
    monkeypatch.setattr(server, "_install_unavailable", lambda: None)
    monkeypatch.setattr(server, "packages", lambda: {"voice": load_package(MODELS / "voice")})
    monkeypatch.setattr(server, "_install", install)
    await server.install_node("https://github.com/wildminder/ComfyUI-VoxCPM.git", confirm=True)
    await server.install_node("https://github.com/someone/else", confirm=True)
    assert [one.get("requirements") for one in asked] == [False, None]
    remedy = server._node_remedies(server.packages()["voice"], {"VoxCPM_TTS"})[0]
    assert "without its requirements.txt" in remedy["do"]
