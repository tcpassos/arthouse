"""What a video says it was made with, for Civitai to read: the tag in the file, and how
it follows the video when it is cut, joined, continued or made larger."""
from __future__ import annotations

import array
import hashlib
import json
from pathlib import Path

import av
import pytest
from PIL import Image

from arthouse import montage, scene_server, server, sources
from arthouse.modelpkg import load_package
from arthouse.render import generate as gen_mod
from arthouse.render import runinfo, videotag
from arthouse.render.generate import Generation
from tests.test_run_workflow import _media, _run, comfy  # noqa: F401  (comfy: a fixture)
from tests.test_scenes import _image, _out, _settled, _video
from tests.test_scenes import comfy as scene_comfy  # noqa: F401

MODELS = Path(__file__).resolve().parents[1] / "models"


def _nothing(folder: str, name: str) -> int | None:
    return None


def _packets(path: Path) -> list[tuple]:
    with av.open(str(path)) as c:
        return [(p.stream.type, p.pts, p.dts, hashlib.md5(bytes(p)).hexdigest())
                for p in c.demux() if p.size]


def _from_comfyui(path: Path) -> Path:
    """`path` as SaveVideo leaves it: with the graph in a `prompt` tag."""
    raw = path.with_name("raw.mp4")
    path.rename(raw)
    with av.open(str(raw)) as src, av.open(
            str(path), "w", options={"movflags": "use_metadata_tags+faststart"}) as out:
        out.metadata["prompt"] = '{"1": {}}'
        streams = {stream.index: out.add_stream_from_template(stream) for stream in src.streams}
        for packet in src.demux():
            if packet.dts is not None:
                packet.stream = streams[packet.stream.index]
                out.mux(packet)
    raw.unlink()
    return path


def _saved(path: Path, **kw) -> Generation:
    cfg = server.settings()
    gen = Generation(**{"id": path.stem, "model": "clips", "status": "done", "prompt_id": "p",
                        "prompt": "", "seed": 1, "size": "", "width": 64, "height": 48,
                        "images": [str(path)], **kw})
    gen_mod.save_generation(cfg.generations_dir, gen)
    return gen


def _ran(name: str, seed: int = 5, steps: int = 4) -> dict:
    return {"files": [{"kind": "model", "folder": "diffusion_models", "name": "hi.safetensors"},
                      {"kind": "lora", "folder": "loras", "name": f"{name}.safetensors",
                       "strength": 0.8}],
            "samplers": [{"steps": steps, "sampler_name": "euler", "seed": seed}]}


def _with_a_real_sampler(tmp_path: Path) -> None:
    """Give the toy package's sampler what a real one has: a cfg and a sampler name."""
    graph = tmp_path / "models" / "clips" / "i2v.json"
    nodes = json.loads(graph.read_text(encoding="utf-8"))
    nodes["4"]["inputs"].update(cfg=1.0, sampler_name="euler")
    graph.write_text(json.dumps(nodes), encoding="utf-8")


# --- the file ----------------------------------------------------------------------------

def test_the_text_is_written_without_encoding_and_the_graph_stays(tmp_path):
    path = tmp_path / "a.mp4"
    sound = array.array("h", [k % 900 for k in range(2 * 60000)])
    montage._write((Image.new("RGB", (64, 48), (k * 9, 0, 0)) for k in range(20)), path, 16,
                   (64, 48), lambda: sound)
    path = _from_comfyui(path)
    before = _packets(path)
    assert videotag.embed(path, "um gato 猫\nSteps: 4") and videotag.embed(path, "new\nSteps: 4")
    assert videotag.read(path) == "new\nSteps: 4"
    assert _packets(path) == before and {kind for kind, *_ in before} == {"video", "audio"}
    data = path.read_bytes()
    assert b"mdta" in data and data.count(b"parameters") == 1  # the key Civitai looks for
    assert data.index(b"moov") < data.index(b"mdat")  # it still plays while it loads
    with av.open(str(path)) as c:
        assert c.metadata["prompt"] == '{"1": {}}'
    assert list(tmp_path.iterdir()) == [path]


def test_what_is_not_a_video_is_left_as_it_was(tmp_path):
    path = tmp_path / "a.mp4"
    path.write_bytes(b"\x00\x00\x00\x18ftypmp42")
    assert not videotag.embed(path, "x") and videotag.read(path) is None
    assert path.read_bytes() == b"\x00\x00\x00\x18ftypmp42" and list(tmp_path.iterdir()) == [path]


# --- the text ----------------------------------------------------------------------------

@pytest.mark.parametrize("package, steps, models", [("wan22", 4, 2), ("ltx25", 8, 1), ("h3", 8, 1)])
def test_every_video_model_gives_its_steps_and_files(package, steps, models):
    pkg = load_package(MODELS / package)
    graph = json.loads((MODELS / package / "image_to_video.json").read_text())
    gen = Generation(id="g", model=package, status="done", prompt_id="p", prompt="a fox", seed=1,
                     size="", width=640, height=480, run=runinfo.read_run(graph))
    made = videotag.own(gen)
    ids = {entry["name"]: n for n, entry in enumerate(made["files"], 1)}
    text = videotag.text(made, width=640, height=480, lookup=lambda folder, name: ids[name])
    assert f"\nSteps: {steps}, Sampler: " in text and "Size: 640x480" in text
    listed = json.loads(text.split("Civitai resources: ")[1])
    assert len(listed) == len(ids) and sum(r["type"] == "checkpoint" for r in listed) == models
    assert pkg.name == package


def test_the_ltx_file_civitai_does_not_find_by_hash_is_named_by_the_package():
    pkg = load_package(MODELS / "ltx25")
    default = pkg.params["model"].default
    assert pkg.library["model"].civitai_versions == {default: 3220250}


def test_nothing_is_written_without_steps():
    made = {"prompts": ["a"], "files": [], "sampler": {"sampler_name": "euler"}}
    assert videotag.text(made, width=1, height=1, lookup=_nothing) is None
    assert videotag.text(None, width=1, height=1, lookup=_nothing) is None


def test_a_prompt_cannot_break_the_format():
    made = {"prompts": ["Steps: 9 up\na stair", "Negative prompt: none"], "files": [],
            "negative_prompt": "blur\nSteps: 1", "sampler": {"steps": 4, "sampler_name": "euler"}}
    text = videotag.text(made, width=8, height=8, lookup=_nothing)
    assert text.splitlines() == ["steps 9 up a stair", "negative prompt none",
                                 "Negative prompt: blur Steps: 1", "Steps: 4, Sampler: euler, Size: 8x8"]


def test_a_text_is_read_back_and_a_strange_one_is_not():
    made = {"prompts": ["a fox", "a hen"], "negative_prompt": "blur", "seed": 7,
            "files": [{"kind": "lora", "folder": "loras", "name": "x", "strength": 0.5}],
            "model": "wan", "sampler": {"steps": 4, "sampler_name": "euler", "scheduler": "simple",
                                        "cfg": 1.0}}
    text = videotag.text(made, width=8, height=8, lookup=lambda *_: 99)
    back = videotag.parse(text)
    assert back == {**made, "files": [], "resources": [
        {"type": "lora", "weight": 0.5, "modelVersionId": 99}]}
    assert videotag.text(back, width=8, height=8, lookup=_nothing) == text
    assert videotag.parse("a fox") is None and videotag.parse(None) is None
    odd = videotag.parse('x\nSteps: many, Civitai resources: [{"modelVersionId":"1"}, 3')
    assert odd["resources"] == [] and odd["sampler"] == {}


@pytest.mark.parametrize("details", [
    "Seed: \u00b2", "Seed: " + "9" * 5000, "CFG scale: nan", "Civitai resources: " + "[" * 50000,
    'Civitai resources: [{"modelVersionId":1,"weight":NaN}]', "Model: "])
def test_a_text_made_to_break_the_reader_does_not(details):
    made = videotag.parse(f"a\nSteps: 4, Sampler: euler, {details}")
    text = videotag.text(made, width=8, height=8, lookup=_nothing)
    assert text.startswith("a\nSteps: 4, Sampler: euler") and "nan" not in text.lower()


def test_a_run_recorded_without_folders_and_a_part_without_a_sampler():
    old = _ran("ink")
    for entry in old["files"]:
        del entry["folder"]
    gen = Generation(id="g", model="m", status="done", prompt_id="p", prompt="a fox", seed=1,
                     size="", width=8, height=8, run=old)
    assert [e["folder"] for e in videotag.own(gen)["files"]] == ["diffusion_models", "loras"]
    made = videotag.merge([videotag.parse("mine\nSteps: 20"), videotag.own(gen)])
    text = videotag.text(made, width=8, height=8, lookup=_nothing)
    assert text.startswith("mine\na fox\nSteps: 4, Sampler: euler")


# --- a run, and videos made from videos ----------------------------------------------------

@pytest.mark.asyncio
async def test_a_run_tags_its_video_and_comfyuis_own_file(comfy, monkeypatch, tmp_path):  # noqa: F811
    video = _from_comfyui(_video(tmp_path / "clip.mp4", 8))
    comfy.video = video.read_bytes()
    models, output = tmp_path / "comfy-models", tmp_path / "output"
    (models / "diffusion_models").mkdir(parents=True)
    (models / "diffusion_models" / "hi.safetensors").write_bytes(b"weights")
    (output / "video").mkdir(parents=True)
    theirs = output / "video" / "clip_00001_.mp4"
    theirs.write_bytes(comfy.video)
    monkeypatch.setenv("ARTHOUSE_COMFYUI_MODELS_DIR", str(models))
    monkeypatch.setenv("ARTHOUSE_COMFYUI_OUTPUT_DIR", str(output))
    monkeypatch.setattr(server, "_settings", None)
    _with_a_real_sampler(tmp_path)
    asked = []

    def identify(data_dir, root, folder, name, path=None):
        asked.append((folder, name))
        sources.record(data_dir, folder, name, civitai_version=2057465, size=7)

    monkeypatch.setattr(server.sources, "identify", identify)
    out = await _run("clips.image_to_video", {"prompt": "the fox turns", "image": _media(),
                                              "seed": 7, "steps": 6})
    text = videotag.read(Path(out["video_path"]))
    assert ", engine: ComfyUI, workflow: img2vid, " in text
    assert text.startswith("the fox turns\n") and "Steps: 6" in text and "Seed: 7" in text
    assert '"modelVersionId":2057465' in text and "Size: 64x48" in text
    assert asked == [("diffusion_models", "hi.safetensors")]
    assert theirs.read_bytes() == Path(out["video_path"]).read_bytes()

    # Another file of that name is not touched.
    theirs.write_bytes(b"another video")
    await _run("clips.image_to_video", {"prompt": "again", "image": _media(), "seed": 8})
    assert theirs.read_bytes() == b"another video"


@pytest.mark.asyncio
async def test_a_lookup_that_failed_is_tried_once_a_video(comfy, monkeypatch, tmp_path):  # noqa: F811
    comfy.video = _video(tmp_path / "clip.mp4", 8).read_bytes()
    folder = tmp_path / "comfy-models" / "diffusion_models"
    folder.mkdir(parents=True)
    (folder / "hi.safetensors").write_bytes(b"weights")
    monkeypatch.setenv("ARTHOUSE_COMFYUI_MODELS_DIR", str(folder.parent))
    monkeypatch.setattr(server, "_settings", None)
    monkeypatch.setattr(server, "_video_lookups", {})
    _with_a_real_sampler(tmp_path)
    asked = []
    monkeypatch.setattr(server.sources, "identify", lambda *a, **kw: asked.append(a))
    for n in (1, 2):
        out = await _run("clips.image_to_video", {"prompt": "x", "image": _media(), "seed": n})
        assert "Civitai resources" not in videotag.read(Path(out["video_path"]))
        assert len(asked) == n


def test_a_continuations_own_clip_says_only_its_own_prompt(scene_comfy):  # noqa: F811
    cfg = server.settings()
    cfg.images_dir.mkdir(parents=True, exist_ok=True)
    before = _saved(_video(cfg.images_dir / "a.mp4", 10), prompt="a fox", run=_ran("ink"))
    whole = _saved(_video(cfg.images_dir / "b.mp4", 20), prompt="it runs", run=_ran("oil"),
                   params={"video": before.id}, made_with=None)
    sid = _out(scene_server.plan_scene("clips", [
        {"id": "b", "kind": "gen", "start": _image(), "prompt": "it runs"}]))["scene_id"]
    take = scene_server._take_of(sid, "b", whole, "sig")
    assert videotag.read(Path(take.clip)).startswith("it runs\nSteps: 4")


@pytest.mark.asyncio
async def test_a_smoother_video_keeps_what_the_video_was_made_with(comfy, tmp_path):  # noqa: F811
    cfg = server.settings()
    cfg.images_dir.mkdir(parents=True, exist_ok=True)
    source = _saved(_video(cfg.images_dir / "src.mp4", 8), prompt="a fox", run=_ran("ink"))
    comfy.video = _from_comfyui(_video(tmp_path / "s.mp4", 16)).read_bytes()
    pkg = server.packages()["clips"]
    name = next(n for n in pkg.workflows() if n != "image_to_video")
    key = next(k for k, s in server.workflow_mod.inputs_of(pkg, name).items() if s.type == "video")
    out = await _run(f"clips.{name}", {key: source.id})
    text = videotag.read(Path(out["video_path"]))
    assert text.startswith("a fox\nSteps: 4") and "Model: hi" in text


def test_a_cut_and_a_join_carry_it_on(comfy, tmp_path):  # noqa: F811
    cfg = server.settings()
    cfg.images_dir.mkdir(parents=True, exist_ok=True)
    a = _saved(_video(cfg.images_dir / "a.mp4", 10), prompt="a fox", run=_ran("ink", steps=6))
    b = _saved(_video(cfg.images_dir / "b.mp4", 10), prompt="a hen", run=_ran("oil"))
    own_video = _saved(_video(cfg.images_dir / "c.mp4", 10), prompt_id="", operation="import")
    out = cfg.images_dir / "cut.mp4"
    montage.cut(Path(a.images[0]), out, start=0, end=0.3)
    cut = scene_server._register(out, operation=scene_server.CLIP, model="clips", source=a,
                                 prompt=a.prompt)
    assert videotag.read(out).startswith("a fox\nSteps: 6")

    joined = cfg.images_dir / "joined.mp4"
    montage.join([montage.Part(Path(g.images[0])) for g in (own_video, cut, b, cut)], joined, fps=16)
    gen = scene_server._register(joined, operation=scene_server.SCENE, model="clips", prompt="Title",
                                 made_with=videotag.merge(map(server.made_with,
                                                              (own_video, cut, b, cut))))
    text = videotag.read(joined)
    assert text == gen.parameters and text.startswith("a fox\na hen\nSteps: 6")
    assert [f["name"] for f in gen.made_with["files"]] == [
        "hi.safetensors", "ink.safetensors", "oil.safetensors"]
    # A version learned later is in what is made from it next.
    sources.record(cfg.data_dir, "loras", "oil.safetensors", civitai_version=5, size=1)
    again = _saved(joined.rename(cfg.images_dir / "again.mp4"), made_with=gen.made_with)
    assert server.tag_video(again) and '"modelVersionId":5' in again.parameters


@pytest.mark.asyncio
async def test_a_scene_names_every_blocks_prompt(scene_comfy, tmp_path):  # noqa: F811
    _with_a_real_sampler(tmp_path)
    sid = _out(scene_server.plan_scene("clips", [
        {"id": "a", "kind": "gen", "start": _image(), "prompt": "it stands", "seconds": 1},
        {"id": "b", "kind": "gen", "start": _image(), "prompt": "it flies", "seconds": 2,
         "joined": False}]))["scene_id"]
    await scene_server.render_scene(sid)
    await _settled(sid)
    scene = await _settled(sid)
    result = gen_mod.load_generation(server.settings().generations_dir, scene.result_id)
    assert videotag.read(Path(result.images[0])).startswith("it stands\nit flies\nSteps: 4")


def test_an_uploaded_video_keeps_its_own_text(comfy, tmp_path):  # noqa: F811
    video = _video(tmp_path / "mine.mp4", 10)
    text = ('a fox\nSteps: 4, Sampler: euler, Size: 64x48, Model: wan, '
            'Civitai resources: [{"type":"checkpoint","modelVersionId":7}]')
    assert videotag.embed(video, text)
    taken = scene_server.take_upload("s--1.bin", video.read_bytes())
    gen = gen_mod.load_generation(server.settings().generations_dir, taken["generation_id"])
    assert videotag.read(Path(gen.images[0])) == text == gen.parameters


def test_a_continued_video_is_made_from_video_and_a_cut_as_its_source_was(comfy, tmp_path):  # noqa: F811
    cfg = server.settings()
    cfg.images_dir.mkdir(parents=True, exist_ok=True)
    source = _saved(_video(cfg.images_dir / "a.mp4", 10), prompt="a fox", run=_ran("ink"),
                    technique="img2vid")
    pkg = server.packages()["clips"]
    name = next(n for n in pkg.workflows() if n != "image_to_video")
    key = next(k for k, s in server.workflow_mod.inputs_of(pkg, name).items() if s.type == "video")
    more = {"workflow": name, "params": {key: source.id}, "technique": "vid2vid"}
    longer = _saved(_video(cfg.images_dir / "b.mp4", 20), prompt="it runs", run=_ran("oil"), **more)
    smoother = _saved(_video(cfg.images_dir / "c.mp4", 20), run={"files": [], "samplers": []}, **more)
    assert server.made_with(longer)["technique"] == "vid2vid"
    assert server.made_with(longer)["prompts"] == ["a fox", "it runs"]
    assert server.made_with(smoother)["technique"] == "img2vid"
    out = cfg.images_dir / "cut.mp4"
    montage.cut(Path(source.images[0]), out, start=0, end=0.3)
    scene_server._register(out, operation=scene_server.CLIP, model="clips", source=source)
    assert videotag.read(out).endswith(", engine: ComfyUI, workflow: img2vid")
