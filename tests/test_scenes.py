"""Scenes: how blocks are made, when a take is stale, and a scene generated and joined
against a fake ComfyUI."""
from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

import httpx
import pytest
from PIL import Image

from arthouse import elements_server, montage, scene_server, scenes, server
from arthouse.modelpkg import load_package
from arthouse.render import generate as gen_mod
from arthouse.render.client import ComfyClient
from arthouse.scenes import Block, Scene, Take
from tests.test_run_workflow import URL, Comfy
from tests.test_workflows import I2V, MANIFEST, SMOOTH

MODELS = Path(__file__).resolve().parents[1] / "models"


@pytest.fixture(scope="module")
def wan():
    return load_package(MODELS / "wan22")


def _scene(*blocks: Block) -> Scene:
    return Scene(id="scene-test-0001", model="wan22", blocks=list(blocks))


def _gen(bid: str, **kw) -> Block:
    return Block(id=bid, kind="gen", **kw)


def _vid(bid: str, **kw) -> Block:
    return Block(id=bid, kind="video", media="v1", cut_out=5.0, **kw)


# --- planning -------------------------------------------------------------------------

def test_each_kind_of_block_takes_its_operation(wan):
    s = _scene(_gen("a", start="i1", prompt="stands"),
               _gen("b", start="i2", end="i3", prompt="flies", joined=False),
               _gen("c", start="i4", end="i4", prompt="loops", joined=False),
               _vid("d", joined=False),
               _gen("e", prompt="goes on"))
    p = scenes.plans(s, wan, {"v1": 5.0})
    assert [x["op"] for x in p] == ["image_to_video", "first_last", "loop", None, "extend_svi"]
    assert p[4]["start"] == "continue" and p[4]["trim_before"] == 5
    assert p[4]["seconds"] == 4.75  # 81 frames less the 5 blended over the video before


def test_a_joined_block_ends_where_the_next_starts(wan):
    s = _scene(_gen("a", start="i1"), _gen("b", start="i2"), _vid("c"))
    p = scenes.plans(s, wan, {"v1": 5.0})
    assert (p[0]["op"], p[0]["end"]) == ("first_last", "next_image")
    assert (p[1]["op"], p[1]["end"]) == ("first_last", "next_video")
    s.blocks[1].joined = False
    assert scenes.plans(s, wan, {"v1": 5.0})[0]["op"] == "image_to_video"


def test_continuing_and_ending_at_an_image_warns_that_movement_is_lost(wan):
    s = _scene(_vid("a"), _gen("b", end="i9"))
    p = scenes.plans(s, wan, {"v1": 5.0})[1]
    assert p["op"] == "first_last" and p["start"] == "continue"
    assert any("not carried" in w for w in p["warnings"])


def test_a_block_with_nothing_to_start_from_cannot_be_made_on_wan(wan):
    p = scenes.plans(_scene(_gen("a", prompt="a bird")), wan)[0]
    assert p["op"] is None and "start image" in p["problem"] and p["state"] == "invalid"


def test_seconds_follow_the_operation(wan):
    p = scenes.plans(_scene(_gen("a", start="i1", end="i1", seconds=1)), wan)[0]
    assert p["min_seconds"] == 3 and p["seconds"] == 3 and p["warnings"]


def test_an_own_end_cuts_a_seam_that_would_have_two_frames(wan):
    blocks = [_gen("a", start="i1", end="i2"), _gen("b", start="i3")]
    said = scenes.normalize(blocks, wan.timeline)
    assert blocks[1].joined is False and said


def test_a_take_goes_stale_when_its_inputs_change_and_comes_back(wan):
    s = _scene(_gen("a", start="i1", prompt="one"), _gen("b", prompt="two"))
    p = scenes.plans(s, wan)
    s.takes["a"] = [Take(generation_id="g1", clip="c1", clip_id="c1", sig=p[0]["sig"])]
    s.picks["a"] = 0
    p = scenes.plans(s, wan)
    assert p[0]["state"] == "ready" and p[1]["state"] == "none"
    s.takes["b"] = [Take(generation_id="g2", clip="c2", clip_id="c2", sig=p[1]["sig"])]
    assert scenes.plans(s, wan)[1]["state"] == "ready"
    s.blocks[0].prompt = "other"
    p = scenes.plans(s, wan)
    assert p[0]["state"] == "stale" and p[1]["state"] == "stale"  # b continues a
    s.blocks[0].prompt = "one"
    assert [x["state"] for x in scenes.plans(s, wan)] == ["ready", "ready"]


def test_a_new_take_of_a_block_makes_the_next_stale(wan):
    s = _scene(_gen("a", start="i1"), _gen("b"))
    p = scenes.plans(s, wan)
    s.takes["a"] = [Take(generation_id="g1", clip="c", clip_id="c", sig=p[0]["sig"])]
    p = scenes.plans(s, wan)
    s.takes["b"] = [Take(generation_id="g2", clip="c", clip_id="c", sig=p[1]["sig"])]
    s.takes["a"].append(Take(generation_id="g3", clip="c", clip_id="c", sig=p[0]["sig"]))
    s.picks["a"] = 1
    assert scenes.plans(s, wan)[1]["state"] == "stale"


def test_an_older_version_of_the_scene_is_refused(wan):
    s = _scene(_gen("a", start="i1"))
    with pytest.raises(scenes.Outdated):
        scenes.replace_blocks(s, [_gen("a", start="i1")], wan, version=s.version + 3, by_user=True)


def test_every_package_with_a_timeline_names_its_own_workflows():
    for path in MODELS.iterdir():
        if not (path / "model.yaml").exists():
            continue
        pkg = load_package(path)
        if pkg.timeline is None:
            continue
        ops = pkg.timeline.ops
        for name in (ops.image, ops.image_end, ops.loop, ops.continue_, ops.text,
                     ops.continue_fallback):
            assert name is None or name in pkg.workflows(), (pkg.name, name)
        assert pkg.timeline.image_at in {None, *pkg.workflows()}, pkg.name
        md = pkg.timeline.motion_default
        assert md is None or md in scenes.motions(pkg), (pkg.name, md)


# --- joining ----------------------------------------------------------------------------

def _video(path: Path, frames: int, colour=(40, 80, 160)) -> Path:
    imgs = [Image.new("RGB", (64, 48), (colour[0], colour[1], (colour[2] + k) % 255))
            for k in range(frames)]
    montage._write(iter(imgs), path, 16, (64, 48))
    return path


def test_join_drops_the_shared_frame_and_evens_the_brightness(tmp_path):
    a, b = _video(tmp_path / "a.mp4", 20), _video(tmp_path / "b.mp4", 10, (200, 200, 200))
    target = tmp_path / "t.png"
    Image.new("RGB", (64, 48), (200, 200, 200)).save(target)
    n = montage.join([montage.Part(a, drop_end=1, toward=target), montage.Part(b)],
                     tmp_path / "out.mp4", fps=16)
    assert n == 29 and montage.info(tmp_path / "out.mp4")[3] == 29


# --- a scene against a fake ComfyUI ---------------------------------------------------------

TIMELINE = """
timeline:
  max_seconds: 5
  fps: 16
  ops: {image: image_to_video, continue: smooth}
  carries: last_frames
"""


class SceneComfy(Comfy):
    """Serves a short clip for a start image, and the video it was given, longer, for a
    continuation."""

    def __init__(self, short: bytes, long: bytes):
        super().__init__()
        self.short, self.long = short, long

    def __call__(self, request):
        if request.url.path == "/view":
            graph = self.graphs[-1]
            continued = any(node["class_type"] == "LoadVideo" for node in graph.values())
            return httpx.Response(200, content=self.long if continued else self.short)
        return super().__call__(request)


@pytest.fixture
def comfy(monkeypatch, tmp_path):
    root = tmp_path / "models" / "clips"
    root.mkdir(parents=True)
    (root / "model.yaml").write_text(MANIFEST.replace("operations:", TIMELINE.strip() + "\noperations:"),
                                     encoding="utf-8")
    (root / "guide.md").write_text("# Clips guide.", encoding="utf-8")
    (root / "i2v.json").write_text(json.dumps(I2V), encoding="utf-8")
    (root / "smooth.json").write_text(json.dumps(SMOOTH), encoding="utf-8")
    monkeypatch.setenv("ARTHOUSE_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("ARTHOUSE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("ARTHOUSE_RENDER_WAIT", "0.2")
    monkeypatch.setattr(server, "_settings", None)
    monkeypatch.setattr(server, "_packages", None)
    short = _video(tmp_path / "short.mp4", 16).read_bytes()
    long = _video(tmp_path / "long.mp4", 40).read_bytes()
    fake = SceneComfy(short, long)
    client = lambda *_: ComfyClient(URL, transport=httpx.MockTransport(fake))
    monkeypatch.setattr(server, "_client", client)
    monkeypatch.setattr(server, "_client_of", client)
    return fake


def _image() -> str:
    cfg = server.settings()
    gen_id = gen_mod.new_generation_id()
    cfg.images_dir.mkdir(parents=True, exist_ok=True)
    path = cfg.images_dir / f"{gen_id}.png"
    Image.new("RGB", (64, 48), (90, 90, 90)).save(path)
    gen_mod.save_generation(cfg.generations_dir, gen_mod.Generation(
        id=gen_id, model="anima", status="done", prompt_id="p0", prompt="a bird", seed=1,
        size="", width=64, height=48, images=[str(path)]))
    return gen_id


def _out(result) -> dict:
    return json.loads(result.content[0].text)


async def _settled(scene_id: str, timeout: float = 20.0) -> Scene:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        s = scenes.load(server.settings().data_dir, scene_id)
        if not (s.queue or s.running or s.joining):
            await asyncio.sleep(0.2)
            return scenes.load(server.settings().data_dir, scene_id)
        await asyncio.sleep(0.1)
    raise AssertionError("the scene did not settle")


@pytest.mark.asyncio
async def test_a_scene_is_generated_block_by_block_and_joined(comfy):
    image = _image()
    out = _out(scene_server.plan_scene("clips", [
        {"id": "a", "kind": "gen", "start": image, "prompt": "it stands", "seconds": 1},
        {"id": "b", "kind": "gen", "prompt": "it flies", "seconds": 2},
    ], title="Bird"))
    assert [b["plan"]["op"] for b in out["blocks"]] == ["image_to_video", "smooth"]
    assert out["to_generate"] == ["a", "b"]
    sid = out["scene_id"]
    assert _out(await scene_server.render_scene(sid))["generating"] is True
    s = await _settled(sid)
    assert len(s.takes["a"]) == 1 and len(s.takes.get("b", [])) == 1, (s.errors, s.queue)
    assert len(comfy.graphs) == 2 and comfy.graphs[1]["1"]["class_type"] == "LoadVideo"
    # b continued a's clip: its own clip is what came after a's 16 frames.
    assert montage.info(Path(s.takes["b"][0].clip))[3] == 24
    view = _out(await scene_server.get_scene(sid))
    assert view["to_generate"] == [] and all(b["plan"]["state"] == "ready" for b in view["blocks"])
    joined = _out(await scene_server.scene_update(sid, action="join"))
    assert joined["joining"] is True
    s = await _settled(sid)
    result = gen_mod.load_generation(server.settings().generations_dir, s.result_id)
    assert result is not None and montage.info(Path(result.images[0]))[3] == 40


@pytest.mark.asyncio
async def test_the_page_saves_and_generates_in_one_call_and_is_told_when_outdated(comfy):
    image = _image()
    sid = _out(scene_server.plan_scene("clips", [
        {"id": "a", "kind": "gen", "start": image, "prompt": "one"}]))["scene_id"]
    s = scenes.load(server.settings().data_dir, sid)
    out = _out(await scene_server.scene_edit(sid, version=s.version, blocks=[
        {"id": "a", "kind": "gen", "start": image, "prompt": "two", "seconds": 3}], render=[]))
    assert out["blocks"][0]["prompt"] == "two"
    s = await _settled(sid)
    assert s.takes["a"] and s.user_version
    stale = await scene_server.scene_edit(sid, version=1, blocks=[
        {"id": "a", "kind": "gen", "start": image, "prompt": "three"}])
    assert stale.is_error and _out(stale)["outdated"] is True
    agent = _out(await scene_server.get_scene(sid))
    assert "changed_by_user" in agent


@pytest.mark.asyncio
async def test_a_block_that_names_no_media_or_the_wrong_kind_is_refused(comfy):
    image = _image()
    out = scene_server.plan_scene("clips", [{"id": "a", "kind": "video", "media": image}])
    assert out.is_error and "must be a video" in _out(out)["error"]
    out = scene_server.plan_scene("nope", [])
    assert out.is_error and "makes no scenes" in _out(out)["error"]


def test_seconds_become_whole_and_nan_is_refused(wan):
    s = _scene(_gen("a", start="i1", seconds=3.4))
    said = scenes.normalize(s.blocks, wan.timeline)
    assert s.blocks[0].seconds == 3.0 and said
    with pytest.raises(ValueError):
        Block(id="x", kind="gen", seconds=float("nan"))


def test_montage_streams_retimes_and_cuts_without_the_end_frame(tmp_path):
    src = _video(tmp_path / "v.mp4", 48)  # 16 fps, 3 s
    out = tmp_path / "c.mp4"
    assert montage.cut(src, out, start=0, end=2) == 32
    assert montage.cut(src, tmp_path / "r.mp4", fps=24) in (71, 72)
    assert montage.info(tmp_path / "r.mp4")[2] == 24


@pytest.mark.asyncio
async def test_a_stopped_block_is_not_a_failure(comfy):
    image = _image()
    sid = _out(scene_server.plan_scene("clips", [
        {"id": "a", "kind": "gen", "start": image, "prompt": "one"}]))["scene_id"]
    gen = gen_mod.Generation(id="g-stop", model="clips", status="failed", prompt_id="p",
                             prompt="", seed=1, size="", width=0, height=0,
                             error="ComfyUI reported an error")
    with scenes.lock():
        s = scenes.load(server.settings().data_dir, sid)
        s.running["a"] = gen.id
        scenes.save(server.settings().data_dir, s)
    scene_server._cancelled.add(gen.id)
    scene_server._collect(sid, "a", gen, None)
    s = scenes.load(server.settings().data_dir, sid)
    assert not s.running and "a" not in s.errors


def test_join_drops_the_overlap_of_a_part_without_a_ramp(tmp_path):
    a = _video(tmp_path / "a.mp4", 40)
    assert montage.join([montage.Part(a, drop_end=5)], tmp_path / "j.mp4", fps=16) == 35
    assert montage.join([montage.Part(a, drop_end=1), montage.Part(a)], tmp_path / "k.mp4",
                        fps=16) == 79


@pytest.mark.asyncio
async def test_blocks_without_id_or_kind_get_them_and_package_names_the_model(comfy):
    image = _image()
    out = _out(scene_server.plan_scene(package="clips", blocks=[
        {"start": image, "prompt": "it stands", "seconds": 1},
        {"prompt": "it flies", "seconds": 2}]))
    ids = [b["id"] for b in out["blocks"]]
    assert len(set(ids)) == 2 and all(i.startswith("b") for i in ids)
    assert [b["plan"]["op"] for b in out["blocks"]] == ["image_to_video", "smooth"]
    out = scene_server.plan_scene(blocks=[{"start": image}])
    assert out.is_error and "model" in _out(out)["error"]


def test_a_given_id_is_kept_and_a_media_block_is_a_video():
    blocks = scenes.blocks_from([{"id": "x", "prompt": "a"}, {"media": "v1"}])
    assert (blocks[0].id, blocks[0].kind) == ("x", "gen")
    assert blocks[1].kind == "video" and blocks[1].id != "x"


@pytest.mark.asyncio
async def test_every_tool_the_assistant_sees_has_a_description():
    tools = await server.mcp.list_tools()
    empty = [t.name for t in tools if not (t.description or "").strip()]
    assert not empty, f"tools with no description: {empty}"


@pytest.mark.asyncio
async def test_resending_blocks_without_ids_says_their_clips_are_dropped(comfy):
    image = _image()
    sid = _out(scene_server.plan_scene("clips", [
        {"id": "a", "kind": "gen", "start": image, "prompt": "one", "seconds": 1}]))["scene_id"]
    await scene_server.render_scene(sid)
    s = await _settled(sid)
    assert s.takes["a"]
    out = _out(await scene_server.scene_update(sid, version=s.version, blocks=[
        {"start": image, "prompt": "one", "seconds": 1}]))
    assert any("no id" in line for line in out["changed"])


def test_a_block_id_that_is_not_text_is_refused_readably():
    with pytest.raises(scenes.SceneError):
        scenes.blocks_from([{"id": [1], "prompt": "a"}])


def test_model_and_package_naming_two_packages_is_refused():
    out = scene_server.plan_scene(model="clips", package="wan22", blocks=[])
    assert out.is_error and "give one" in _out(out)["error"]


# --- what a block is made with (pace, end, seed, LoRAs) ----------------------------------

def test_a_scene_paces_the_blocks_that_take_a_pace_and_signs_it(wan):
    s = _scene(_gen("a", start="i1", prompt="runs"), _gen("b", prompt="jumps"),
               _gen("c", start="i2", end="i3", prompt="lands", joined=False))
    before = [p["sig"] for p in scenes.plans(s, wan)]
    s.motion = "natural"
    p = scenes.plans(s, wan)
    assert [x["params"].get("motion") for x in p] == ["natural", "natural", None]
    assert [x["pace"] for x in p] == ["natural", "natural", None]
    assert p[0]["sig"] != before[0] and p[2]["sig"] == before[2]
    s.motion = "fast"  # the recipe's own pace signs nothing: old takes stay current
    assert [x["sig"] for x in scenes.plans(s, wan)] == before
    s.blocks[2].motion = "natural"
    assert any("own" in w for w in scenes.plans(s, wan)[2]["warnings"])


def test_a_block_ends_near_its_image_only_where_it_ends_on_one(wan):
    s = _scene(_gen("a", start="i1", end="i2", end_match="similar"),
               _gen("b", start="i3", end_match="similar", joined=False))
    p = scenes.plans(s, wan)
    assert p[0]["params"] == {"end": "similar"} and "end" not in p[1]["params"]


def test_keeping_the_seed_a_take_was_made_with_keeps_it_current(wan):
    s = _scene(_gen("a", start="i1"))
    p = scenes.plans(s, wan)
    s.takes["a"] = [Take(generation_id="g1", clip="c", clip_id="c", sig=p[0]["sig"], seed=5)]
    s.blocks[0].seed = 5
    assert scenes.plans(s, wan)[0]["state"] == "ready"
    s.blocks[0].seed = 6
    assert scenes.plans(s, wan)[0]["state"] == "stale"


def test_a_near_end_is_not_offered_where_the_next_block_starts(wan):
    s = _scene(_gen("a", start="i1", end_match="similar"), _gen("b", start="i2"))
    p = scenes.plans(s, wan)[0]
    assert "end" not in p["params"] and any("seam" in w for w in p["warnings"])


def test_seed_and_loras_go_with_every_block_that_takes_them(wan):
    s = _scene(_gen("a", start="i1", seed=7), _gen("b"))
    s.loras = [{"name": "move.safetensors", "strength": 0.8}]
    p = scenes.plans(s, wan)
    assert p[0]["params"]["seed"] == 7 and "seed" not in p[1]["params"]
    assert p[1]["params"]["loras"] == s.loras


def test_the_wan_package_makes_new_scenes_at_a_natural_pace(wan):
    assert wan.timeline.motion_default == "natural"
    assert scenes.motions(wan) == ["fast", "natural"]
    assert wan.timeline.ops.continue_fallback in wan.workflows()


@pytest.mark.asyncio
async def test_a_block_seed_reaches_the_graph_and_a_bad_pace_is_refused(comfy):
    image = _image()
    out = scene_server.plan_scene("clips", [{"start": image, "prompt": "x", "seconds": 1}],
                                  motion="natural")
    assert out.is_error and "pace" in _out(out)["error"]
    sid = _out(scene_server.plan_scene("clips", [
        {"start": image, "prompt": "x", "seconds": 1, "seed": 4242}]))["scene_id"]
    await scene_server.render_scene(sid)
    await _settled(sid)
    assert comfy.graphs[-1]["4"]["inputs"]["seed"] == 4242


@pytest.mark.asyncio
async def test_a_scene_is_joined_by_itself_and_get_scene_says_to_play_it(comfy):
    image = _image()
    sid = _out(scene_server.plan_scene("clips", [
        {"start": image, "prompt": "it stands", "seconds": 1},
        {"prompt": "it flies", "seconds": 2}]))["scene_id"]
    assert "joined" in _out(await scene_server.render_scene(sid))["next"]
    s = await _settled(sid)
    assert s.result_id, (s.errors, s.join_error)
    out = _out(await scene_server.get_scene(sid))
    assert out["result"]["current"] and "play_video" in out["next"]
    assert s.result_id in out["next"]


@pytest.mark.asyncio
async def test_get_scene_joins_again_when_a_take_changed_since(comfy):
    image = _image()
    sid = _out(scene_server.plan_scene("clips", [
        {"id": "a", "start": image, "prompt": "it stands", "seconds": 1},
        {"id": "b", "prompt": "it flies", "seconds": 2}]))["scene_id"]
    await scene_server.render_scene(sid)
    first = (await _settled(sid)).result_id
    with scenes.lock():
        s = scenes.load(server.settings().data_dir, sid)
        s.result_key = "old"  # as if the user chose another take after the join
        scenes.save(server.settings().data_dir, s)
    out = _out(await scene_server.get_scene(sid))
    assert out["result"]["current"] and out["result"]["generation_id"] != first


@pytest.mark.asyncio
async def test_a_scene_of_one_clip_is_played_as_it_is(comfy):
    image = _image()
    sid = _out(scene_server.plan_scene("clips", [
        {"start": image, "prompt": "x", "seconds": 1}]))["scene_id"]
    await scene_server.render_scene(sid)
    s = await _settled(sid)
    assert not s.result_id
    out = _out(await scene_server.get_scene(sid))
    assert "play_video" in out["next"] and s.takes[s.blocks[0].id][0].clip_id in out["next"]


@pytest.mark.asyncio
async def test_a_continuation_this_machine_cannot_run_falls_back(comfy, tmp_path):
    root = tmp_path / "models" / "clips"
    svi = {**SMOOTH, "2": {"class_type": "NotInstalled", "inputs": {}}}
    (root / "svi.json").write_text(json.dumps(svi), encoding="utf-8")
    yaml = (root / "model.yaml").read_text(encoding="utf-8")
    yaml = yaml.replace("ops: {image: image_to_video, continue: smooth}",
                        "ops: {image: image_to_video, continue: svi, continue_fallback: smooth}\n"
                        "  blend_frames: 5")
    yaml += """  svi:
    workflow: svi.json
    params:
      video: {slot: "1.file", type: video, required: true, max_seconds: 30, fps: 16}
    output: {node: "9", type: video}
"""
    (root / "model.yaml").write_text(yaml, encoding="utf-8")
    server._packages = None
    image = _image()
    sid = _out(scene_server.plan_scene("clips", [
        {"id": "a", "start": image, "prompt": "it stands", "seconds": 1},
        {"id": "b", "prompt": "it flies", "seconds": 2}]))["scene_id"]
    await scene_server.render_scene(sid)
    s = await _settled(sid)
    assert s.takes.get("b"), s.errors
    take = s.takes["b"][0]
    assert (take.workflow, take.blend) == ("smooth", 0)
    # The fallback blends nothing over block a: its clip starts after a's 16 frames.
    assert montage.info(Path(take.clip))[3] == 24
    result = gen_mod.load_generation(server.settings().generations_dir, s.result_id)
    assert montage.info(Path(result.images[0]))[3] == 40


@pytest.fixture
def drafted(comfy):
    root = server.settings().models_dir / "clips"
    text = (root / "model.yaml").read_text(encoding="utf-8")
    (root / "model.yaml").write_text(text.replace("operations:", "draft: {}\noperations:", 1),
                                     encoding="utf-8")
    server._packages = None
    return comfy


def _long_scene() -> str:
    image = _image()
    return _out(scene_server.plan_scene("clips", [
        {"id": "a", "start": image, "prompt": "it stands", "seconds": 5},
        {"id": "b", "prompt": "it flies", "seconds": 5},
        {"id": "c", "prompt": "it lands", "seconds": 5}]))["scene_id"]


@pytest.mark.asyncio
async def test_a_scene_longer_than_a_draft_waits_for_a_yes(drafted):
    sid = _long_scene()
    out = _out(await scene_server.render_scene(sid))
    assert out["status"] == "needs_yes" and "15 s" in out["ask_user"]
    assert "user_confirmed" in out["next"] and "send" not in out
    assert scenes.load(server.settings().data_dir, sid).queue == []
    out = _out(await scene_server.render_scene(sid, user_confirmed="yes, all 15 seconds"))
    assert out["generating"] is True
    s = await _settled(sid)
    # Agreed with room for making a block again: what is made is taken off.
    assert s.approval["seconds"] == 7.5 and len(drafted.graphs) == 3


@pytest.mark.asyncio
async def test_pressing_generate_in_the_editor_is_the_yes(drafted):
    sid = _long_scene()
    s = scenes.load(server.settings().data_dir, sid)
    await scene_server.scene_edit(sid, version=s.version, render=[])
    s = await _settled(sid)
    # 1.5 times what was pressed, less what the editor made.
    assert s.approval["seconds"] == 7.5 and len(drafted.graphs) == 3
    # Making a block again later needs no new yes while it stays within a draft and
    # what was agreed; the third goes past both.
    for _ in range(2):
        out = _out(await scene_server.render_scene(sid, blocks=["b"]))
        assert out.get("status") != "needs_yes"
        await _settled(sid)
    out = _out(await scene_server.render_scene(sid, blocks=["b"]))
    assert out["status"] == "needs_yes"


@pytest.mark.asyncio
async def test_a_yes_in_words_needs_the_question_first(drafted):
    sid = _long_scene()
    out = _out(await scene_server.render_scene(sid, user_confirmed="yes"))
    assert out["status"] == "needs_yes"


@pytest.mark.asyncio
async def test_what_is_queued_cannot_grow_while_it_generates(drafted):
    sid = _long_scene()
    s = scenes.load(server.settings().data_dir, sid)
    s.queue = ["a", "b"]
    scenes.save(server.settings().data_dir, s)
    blocks = [{"id": b.id, "kind": "gen", "start": b.start, "prompt": b.prompt,
               "seconds": 5} for b in s.blocks]
    blocks[0]["seconds"], blocks[1]["seconds"] = 5, 5
    ok = await scene_server.scene_update(sid, version=s.version, blocks=blocks)
    assert not ok.is_error
    s = scenes.load(server.settings().data_dir, sid)
    s.queue = ["a", "b", "c"]
    for b in s.blocks:
        b.seconds = 2
    scenes.save(server.settings().data_dir, s)
    grown = await scene_server.scene_update(sid, version=s.version, blocks=blocks)
    assert grown.is_error and "needs the user's yes" in _out(grown)["error"]
    odd = await scene_server.scene_update(sid, version=s.version,
                                          blocks=[{"id": [1], "prompt": "a"}])
    assert odd.is_error


@pytest.mark.asyncio
async def test_a_placeholder_is_refused_from_the_assistant_not_the_editor(comfy):
    image = _image()
    sid = _out(scene_server.plan_scene("clips", [{"id": "a", "start": image,
                                                  "prompt": "x"}]))["scene_id"]
    s = scenes.load(server.settings().data_dir, sid)
    mine = [{"id": "a", "kind": "gen", "start": image, "prompt": "<lora:foo:1> a bird"}]
    assert not (await scene_server.scene_edit(sid, version=s.version, blocks=mine)).is_error
    s = scenes.load(server.settings().data_dir, sid)
    keep = await scene_server.scene_update(sid, version=s.version, blocks=mine)
    assert not keep.is_error  # unchanged: the user's own
    s = scenes.load(server.settings().data_dir, sid)
    bad = await scene_server.scene_update(sid, version=s.version, blocks=[
        {"id": "a", "kind": "gen", "start": image, "prompt": "<what happens>"}])
    assert bad.is_error and "placeholder" in _out(bad)["error"]


def test_one_shot_is_laid_out_from_seconds_and_beats(wan):
    tl = wan.timeline
    blocks, _said, missing, pace = scene_server._shot_blocks(
        tl, 10, "i1", None, ["she closes the book", "she looks at the window"])
    assert [(b["seconds"], b["prompt"]) for b in blocks] == [
        (5, "she closes the book"), (5, "she looks at the window")]
    assert blocks[0]["start"] == "i1" and "start" not in blocks[1] and not missing and not pace
    blocks, _, missing, _ = scene_server._shot_blocks(tl, 7, "i1", None, ["one"])
    assert [b["seconds"] for b in blocks] == [4, 3] and missing == [2]
    blocks, _, missing, _ = scene_server._shot_blocks(tl, 12, "i1", None, ["a", "b"])
    assert [b["prompt"] for b in blocks] == ["a", "", "b"] and missing == [2]
    blocks, _, _, _ = scene_server._shot_blocks(tl, 11, "i1", None, ["a", "b", "c"])
    assert [b["seconds"] for b in blocks] == [4, 4, 3]
    blocks, _, _, _ = scene_server._shot_blocks(tl, 5, "i1", None, ["a", "b", "c"])
    assert blocks[0]["prompt"] == "a; then b; then c"


def test_a_shot_that_ends_on_an_image_keeps_one_pace(wan):
    blocks, said, _, pace = scene_server._shot_blocks(wan.timeline, 10, "i1", "i2", ["a", "b"])
    assert blocks[-1]["end"] == "i2" and pace == "fast" and any("one pace" in s for s in said)
    blocks, _, _, pace = scene_server._shot_blocks(wan.timeline, 5, "i1", "i2", ["a"])
    assert len(blocks) == 1 and pace is None


def test_the_short_form_refuses_what_it_cannot_lay_out(wan):
    tl = wan.timeline
    for args, word in [((10, None, None, ["a"]), "start"), ((90, "i1", None, ["a"]), "seconds"),
                       ((10, "i1", "i1", ["a"]), "loop"), ((5, "i1", None, ["..."]), "placeholder")]:
        with pytest.raises(scenes.SceneError, match=word):
            scene_server._shot_blocks(tl, *args)


@pytest.mark.asyncio
async def test_plan_scene_takes_the_short_form_and_says_what_is_missing(comfy):
    image = _image()
    out = _out(scene_server.plan_scene("clips", seconds=10, start=image, beats=["it stands"]))
    assert [b["seconds"] for b in out["blocks"]] == [5, 5]
    assert "2" in out["missing"] and any("2 joined blocks: 5 + 5" in s for s in out["changed"])
    both = scene_server.plan_scene("clips", blocks=[{"start": image}], seconds=5)
    assert both.is_error and "not both" in _out(both)["error"]
    bad = scene_server.plan_scene("clips", blocks=[{"start": image, "prompt": "<what>"}])
    assert bad.is_error and "placeholder" in _out(bad)["error"]


@pytest.mark.asyncio
async def test_the_guide_lists_recent_scenes(comfy):
    sid = _out(scene_server.plan_scene("clips", seconds=5, start=_image(), beats=["a"],
                                       title="Bird"))["scene_id"]
    line = server._recent_scene_lines()[0]
    assert sid in line and '"Bird"' in line and "not all generated" in line


def test_the_wan_guide_says_the_draft_pace_is_natural(wan):
    from arthouse.render import workflow
    spec = workflow.inputs_of(wan, "image_to_video")["motion"]
    assert "default natural where it can run, else fast" in workflow.describe(
        "motion", spec, wan.draft.prefer["motion"])
    assert len(wan.guide) < 4096 and "wan22.extend` on the result" not in wan.guide


@pytest.mark.parametrize("seen", [True, False])
@pytest.mark.parametrize("public", [True, False])
def test_plan_scene_says_the_editor_is_on_screen_only_where_it_works(comfy, monkeypatch, public,
                                                                    seen):
    # The real address check (no stub of _image_url): served over HTTP with a public
    # address, to a client that shows pages.
    monkeypatch.setenv("ARTHOUSE_TRANSPORT", "http")
    if public:
        monkeypatch.setenv("ARTHOUSE_PUBLIC_URL", "https://pod.example/")
    monkeypatch.setattr(server, "_settings", None)
    monkeypatch.setattr(server, "_offers_pages", lambda ctx: True)
    monkeypatch.setattr(server, "_page_seen", lambda ctx, kind: seen)
    out = _out(scene_server.plan_scene("clips", [
        {"id": "a", "kind": "gen", "start": _image(), "prompt": "it stands", "seconds": 1}]))
    assert out["next"].startswith("The scene editor is on screen" if public
                                  else "This chat shows no editor")
    # Until the editor ran on this connection, the way in words stays.
    assert ("no editor appeared" in out["next"]) == (public and not seen)


@pytest.mark.asyncio
async def test_a_scene_s_pieces_are_marked_and_not_extended_alone(comfy):
    sid = _out(scene_server.plan_scene("clips", [
        {"id": "a", "kind": "gen", "start": _image(), "prompt": "it stands", "seconds": 1},
        {"id": "b", "kind": "gen", "prompt": "it flies", "seconds": 2},
    ], title="Bird"))["scene_id"]
    await scene_server.render_scene(sid)
    s = await _settled(sid)
    if not s.result_id:
        await scene_server.scene_update(sid, action="join")
        s = await _settled(sid)
    clip = s.takes["a"][0].clip_id
    listed = json.loads(server.list_generations(limit=50))
    by_id = {g["generation_id"]: g for g in listed["generations"]}
    assert by_id[clip]["part_of"].startswith(f'block 1 of scene {sid} "Bird", not the whole')
    assert by_id[s.result_id]["part_of"].startswith(f'the joined video of scene {sid} "Bird"')
    assert sid in listed["recent_scenes"] and "get_scene" in listed["next"]

    # Continuing a piece of the scene with the scene's own continuation is refused, words
    # said before the question too...
    graphs = len(comfy.graphs)
    out = json.loads((await server.run_workflow("clips.smooth", {"video": clip},
                                                user_confirmed="continue it"))[0])
    assert out["status"] == "error" and "user_confirmed" in out["problems"][0]
    for video in (clip, s.result_id):
        out = json.loads((await server.run_workflow("clips.smooth", {"video": video}))[0])
        assert out["status"] == "error" and f'get_scene(scene_id="{sid}")' in out["problems"][0]
    # ...and so is an earlier join, no longer the scene's video.
    old = gen_mod.load_generation(server.settings().generations_dir, s.result_id)
    old.id = gen_mod.new_generation_id()
    gen_mod.save_generation(server.settings().generations_dir, old)
    out = json.loads((await server.run_workflow("clips.smooth", {"video": old.id}))[0])
    assert out["status"] == "error" and "earlier version of a scene" in out["problems"][0]
    listed = json.loads(server.list_generations(limit=50))
    assert "earlier version" in {g["generation_id"]: g for g in listed["generations"]}[
        old.id]["part_of"]
    assert len(comfy.graphs) == graphs
    # ...unless the person, asked, says they want a separate video.
    out = json.loads((await server.run_workflow("clips.smooth", {"video": clip},
                                                user_confirmed="yes, a separate one"))[0])
    assert out["status"] != "error", out
    # The yes is used up: another separate video asks again.
    out = json.loads((await server.run_workflow("clips.smooth", {"video": clip},
                                                user_confirmed="yes, a separate one"))[0])
    assert out["status"] == "error" and "user_confirmed" in out["problems"][0]


@pytest.mark.asyncio
async def test_a_one_block_scene_s_clip_is_its_video(comfy):
    sid = _out(scene_server.plan_scene("clips", [
        {"id": "a", "kind": "gen", "start": _image(), "prompt": "it stands", "seconds": 1},
    ], title="Bird"))["scene_id"]
    await scene_server.render_scene(sid)
    s = await _settled(sid)
    clip = s.takes["a"][0].clip_id
    listed = json.loads(server.list_generations(limit=50))
    assert {g["generation_id"]: g for g in listed["generations"]}[clip]["part_of"] == \
        f'the video of scene {sid} "Bird" (one block; get_scene says whether it is current)'


@pytest.mark.asyncio
async def test_get_scene_says_to_grow_the_scene_not_extend_its_video(comfy):
    sid = _out(scene_server.plan_scene("clips", [
        {"id": "a", "kind": "gen", "start": _image(), "prompt": "it stands", "seconds": 1},
        {"id": "b", "kind": "gen", "prompt": "it flies", "seconds": 2},
    ]))["scene_id"]
    await scene_server.render_scene(sid)
    s = await _settled(sid)
    if not s.result_id:
        await scene_server.scene_update(sid, action="join")
        await _settled(sid)
    view = _out(await scene_server.get_scene(sid))
    assert "add a block after the last with scene_update" in view["next"]


@pytest.mark.asyncio
async def test_a_scene_this_comfyui_cannot_run_says_so_before_queuing(comfy, monkeypatch):
    image = _image()
    sid = _out(scene_server.plan_scene("clips", [
        {"id": "a", "start": image, "prompt": "it stands", "seconds": 1}]))["scene_id"]
    from arthouse.render import workflow as workflow_mod
    real = workflow_mod.missing
    monkeypatch.setattr(workflow_mod, "missing", lambda pkg, name, info, *a, **k: {
        "types": [], "values": [{"node": "1", "input": "unet_name", "value": "x"}]})
    monkeypatch.setattr(server, "_lacks_package_files", lambda pkg, lacking: True)
    out = await scene_server.render_scene(sid)
    found = _out(out)
    assert out.is_error and "Nothing was queued" in found["error"]
    assert found["install_package"] == "clips"
    s = scenes.load(server.settings().data_dir, sid)
    assert not s.queue and not s.running
    monkeypatch.setattr(workflow_mod, "missing", real)
    assert _out(await scene_server.render_scene(sid))["generating"] is True
    await _settled(sid)


@pytest.mark.asyncio
async def test_a_block_s_mention_reaches_the_video_model_in_words(comfy):
    image = _image()
    elements_server.elements("add", name="Mira", traits="green eyes", look="yellow raincoat",
                             generation_id=_image())
    sid = _out(scene_server.plan_scene("clips", [
        {"start": image, "prompt": "@Mira waves at @nobody", "seconds": 1}]))["scene_id"]
    await scene_server.render_scene(sid)
    scene = await _settled(sid)
    take = next(iter(scene.takes.values()))[0]
    made = gen_mod.load_generation(server.settings().generations_dir, take.generation_id)
    # As in its start picture: "the character", and no traits (the picture has the look);
    # an @ that names no one is the text's own.
    assert made.prompt == "the character waves at @nobody"


def test_a_page_reads_what_a_scene_s_version_was_made_from(comfy):
    image = _image()
    out = json.loads(server.generation_details(image))
    assert [d["title"]["en"] for d in out["details"]] == ["Prompt"]
    assert out["details"][0]["text"] == "a bird"
    for bad in ("../etc", "nope-0000", ""):
        assert json.loads(server.generation_details(bad))["details"] == []


def test_the_editor_page_carries_the_details_panel_once():
    import mcp_media
    page = scene_server.timeline_page()
    script = mcp_media.details_script()
    assert page.count(script) == 1 and scene_server.DETAILS_SCRIPT not in page
    # Before the editor's own script, which attaches it.
    assert page.index(script) < page.index("McpMediaDetails.attach(")
