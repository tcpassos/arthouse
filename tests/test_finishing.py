"""Improving a finished video: sharper, smoother (arthouse.finishing)."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import time
from pathlib import Path

import pytest

from arthouse import finishing, montage, scene_server, scenes, server
from arthouse.modelpkg import load_package
from arthouse.render import generate as gen_mod
from arthouse.render import workflow as workflow_mod
from tests.test_scenes import _image, _out, _settled, comfy  # noqa: F401  (fixture)


@pytest.fixture
def video_pkg(comfy, monkeypatch):  # noqa: F811
    """The video package stood in for: upscale and interpolate copy the video they get;
    each call is noted. Upscale takes a second at once here."""
    class Calls(list):
        slow: dict[str, bool]

    calls = Calls()
    slow = calls.slow = {"on": False}

    async def start(pkg, name, inputs):
        cfg = server.settings()
        source = gen_mod.load_generation(cfg.generations_dir, inputs["video"])
        out = cfg.images_dir / f"{gen_mod.new_generation_id()}_{name}.mp4"
        shutil.copy(source.images[0], out)
        calls.append((name, inputs))
        gen = scene_server._register(out, operation=name, model="video", source=source)
        gen.status = "running"
        gen_mod.save_generation(cfg.generations_dir, gen)
        return gen

    async def wait(gen):
        while slow["on"] and gen.id not in scene_server._cancelled:
            await asyncio.sleep(0.05)
        if gen.id in scene_server._cancelled:
            gen.status, gen.error = "failed", "stopped"
        else:
            gen.status = "done"
        gen_mod.save_generation(server.settings().generations_dir, gen)
        return gen

    async def cancel(gens):
        return None

    monkeypatch.setattr(finishing, "_start_workflow", start)
    monkeypatch.setattr(finishing, "_wait", wait)
    monkeypatch.setattr(finishing, "_cancel", cancel)
    monkeypatch.setattr(finishing, "tools", lambda: object())

    async def lacks(pkg, name):
        return None

    monkeypatch.setattr(finishing, "_lacks", lacks)
    monkeypatch.setattr(finishing, "limit", lambda pkg, op: 1.0 if op == "upscale" else 60.0)
    return calls


async def _done(source_id: str, timeout: float = 20.0) -> dict:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        found = finishing.entry(source_id)
        if not found.get("finalizing"):
            return found
        await asyncio.sleep(0.05)
    raise AssertionError("the improvement did not finish")


async def _scene(blocks: int = 2) -> tuple[str, str]:
    image = _image()
    specs = [{"start": image, "prompt": "it stands", "seconds": 1},
             {"prompt": "it flies", "seconds": 2}][:blocks]
    sid = _out(scene_server.plan_scene("clips", specs))["scene_id"]
    await scene_server.render_scene(sid)
    s = await _settled(sid)
    source = s.result_id or s.takes[s.blocks[0].id][0].clip_id
    return sid, source


def _gen(gen_id: str):
    return gen_mod.load_generation(server.settings().generations_dir, gen_id)



BOTH = {"sharper": True, "smoother": True}


@pytest.mark.asyncio
async def test_the_chat_asks_and_a_yes_counts_only_from_a_later_message(video_pkg,
                                                                       monkeypatch):
    sid, video = await _scene()
    said = {"x-arthouse-chat-id": "chat1", "x-arthouse-user-message-id": "m1"}
    monkeypatch.setattr(server, "_request_headers", lambda ctx: dict(said))
    out = _out(await finishing.improve_video(video, sharper=True, smoother=True))
    assert out["status"] == "needs_yes" and "Improve the video to" in out["ask_user"]
    assert not finishing.entry(video).get("finalizing")
    # The assistant answering itself in the same message is not a yes.
    out = _out(await finishing.improve_video(video, sharper=True, smoother=True,
                                             user_confirmed="yes"))
    assert out["status"] == "needs_yes"
    said["x-arthouse-user-message-id"] = "m2"
    out = _out(await finishing.improve_video(video, sharper=True, smoother=True,
                                             user_confirmed="yes"))
    assert out.get("improving") is True, out
    found = await _done(video)
    better = _gen(found["result_id"])
    assert better.operation == "final" and better.source_id == video and not found.get("error")
    # 40 frames at 16 a second, upscaled at most a second at once: 3 pieces with one
    # seed, joined again with every frame, then made smoother.
    assert [name for name, _ in video_pkg] == ["upscale"] * 3 + ["interpolate"]
    assert len({i["seed"] for n, i in video_pkg if n == "upscale"}) == 1
    assert video_pkg[0][1]["scale"] == 1.5
    assert montage.info(Path(better.images[0]))[3] == 40
    # What was made on the way is gone.
    assert all(_gen(i["video"]) is None for _, i in video_pkg if i["video"] != video)
    out = _out(await finishing.improve_video(video))
    assert out["improved"]["generation_id"] == better.id and "play_video" in out["next"]
    assert out["quality"] == BOTH and "improve_seconds" not in out
    # The scene shows it too, and says to play it.
    view = _out(await scene_server.get_scene(sid))
    assert view["improved"]["generation_id"] == better.id and better.id in view["next"]
    # It says what the video is now, so a larger size is not offered again.
    assert "raised from" in view["next"] and "do not offer" in view["next"]
    assert "raised from" in out["next"]
    refused = await finishing.improve_video(better.id, smoother=True)
    assert refused.is_error and "already improved" in _out(refused)["error"]


@pytest.mark.asyncio
async def test_each_quality_on_its_own_and_one_on_top_of_the_other(video_pkg):
    _, video = await _scene(1)
    finishing.start_final(_gen(video), {"sharper": False, "smoother": True})
    found = await _done(video)
    assert [n for n, _ in video_pkg] == ["interpolate"]
    assert finishing.state(_gen(video))["quality"] == {"sharper": False, "smoother": True}
    # Sharper later: made from the video as generated, then smoother again on top.
    video_pkg.clear()
    want = finishing.wanted(_gen(video), sharper=True)
    assert want == {**BOTH, "look": "realistic"}
    finishing.start_final(_gen(video), want)
    found = await _done(video)
    assert [n for n, _ in video_pkg] == ["upscale", "interpolate"]
    assert video_pkg[0][1]["video"] == video
    assert finishing.state(_gen(video))["quality"] == BOTH and found["result_id"]
    # Only sharper, from scratch: no interpolation.
    _, other = await _scene(1)
    video_pkg.clear()
    finishing.start_final(_gen(other), {"sharper": True, "smoother": False})
    await _done(other)
    assert [n for n, _ in video_pkg] == ["upscale"]


@pytest.mark.asyncio
async def test_the_scene_editor_apply_is_the_yes(video_pkg):
    sid, video = await _scene()
    view = _out(await scene_server.get_scene(sid))
    assert set(view["improve_seconds"]) == {"sharper", "smoother"}
    assert view["quality_labels"]["sharper"][0].endswith("p")
    assert "improve_video" in view["next"] and video in view["next"]
    page = await scene_server.scene_edit(sid, quality={"smoother": True}, action="improve")
    # The fake ComfyUI may finish before the answer: improving, or already improved.
    assert not page.is_error and (_out(page).get("improving") or _out(page).get("improved"))
    found = await _done(video)
    assert found["result_id"] and [n for n, _ in video_pkg] == ["interpolate"]
    again = await scene_server.scene_edit(sid, action="improve")
    assert again.is_error and "so already" in _out(again)["error"]


@pytest.mark.asyncio
async def test_a_quality_chosen_before_generating_runs_after_the_join(video_pkg):
    image = _image()
    sid = _out(scene_server.plan_scene("clips", [
        {"start": image, "prompt": "it stands", "seconds": 1},
        {"prompt": "it flies", "seconds": 2}]))["scene_id"]
    early = await scene_server.scene_edit(sid, action="improve")
    assert early.is_error and "whole scene" in _out(early)["error"]
    before = _out(await scene_server.get_scene(sid))
    assert before["quality_wanted"] == {"sharper": False, "smoother": False}
    fresh = before["quality_new"]
    assert "smoother" in fresh["improve_seconds"] and "smoother" in fresh["quality_labels"]
    assert "quality" not in before  # no video to improve yet
    # Picking is not a yes by itself: only Generate is.
    out = _out(await scene_server.scene_edit(sid, quality={"smoother": True}))
    assert out["quality_wanted"]["smoother"] is True and not video_pkg
    await scene_server.scene_edit(sid, render=[])
    s = await _settled(sid)
    assert s.result_id and not s.improve_after
    found = await _done(s.result_id)
    assert found["result_id"] and [n for n, _ in video_pkg] == ["interpolate"]
    assert finishing.state(_gen(s.result_id))["quality"]["smoother"] is True


@pytest.mark.asyncio
async def test_with_a_page_on_screen_and_no_message_ids_only_its_control_says_yes(
        video_pkg, monkeypatch):
    _, video = await _scene(1)
    monkeypatch.setattr(server, "_offers_pages", lambda ctx: True)
    monkeypatch.setattr(server, "_page_seen", lambda ctx, kind: True)
    assert _out(await finishing.improve_video(video, smoother=True))["status"] == "needs_yes"
    out = _out(await finishing.improve_video(video, smoother=True, user_confirmed="yes"))
    assert out["status"] == "needs_yes" and "scene editor" in out["next"]


@pytest.mark.asyncio
async def test_it_can_be_stopped_and_a_stop_is_not_a_failure(video_pkg):
    sid, video = await _scene()
    video_pkg.slow["on"] = True
    await scene_server.scene_edit(sid, quality=BOTH, action="improve")
    end = time.monotonic() + 5
    while not finishing.entry(video).get("running") and time.monotonic() < end:
        await asyncio.sleep(0.05)
    out = _out(await finishing.improve_video(video, stop=True))
    assert out["stopped"] is True and out["improve_stopping"] is True
    found = await _done(video)
    assert not found.get("result_id") and not found.get("error")
    assert len(video_pkg) == 1  # nothing more was sent after the stop
    assert "improve_seconds" in finishing.state(_gen(video))


@pytest.mark.asyncio
async def test_a_failure_is_told_and_a_restart_is_reported_as_stopped(video_pkg, monkeypatch):
    _, video = await _scene(1)

    async def broken(pkg, name, inputs):
        raise scenes.SceneError("upscale failed: out of memory")

    monkeypatch.setattr(finishing, "_start_workflow", broken)
    finishing.start_final(_gen(video), BOTH)
    found = await _done(video)
    assert found["error"] == "upscale failed: out of memory"
    assert finishing.state(_gen(video))["improve_error"] == found["error"]
    # As if arthouse restarted while it was being made.
    finishing._update(video, finalizing=True, at=time.time() - 600)
    assert "restarted" in finishing.state(_gen(video))["improve_error"]


def test_the_picture_is_never_larger_than_1920_and_not_upscaled_for_nothing(video_pkg):
    assert finishing.scale_of(832, 480) == 1.5
    assert 1300 * finishing.scale_of(1300, 700) <= 1920
    assert finishing.scale_of(1920, 1080) == 1.0
    full = gen_mod.Generation(id="x", model="m", status="done", prompt_id="", prompt="",
                              seed=0, size="", width=1920, height=1080, duration_seconds=5,
                              images=["x.mp4"], fps=16)
    assert finishing.labels(full)["sharper"] == ["1080p", "1080p"]
    assert finishing.problem(full, {"sharper": True}) == "it is as large as it gets already"
    small = full.model_copy(update={"width": 832, "height": 480})
    assert finishing.labels(small) == {"sharper": ["480p", "720p"],
                                       "smoother": ["16 fps", "32 fps"]}
    assert finishing.cost(small, {"smoother": True}) < finishing.cost(small, BOTH)


def test_it_follows_the_video_package_limits():
    pkg = load_package(Path(__file__).parents[1] / "models" / "video")
    assert finishing.limit(pkg, "upscale") == 15.0
    assert finishing.limit(pkg, "interpolate") == 60.0
    assert {"video", "scale", "seed"} <= set(workflow_mod.inputs_of(pkg, "upscale"))
    assert "video" in workflow_mod.inputs_of(pkg, "interpolate")


@pytest.mark.asyncio
async def test_an_image_or_a_long_video_is_not_improved(video_pkg):
    image = _image()
    out = await finishing.improve_video(image, smoother=True)
    assert out.is_error and "not a video" in _out(out)["error"]
    _, video = await _scene(1)
    gen = _gen(video)
    gen.duration_seconds = 90
    gen_mod.save_generation(server.settings().generations_dir, gen)
    out = await finishing.improve_video(video, smoother=True)
    assert out.is_error and "up to 60 s" in _out(out)["error"]
    assert "improve_seconds" not in json.loads(json.dumps(finishing.state(gen)))


@pytest.mark.asyncio
async def test_the_editor_still_shows_and_stops_an_improvement_after_an_edit(video_pkg):
    sid, video = await _scene(1)
    video_pkg.slow["on"] = True
    await scene_server.scene_edit(sid, quality={"smoother": True}, action="improve")
    s = scenes.load(server.settings().data_dir, sid)
    edited = [{**b.model_dump(), "prompt": "it sits"} for b in s.blocks]
    out = _out(await scene_server.scene_edit(sid, version=s.version, blocks=edited))
    assert out["improving"] is True and "improve_seconds" not in out
    out = _out(await scene_server.scene_edit(sid, action="stop"))
    assert out.get("improve_stopping") is True
    found = await _done(video)
    assert not found.get("result_id")


@pytest.mark.asyncio
async def test_a_stop_right_after_the_start_is_kept(video_pkg):
    _, video = await _scene(1)
    with finishing._lock:
        finishing.start_final(_gen(video), BOTH)
        assert finishing.stop_final(video) is True
    found = await _done(video)
    assert not found.get("result_id") and not found.get("error")


@pytest.mark.asyncio
async def test_another_version_of_one_block_does_not_improve_the_scene(video_pkg):
    sid, _ = await _scene()
    await scene_server.scene_edit(sid, quality={"smoother": True})
    s = scenes.load(server.settings().data_dir, sid)
    await scene_server.scene_edit(sid, render=[s.blocks[1].id])
    s = await _settled(sid)
    assert not s.improve_after and not video_pkg


@pytest.mark.asyncio
async def test_a_chosen_quality_that_cannot_be_made_is_told(video_pkg, monkeypatch):
    sid, video = await _scene(1)
    gen = _gen(video)
    gen.duration_seconds = 90
    gen_mod.save_generation(server.settings().generations_dir, gen)
    scene = scenes.load(server.settings().data_dir, sid)
    scene.quality, scene.improve_after = {"smoother": True}, True
    monkeypatch.setattr(scene_server, "_final_source", lambda sc, pl=None: _gen(video))
    scene_server._improve_after(scene)
    assert not scene.improve_after and not finishing.entry(video).get("finalizing")
    assert "up to 60 s" in finishing.entry(video)["error"]


def test_a_run_of_a_process_that_is_gone_is_lost_soon():
    assert finishing._running(os.getpid()) and not finishing._running(None)


# --- the anime upscaler -------------------------------------------------------------

@pytest.fixture
def anima_is_anime(monkeypatch):
    """`anima` (the package of the test images) stands for a package marked anime."""
    monkeypatch.setattr(finishing, "_anime_package", lambda name: name == "anima")


def _upload(model: str = "", source_id: str | None = None) -> str:
    cfg = server.settings()
    gen_id = gen_mod.new_generation_id()
    gen_mod.save_generation(cfg.generations_dir, gen_mod.Generation(
        id=gen_id, model=model, status="done", prompt_id="", prompt="", seed=0, size="",
        width=64, height=48, images=[str(cfg.images_dir / f"{gen_id}.mp4")], source_id=source_id))
    return gen_id


@pytest.mark.asyncio
async def test_a_video_from_an_anime_picture_looks_anime_all_the_way_down(video_pkg,
                                                                         anima_is_anime):
    sid, joined = await _scene()
    scene = scenes.load(server.settings().data_dir, sid)
    # The joined video has no source: its scene says what it is made from.
    assert _gen(joined).source_id is None and finishing.look_of(_gen(joined)) == "anime"
    assert finishing.scene_look(scene) == "anime"
    clip = scene.takes[scene.blocks[1].id][0].clip_id
    assert finishing.look_of(_gen(clip)) == "anime"
    # An uploaded video, and a video made from it, have nothing anime up their chain.
    upload = _upload()
    assert finishing.look_of(_gen(upload)) == "realistic"
    assert finishing.look_of(_gen(_upload("clips", upload))) == "realistic"


def test_a_chain_that_loops_ends(comfy, anima_is_anime):  # noqa: F811
    a, b = _upload(), _upload()
    for gen_id, source in ((a, b), (b, a)):
        gen = _gen(gen_id)
        gen.source_id = source
        gen_mod.save_generation(server.settings().generations_dir, gen)
    assert finishing.look_of(_gen(a)) == "realistic"


@pytest.mark.asyncio
async def test_an_anime_scene_is_made_larger_by_the_anime_upscaler(video_pkg, anima_is_anime):
    sid, video = await _scene(1)
    await scene_server.scene_edit(sid, quality={"sharper": True, "smoother": True},
                                  action="improve")
    found = await _done(video)
    assert [n for n, _ in video_pkg] == ["upscale_anime", "interpolate"]
    # The anime upscaler takes no seed (an input it lacks would be refused).
    assert "seed" not in video_pkg[0][1]
    assert found["made_look"] == "anime" and found["want"]["look"] == "anime"
    # Asked again as realistic: the larger picture is made again, smoother on top.
    gen = _gen(video)
    assert finishing.wanted(gen, look="anime") == {**BOTH, "look": "anime"}
    want = finishing.wanted(gen, look="realistic")
    assert want == {**BOTH, "look": "realistic"} and finishing.cost(gen, want) > 0
    video_pkg.clear()
    finishing.start_final(gen, want)
    found = await _done(video)
    assert [n for n, _ in video_pkg] == ["upscale", "interpolate"]
    assert "seed" in video_pkg[0][1] and found["made_look"] == "realistic"


@pytest.mark.asyncio
async def test_without_the_anime_file_it_is_made_with_seedvr2_and_told(video_pkg,
                                                                      anima_is_anime,
                                                                      monkeypatch):
    _, video = await _scene(1)

    async def lacking(pkg, name):
        return "the file x is not installed"

    monkeypatch.setattr(finishing, "_lacks", lacking)
    finishing.start_final(_gen(video), finishing.wanted(_gen(video), sharper=True))
    found = await _done(video)
    assert [n for n, _ in video_pkg] == ["upscale"] and found["made_look"] == "realistic"
    assert "not installed" in finishing.state(_gen(video))["improve_note"]
    # It answers the anime ask: asked again, it is so already; smoother is made alone.
    gen = _gen(video)
    assert finishing.problem(gen, finishing.wanted(gen, sharper=True)) == "it is so already"
    video_pkg.clear()
    finishing.start_final(gen, finishing.wanted(gen, smoother=True))
    found = await _done(video)
    assert [n for n, _ in video_pkg] == ["interpolate"]
    assert found["made_look"] == "realistic" and found["made_for"] == "anime"


@pytest.mark.asyncio
async def test_the_chat_names_the_look_and_refuses_an_unknown_one(video_pkg, anima_is_anime,
                                                                 monkeypatch):
    _, video = await _scene(1)
    monkeypatch.setattr(server, "_request_headers",
                        lambda ctx: {"x-arthouse-chat-id": "c", "x-arthouse-user-message-id": "m"})
    out = _out(await finishing.improve_video(video, sharper=True))
    assert "redrawn as anime" in out["ask_user"]
    out = await finishing.improve_video(video, sharper=True, look="cartoon")
    assert out.is_error and "anime or realistic" in _out(out)["error"]


def test_the_anime_upscaler_is_a_final_step_of_the_video_package():
    pkg = load_package(Path(__file__).parents[1] / "models" / "video")
    assert "upscale_anime" in pkg.draft.final
    assert finishing.limit(pkg, "upscale_anime") == 15.0
    assert set(workflow_mod.inputs_of(pkg, "upscale_anime")) == {"video", "scale"}
    assert finishing.upscaler(pkg, "anime") == "upscale_anime"
    assert finishing.upscaler(pkg, "realistic") == finishing.upscaler(pkg, None) == "upscale"
    anima = load_package(Path(__file__).parents[1] / "models" / "anima")
    assert anima.look == "anime"


@pytest.mark.asyncio
async def test_a_video_made_larger_before_looks_counts_for_either(video_pkg, anima_is_anime):
    sid, video = await _scene(1)
    finishing.start_final(_gen(video), {"sharper": True, "smoother": False, "look": "realistic"})
    await _done(video)
    # As an entry written before this change: no look kept.
    finishing._update(video, made_look=None, made_for=None)
    video_pkg.clear()
    await scene_server.scene_edit(sid, quality={"sharper": True, "smoother": True},
                                  action="improve")
    await _done(video)
    assert [n for n, _ in video_pkg] == ["interpolate"]


@pytest.mark.asyncio
async def test_an_older_joined_video_still_finds_its_scene(video_pkg, anima_is_anime):
    sid, joined = await _scene()
    assert _gen(joined).params[finishing.SCENE_PARAM] == sid
    scene = scenes.load(server.settings().data_dir, sid)
    scene.result_id = None  # joined again since
    scenes.save(server.settings().data_dir, scene)
    assert finishing.look_of(_gen(joined)) == "anime"


def test_text_in_the_params_is_not_taken_for_a_generation(comfy, anima_is_anime):  # noqa: F811
    gen_id = _upload()
    gen = _gen(gen_id)
    gen.params = {"prompt": "a" * 300, "odd": "x\x00y", "files": ["b" * 400]}
    gen_mod.save_generation(server.settings().generations_dir, gen)
    assert finishing.look_of(_gen(gen_id)) == "realistic"


@pytest.mark.asyncio
async def test_a_look_alone_asks_for_a_larger_picture(video_pkg, anima_is_anime, monkeypatch):
    _, video = await _scene(1)
    monkeypatch.setattr(server, "_request_headers",
                        lambda ctx: {"x-arthouse-chat-id": "c", "x-arthouse-user-message-id": "m"})
    out = _out(await finishing.improve_video(video, look="realistic"))
    assert out["status"] == "needs_yes" and "redrawn as realistic" in out["ask_user"]


@pytest.mark.asyncio
async def test_a_quality_this_comfyui_cannot_make_is_said_before_promising(video_pkg,
                                                                          monkeypatch):
    sid, video = await _scene()
    lacks = {"types": [], "values": [{"node": "1", "input": "unet_name",
                                      "value": "seedvr2_3b_fp8_e4m3fn.safetensors"}]}

    async def states():
        return {"video.upscale": lacks, "video.interpolate": {}}
    monkeypatch.setattr(server, "_workflow_states", states)
    monkeypatch.setattr(server, "_lacks_package_files", lambda pkg, lacking: True)
    monkeypatch.setattr(server, "_package_remedy", lambda pkg: "ask, then install_package")
    out = _out(await finishing.improve_video(video, sharper=True, smoother=True,
                                             user_confirmed="yes"))
    assert out["status"] == "error" and out["install_package"] == "video"
    assert "a sharper picture" in out["error"] and not finishing.entry(video).get("finalizing")
    # A smoother video alone needs none of it: it goes on to ask, as before.
    out = _out(await finishing.improve_video(video, smoother=True))
    assert out["status"] == "needs_yes"
    # Choosing a sharper picture in the editor says so at once, and saves nothing.
    refused = _out(await scene_server.scene_edit(sid, quality={"sharper": True, "x": 1}))
    assert "a sharper picture" in refused["error"] and "Leave it off" in refused["error"]
    from arthouse import scenes
    assert not any(scenes.load(server.settings().data_dir, sid).quality.values())
    ok = _out(await scene_server.scene_edit(sid, quality={"smoother": True}))
    assert "error" not in ok


def _page_view(sid: str) -> dict:
    return scene_server.view(scenes.load(server.settings().data_dir, sid), for_page=True)


@pytest.mark.asyncio
async def test_one_editor_tells_the_chat_once_when_the_video_is_done(video_pkg):
    sid, video = await _scene()
    assert _page_view(sid)["tell"] == video
    told = _out(await scene_server.scene_edit(sid, action="tell", block=video))
    assert told["tell"] is True and "tell" not in _page_view(sid)
    again = _out(await scene_server.scene_edit(sid, action="tell", block=video))
    assert again["tell"] is False
    # A video it does not name is not told.
    assert _out(await scene_server.scene_edit(sid, action="tell", block="other"))["tell"] is False


@pytest.mark.asyncio
async def test_the_ways_to_improve_are_offered_once_and_a_pick_is_the_yes(video_pkg,
                                                                         monkeypatch):
    sid, video = await _scene()
    said = {"x-arthouse-chat-id": "chat1", "x-arthouse-user-message-id": "m1"}
    monkeypatch.setattr(server, "_request_headers", lambda ctx: dict(said))
    view = _out(await scene_server.get_scene(sid))
    assert "no sharper or smoother" in view["next"] and video in view["next"]
    out = _out(await finishing.improve_video(video))
    picks = [(o["number"], o["sharper"], o["smoother"]) for o in out["options"]]
    assert picks == [(1, True, True), (2, True, False), (3, False, True)]
    assert all(o["minutes"] >= 1 and "needs" not in o for o in out["options"])
    assert "numbered list" in out["next"] and not finishing.entry(video).get("finalizing")
    # Offered once: the scene no longer says to offer it.
    assert "no sharper or smoother" not in _out(await scene_server.get_scene(sid))["next"]
    # The pick, in the next message, starts it: no second question.
    said["x-arthouse-user-message-id"] = "m2"
    out = _out(await finishing.improve_video(video, smoother=True, user_confirmed="3"))
    assert out.get("improving") or out.get("improved"), out
    await _done(video)
    assert [n for n, _ in video_pkg] == ["interpolate"]
    view = _out(await scene_server.get_scene(sid))
    names = view["quality_labels"]
    assert f"raised from {names['smoother'][0]}" in view["next"]
    assert f"It is {names['sharper'][0]}, {names['smoother'][1]}" in view["next"]
    assert "do not offer" not in view["next"] and "quality_new" not in view


@pytest.mark.asyncio
async def test_the_yes_to_installing_the_package_covers_the_improvement(video_pkg,
                                                                       monkeypatch):
    sid, video = await _scene()
    said = {"x-arthouse-chat-id": "chat1", "x-arthouse-user-message-id": "m1"}
    monkeypatch.setattr(server, "_request_headers", lambda ctx: dict(said))
    lacks = {"types": [], "values": [{"node": "1", "input": "unet_name", "value": "x"}]}
    states = {"video.upscale": lacks, "video.interpolate": {}}

    async def now():
        return states
    monkeypatch.setattr(server, "_workflow_states", now)
    monkeypatch.setattr(server, "_lacks_package_files", lambda pkg, lacking: True)
    monkeypatch.setattr(server, "_package_remedy", lambda pkg: "ask, then install_package")
    offered = _out(await finishing.improve_video(video))
    assert [o.get("needs") for o in offered["options"]] == [
        "install_package video first", "install_package video first", None]
    # The same message cannot pick: nothing is noted for the install's yes.
    out = _out(await finishing.improve_video(video, sharper=True, user_confirmed="2"))
    assert "Once it is installed" not in out["next"]
    said["x-arthouse-user-message-id"] = "m2"
    out = _out(await finishing.improve_video(video, sharper=True, user_confirmed="2"))
    assert out["install_package"] == "video" and "Once it is installed" in out["next"]
    # Installed; the yes to installing, in a later message, starts it.
    states["video.upscale"] = {}
    said["x-arthouse-user-message-id"] = "m3"
    out = _out(await finishing.improve_video(video, sharper=True, user_confirmed="sim"))
    assert out.get("improving") or out.get("improved"), out
    await _done(video)


@pytest.mark.asyncio
async def test_an_improvement_the_chat_starts_is_the_scenes_and_its_editor_tells(
        video_pkg, monkeypatch):
    sid, video = await _scene()
    await scene_server.scene_edit(sid, action="tell", block=video)
    said = {"x-arthouse-chat-id": "chat1", "x-arthouse-user-message-id": "m1"}
    monkeypatch.setattr(server, "_request_headers", lambda ctx: dict(said))
    monkeypatch.setattr(server, "_offers_pages", lambda ctx: True)
    monkeypatch.setattr(server, "_page_seen", lambda ctx, kind: True)
    monkeypatch.setattr(scene_server, "_editor_offered", lambda ctx: True)
    monkeypatch.setattr(scene_server, "_editor_shown", lambda ctx: True)
    scene_server._read_at.pop(sid, None)
    video_pkg.slow["on"] = True
    await finishing.improve_video(video, smoother=True)
    said["x-arthouse-user-message-id"] = "m2"
    out = _out(await finishing.improve_video(video, smoother=True, user_confirmed="sim"))
    # No editor watches the scene: the chat opens it again below.
    assert "show_scene" in out["next"] and sid in out["next"]
    assert scenes.load(server.settings().data_dir, sid).final_source == video
    assert "tell" not in _page_view(sid)  # still running
    video_pkg.slow["on"] = False
    found = await _done(video)
    assert _page_view(sid)["tell"] == found["result_id"]
    assert _out(await scene_server.scene_edit(sid, action="tell",
                                              block=found["result_id"]))["tell"] is True
    # With an editor reading the scene, the chat is not told to open another.
    scene_server.scene_resource(sid)
    other_sid, other = await _scene()
    scene_server.scene_resource(other_sid)
    await finishing.improve_video(other, smoother=True)
    said["x-arthouse-user-message-id"] = "m3"
    out = _out(await finishing.improve_video(other, smoother=True, user_confirmed="sim"))
    assert "show_scene" not in out["next"] and "tells the chat" in out["next"]
    await _done(other)


@pytest.mark.asyncio
async def test_a_stopped_run_tells_nothing(video_pkg):
    sid, video = await _scene()
    with scenes.lock():
        scene = scenes.load(server.settings().data_dir, sid)
        scene_server._stop(scene)
        scenes.save(server.settings().data_dir, scene)
    assert "tell" not in _page_view(sid)


@pytest.mark.asyncio
async def test_the_video_is_told_even_when_its_improvement_failed(video_pkg):
    sid, video = await _scene()
    finishing._update(video, error="not improved: no room")
    assert _page_view(sid)["tell"] == video


@pytest.mark.asyncio
async def test_a_join_alone_is_told_and_a_stopped_improvement_is_not(video_pkg, monkeypatch):
    sid, video = await _scene()
    await scene_server.scene_edit(sid, action="tell", block=video)
    await scene_server.scene_edit(sid, action="join")
    s = await _settled(sid)
    assert s.result_id and s.result_id != video and _page_view(sid)["tell"] == s.result_id
    await scene_server.scene_edit(sid, action="tell", block=s.result_id)
    said = {"x-arthouse-chat-id": "chat1", "x-arthouse-user-message-id": "m1"}
    monkeypatch.setattr(server, "_request_headers", lambda ctx: dict(said))
    video_pkg.slow["on"] = True
    await finishing.improve_video(s.result_id, smoother=True)
    said["x-arthouse-user-message-id"] = "m2"
    await finishing.improve_video(s.result_id, smoother=True, user_confirmed="sim")
    await finishing.improve_video(s.result_id, stop=True)
    video_pkg.slow["on"] = False
    await _done(s.result_id)
    assert "tell" not in _page_view(sid)


@pytest.mark.asyncio
async def test_get_scene_showing_the_video_is_the_telling(video_pkg):
    sid, video = await _scene()
    view = _out(await scene_server.get_scene(sid))
    assert "play_video" in view["next"] and "tell" not in _page_view(sid)


@pytest.mark.asyncio
async def test_a_missing_anime_upscaler_is_not_told_as_missing(video_pkg, anima_is_anime,
                                                              monkeypatch):
    monkeypatch.setattr(server, "_lacks_package_files", lambda pkg, lacking: False)
    _, video = await _scene(1)
    want = finishing.wanted(_gen(video), sharper=True)
    assert want["look"] == "anime"
    states = {"video.upscale_anime": {"missing": ["x"]}, "video.upscale": None,
              "video.interpolate": None}
    # SeedVR2 makes it instead (with a note), so nothing is lacking.
    assert await finishing.lacking(_gen(video), want, states) is None
    # A package from before it (no such workflow): SeedVR2 is what is checked.
    assert await finishing.lacking(_gen(video), want, {"video.interpolate": None,
                                                       "video.upscale": None}) is None
    short = await finishing.lacking(_gen(video), want, {"video.interpolate": None,
                                                        "video.upscale": {"missing": ["y"]}})
    assert short is not None and "sharper picture" in short["error"]
