"""A block's line of speech: what it asks of the clip, its audio made in the character's
voice before the clip, and what the editor and the assistant are told of it."""
from __future__ import annotations

import asyncio
import json
import time
from types import SimpleNamespace

import httpx
import pytest

from arthouse import elements as elements_mod
from arthouse import elements_server, scene_lines, scene_server, scenes, server
from arthouse.modelpkg import load_package
from arthouse.render import workflow as workflow_mod
from arthouse.render.client import ComfyClient
from arthouse.scenes import Block, Line, Scene, Speaker, Speech, Take, Who
from tests.test_character_voice import _audio, _sound, _told
from tests.test_audio import public  # noqa: F401  (a fixture)
from tests.test_edit import world  # noqa: F401  (a fixture)
from tests.test_scenes import MODELS, _out, _settled, _video

SAYS = "Você chegou bem na hora."
VOICES = {"mira": Speaker("Mira", "v1"), "leo": Speaker("Leo", None)}


@pytest.fixture(scope="module")
def h3():
    return load_package(MODELS / "h3")


def _block(who: str = "mira", text: str = SAYS, prompt: str = "She looks up") -> Block:
    return Block(id="a", kind="gen", start="i1", prompt=prompt, who=[Who(id=who)],
                 speech=Speech(who=who, text=text))


def _scene(*blocks: Block) -> Scene:
    return Scene(id="scene-test-0001", model="h3", blocks=list(blocks))


def _plan(scene: Scene, h3, voices=VOICES) -> dict:
    return scenes.plans(scene, h3, voices=voices)[-1]


def _said(scene: Scene, h3, seconds: float, gen_id: str = "l1") -> None:
    scenes.keep_line(scene, "a", Line(generation_id=gen_id, seconds=seconds,
                                      key=_plan(scene, h3)["speech"]["key"]))


# --- what it asks of the clip ---------------------------------------------------------------

def test_a_line_makes_its_block_as_long_as_it_needs(h3):
    scene = _scene(_block())
    assert _plan(scene, h3)["speech"]["line"] is None and _plan(scene, h3)["seconds"] == 5
    _said(scene, h3, 7.4)
    plan = _plan(scene, h3)
    assert (plan["min_seconds"], plan["seconds"]) == (8, 8) and scene.blocks[0].seconds == 5
    assert not plan["warnings"]
    scene.blocks[0].seconds = 10
    assert _plan(scene, h3)["seconds"] == 10
    _said(scene, h3, 15.2, "l2")
    assert "split it in two blocks" in _plan(scene, h3)["problem"]
    assert _plan(scene, h3)["state"] == "invalid"


def test_what_is_said_and_the_voice_date_the_clip_and_come_back(h3):
    scene = _scene(_block())
    _said(scene, h3, 3)
    scene.takes["a"] = [Take(generation_id="g", clip="c", clip_id="c", sig=_plan(scene, h3)["sig"])]
    assert _plan(scene, h3)["state"] == "ready"
    assert _plan(scene, h3, {"mira": Speaker("Mira", "v2")})["state"] == "stale"
    scene.blocks[0].speech = Speech(who="mira", text="Outra frase.")
    assert _plan(scene, h3)["state"] == "stale"
    _said(scene, h3, 3, "l2")
    scene.blocks[0].speech = Speech(who="mira", text=SAYS)
    assert _plan(scene, h3)["state"] == "ready"
    # Made again, it is another audio: the clip follows.
    _said(scene, h3, 3, "l3")
    assert _plan(scene, h3)["state"] == "stale"
    assert [x.generation_id for x in scene.lines["a"]] == ["l2", "l3"]


def test_a_block_that_says_nothing_signs_as_before(h3):
    silent = Block(id="a", kind="gen", start="i1", prompt="She looks up")
    # As signed before blocks could speak: the clips people have stay in use.
    assert _plan(_scene(silent), h3)["sig"] == "dd3926ed8e00083b"
    assert "speech" not in _plan(_scene(silent), h3)
    for empty in ("", " ... ", "<>"):
        assert Block(id="a", kind="gen", speech={"who": "mira", "text": empty}).speech is None
    assert Speech(who="mira", text=" a <d>b\n c").text == "a d b c"


@pytest.mark.parametrize("change, why", [
    ({"who": []}, "Mira says its line and is not in the block"),
    ({"end": "i1"}, "takes no line"),
    ({"prompt": "She says <d>Oi</d>"}, "keep one")])
def test_a_line_that_cannot_be_said_says_why(h3, change, why):
    assert why in _plan(_scene(_block().model_copy(update=change)), h3)["problem"]


def test_who_cannot_speak_is_told_apart(h3):
    assert "Leo has no voice yet" in _plan(_scene(_block(who="leo")), h3)["problem"]
    assert "no longer in the elements" in _plan(_scene(_block()), h3, {})["problem"]
    wan = load_package(MODELS / "wan22")
    assert "takes no line" in _plan(_scene(_block()), wan)["problem"]


def test_a_finished_video_has_no_line(h3):
    block = Block(id="a", kind="video", media="v1", speech=Speech(who="mira", text=SAYS))
    scenes.normalize([block], h3.timeline)
    assert block.speech is None


# --- the prompt -------------------------------------------------------------------------

def test_the_prompt_says_who_speaks_and_the_words(world, h3):  # noqa: F811
    _, cfg, source = world
    mira = _mira(cfg)
    scene = _scene()
    text = lambda b, how="image": elements_server.spoken_text(scene, b, how, h3.timeline)  # noqa: E731
    assert text(_block(who=mira)) == (
        f"She looks up. the character speaks. the character (S1) says: <d>{SAYS}</d> "
        "Then the character closes the lips and stays silent")
    fields = "overall_soundscape: Rain.\n\nnon_diegetic_music: N/A"
    assert text(_block(who=mira, prompt=f"She looks up.\n\n{fields}")).endswith(f"\n\n{fields}")
    # Beside another character, the name alone would not say which of them speaks.
    elements_server.elements("add", name="Leo", traits="tall", generation_id=source.id)
    leo = elements_mod.find(cfg.data_dir, "Leo").id
    both = text(_block(mira).model_copy(update={"who": [Who(id=mira), Who(id=leo)]}))
    assert (f"Mira (green eyes) speaks. Mira (S1) says: <d>{SAYS}</d> "
            "Then Mira closes the lips and stays silent") in both
    # A name said, or marks of the format, change nothing outside the line.
    assert "<d>Oi, Leo! {who}</d>" in text(_block(who=mira, text="Oi, @Leo! {who}"))


def _mira(cfg, name: str = "Mira") -> str:
    gen = _audio(cfg)
    _told(elements_server.elements("add", name=name, traits="green eyes", generation_id=gen.id))
    return elements_mod.find(cfg.data_dir, name).id


# --- made against a fake ComfyUI ----------------------------------------------------------

class SpeechComfy:
    """Says a line (a graph with the voice node) in `seconds`, or makes a clip."""

    def __init__(self, clip: bytes):
        self.clip, self.seconds, self.graphs = clip, 3.0, []
        self.fails = self.holds = False
        self.cancelled = 0

    def says(self, graph: dict) -> bool:
        return any(n["class_type"].startswith("VoxCPM") for n in graph.values())

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/api/upload/image":
            return httpx.Response(200, json={"name": f"up{len(self.graphs)}", "subfolder": ""})
        if path == "/api/prompt":
            self.graphs.append(json.loads(request.content)["prompt"])
            return httpx.Response(200, json={"prompt_id": f"p{len(self.graphs)}"})
        if path.startswith("/api/history/"):
            pid = path.rsplit("/", 1)[1]
            if self.holds:
                return httpx.Response(200, json={})
            if self.says(self.graphs[int(pid[1:]) - 1]):
                if self.fails:
                    return httpx.Response(200, json={pid: {"outputs": {}, "status": {
                        "status_str": "error", "completed": False, "messages": [
                            ["execution_error", {"exception_message": "no room on the card"}]]}}})
                out = {"2": {"audio": [{"filename": "a.flac", "subfolder": "", "type": "output"}]}}
            else:
                out = {"20": {"images": [{"filename": "c.mp4", "subfolder": "", "type": "output"}],
                              "animated": [True]}}
            return httpx.Response(200, json={pid: {"outputs": out, "status": {
                "status_str": "success", "completed": True}}})
        if path == "/api/view":
            sound = request.url.params["filename"].endswith("flac")
            return httpx.Response(200, content=_sound(self.seconds) if sound else self.clip)
        if path == "/api/queue":
            running = [[0, f"p{len(self.graphs)}", {}, {}, []]] if self.holds else []
            if request.method == "POST":
                self.cancelled += 1
            return httpx.Response(200, json={"queue_running": running, "queue_pending": []})
        if path == "/api/interrupt":
            self.cancelled, self.holds = self.cancelled + 1, False
            return httpx.Response(200, json={})
        return httpx.Response(404)


@pytest.fixture
def stage(world, monkeypatch, tmp_path):  # noqa: F811
    _, cfg, source = world
    fake = SpeechComfy(_video(tmp_path / "c.mp4", 24).read_bytes())
    client = lambda *_: ComfyClient(  # noqa: E731
        "http://comfy.test", transport=httpx.MockTransport(fake))
    monkeypatch.setattr(server, "_client", client)
    monkeypatch.setattr(server, "_client_of", client)

    async def info(client=None):
        return {}
    monkeypatch.setattr(server, "_object_info", info)
    monkeypatch.setattr(workflow_mod, "missing", lambda *a, **k: {})
    monkeypatch.setattr(scene_lines, "STEP", 0.05)
    monkeypatch.setattr(server, "_ready", None)
    scene_lines._errors.clear()
    return SimpleNamespace(fake=fake, cfg=cfg, image=source.id, mira=_mira(cfg))


def _plan_scene(stage, *more: dict) -> dict:
    out = _out(scene_server.plan_scene("h3", [
        {"id": "a", "start": stage.image, "prompt": "She looks up",
         "speech": {"who": "Mira", "text": SAYS}}, *more]))
    assert "error" not in out, out
    return out


async def _line_settled(sid: str) -> dict:
    end = time.monotonic() + 10
    while time.monotonic() < end:
        view = _view(sid)
        if not view.get("saying"):
            return view
        await asyncio.sleep(0.05)
    raise AssertionError("the line did not settle")


def _view(sid: str) -> dict:
    return json.loads(scene_server.scene_resource(sid))


@pytest.mark.asyncio
async def test_a_scene_says_its_lines_then_makes_the_clips_around_them(stage):
    out = _plan_scene(stage, {"id": "b", "start": stage.image, "joined": False, "prompt": "She nods",
                              "speech": {"who": "@Mira", "text": "Vamos."}})
    # The assistant names who speaks; they are in the block and in the scene by it.
    assert out["blocks"][0]["speech"]["who"] == stage.mira
    assert [w["id"] for w in out["blocks"][0]["who"]] == [stage.mira]
    stage.fake.seconds = 7.4
    sid = out["scene_id"]
    assert _out(await scene_server.render_scene(sid))["generating"]
    scene = await _settled(sid)
    assert not scene.errors
    # Both lines first (one load of the voice model), then the clips.
    assert [stage.fake.says(g) for g in stage.fake.graphs] == [True, True, False, False]
    clip = stage.fake.graphs[2]
    assert clip["13"]["inputs"]["value"] == 8 and "70" in clip
    assert f"<d>{SAYS}</d>" in clip["15"]["inputs"]["prompt"]
    # Nothing changed: made again, a clip keeps its line.
    await scene_server.render_scene(sid, blocks=["a"])
    await _settled(sid)
    assert [stage.fake.says(g) for g in stage.fake.graphs[4:]] == [False]
    told = _out(await scene_server.get_scene(sid))["blocks"][0]
    assert told["line"]["seconds"] == 7.4 and "url" not in told["line"]


@pytest.mark.asyncio
async def test_the_editor_hears_a_line_before_the_clip(stage, public):
    out = _plan_scene(stage)
    sid, version = out["scene_id"], out["version"]
    made = _out(await scene_server.scene_edit(sid, action="line", block="a"))
    assert made["saying"] and made["blocks"][0]["line_making"]
    block = (await _line_settled(sid))["blocks"][0]
    assert block["line"]["text"] == SAYS and block["line"]["who"] == stage.mira
    assert block["line"]["needs"] == 4 and block["line"]["url"] and block["plan"]["state"] == "none"
    assert _view(sid)["version"] == version  # what is typed meanwhile is not outdated
    # There already: only `again` makes another.
    await scene_server.scene_edit(sid, action="line", block="a")
    await _line_settled(sid)
    assert len(stage.fake.graphs) == 1
    await scene_server.scene_edit(sid, action="line", block="a", again=True)
    again = (await _line_settled(sid))["blocks"][0]
    assert len(stage.fake.graphs) == 2
    assert again["line"]["generation_id"] != block["line"]["generation_id"]
    # Kept for arthouse: not offered as an audio of the person's.
    assert again["line"]["generation_id"] not in server._recent_media("audio")


@pytest.mark.asyncio
async def test_a_line_that_fails_says_so_and_only_its_block_stops(stage):
    out = _plan_scene(stage, {"id": "b", "start": stage.image, "joined": False, "prompt": "A bird"})
    sid = out["scene_id"]
    stage.fake.fails = True
    await scene_server.scene_edit(sid, action="line", block="a")
    block = (await _line_settled(sid))["blocks"][0]
    assert "no room on the card" in block["line_error"]
    await scene_server.render_scene(sid)
    scene = await _settled(sid)
    assert "its line could not be made" in scene.errors["a"] and list(scene.takes) == ["b"]
    # Another text has not failed.
    changed = _out(await scene_server.scene_edit(sid, version=_view(sid)["version"], blocks=[
        {"id": "a", "speech": {"who": stage.mira, "text": "Outra."}}, {"id": "b"}]))
    assert "line_error" not in changed["blocks"][0]


@pytest.mark.asyncio
async def test_stop_drops_the_line_being_made(stage):
    sid = _plan_scene(stage)["scene_id"]
    stage.fake.holds = True
    await scene_server.render_scene(sid)
    end = time.monotonic() + 5
    while not stage.fake.graphs and time.monotonic() < end:
        await asyncio.sleep(0.05)
    await scene_server.scene_edit(sid, action="stop")
    scene = await _settled(sid)
    end = time.monotonic() + 5
    while scene_server._job_alive(sid) and time.monotonic() < end:
        await asyncio.sleep(0.05)
    scene = scenes.load(stage.cfg.data_dir, sid)
    assert stage.fake.cancelled and not scene.errors and not scene.lines
    assert len(stage.fake.graphs) == 1


@pytest.mark.asyncio
async def test_without_the_voice_package_it_is_said_before_queuing(stage, monkeypatch):
    sid = _plan_scene(stage)["scene_id"]
    monkeypatch.setattr(workflow_mod, "missing", lambda pkg, *a, **k: (
        {"nodes": ["VoxCPM_TTS"]} if pkg.name == "voice" else {}))
    out = _out(await scene_server.render_scene(sid))
    assert out["install_package"] == "voice" and not stage.fake.graphs
    assert not scenes.load(stage.cfg.data_dir, sid).queue
    # And the editor shows no line to write.
    assert _view(sid)["caps"]["speech"]["image"] is True
    monkeypatch.setattr(server, "_ready", frozenset({"scenes", "speech"}))
    assert not any(_view(sid)["caps"]["speech"].values())


def test_the_editor_knows_who_has_a_voice_and_what_takes_a_line(stage):
    elements_server.elements("add", name="Leo", traits="tall", generation_id=stage.image)
    view = _view(_plan_scene(stage)["scene_id"])
    assert {e["name"]: e["voice"] for e in view["element_entries"]} == {"Mira": True, "Leo": False}
    assert view["caps"]["speech"] == {"image": True, "image_end": True, "loop": False,
                                      "continue": True, "text": True}


@pytest.mark.asyncio
async def test_a_clip_waits_for_the_line_being_made_again(stage):
    sid = _plan_scene(stage)["scene_id"]
    await scene_server.scene_edit(sid, action="line", block="a")
    await _line_settled(sid)
    await scene_server.scene_edit(sid, action="line", block="a", again=True)
    await scene_server.render_scene(sid)
    await _settled(sid)
    assert [stage.fake.says(g) for g in stage.fake.graphs] == [True, True, False]
    assert _view(sid)["blocks"][0]["plan"]["state"] == "ready"


@pytest.mark.asyncio
async def test_a_line_that_fails_again_says_so_and_keeps_the_one_it_had(stage, public):
    sid = _plan_scene(stage)["scene_id"]
    await scene_server.scene_edit(sid, action="line", block="a")
    had = (await _line_settled(sid))["blocks"][0]["line"]
    stage.fake.fails = True
    await scene_server.scene_edit(sid, action="line", block="a", again=True)
    block = (await _line_settled(sid))["blocks"][0]
    assert block["line"] == had and "no room on the card" in block["line_error"]


@pytest.mark.asyncio
async def test_a_line_behind_other_work_is_waited_for(stage, monkeypatch):
    monkeypatch.setattr(scene_lines, "WAIT", 0.1)
    waits = {"n": 0}

    async def queued(self, prompt_id, **_):
        waits["n"] += 1
        stage.fake.holds = waits["n"] < 3
        return "pending"
    monkeypatch.setattr(ComfyClient, "queued", queued)
    stage.fake.holds = True
    sid = _plan_scene(stage)["scene_id"]
    await scene_server.scene_edit(sid, action="line", block="a")
    block = (await _line_settled(sid))["blocks"][0]
    assert waits["n"] >= 3 and block["line"] and "line_error" not in block


@pytest.mark.asyncio
async def test_a_line_whose_audio_is_gone_is_made_again(stage):
    sid = _plan_scene(stage)["scene_id"]
    await scene_server.scene_edit(sid, action="line", block="a")
    line = (await _line_settled(sid))["blocks"][0]["line"]["generation_id"]
    for path in stage.cfg.generations_dir.glob(f"{line}*"):
        path.unlink()
    assert "line" not in _view(sid)["blocks"][0]
    await scene_server.render_scene(sid)
    assert not (await _settled(sid)).errors
    assert [stage.fake.says(g) for g in stage.fake.graphs] == [True, True, False]


@pytest.mark.asyncio
async def test_a_block_whose_speaker_is_gone_can_be_sent_again(stage):
    out = _plan_scene(stage)
    elements_server.elements("remove", name="Mira", scene_id=out["scene_id"])
    _told(elements_server.elements("remove", name="Mira"))
    block = {"id": "a", "prompt": "She turns", "speech": {"who": stage.mira, "text": SAYS}}
    changed = _out(await scene_server.scene_update(out["scene_id"], out["version"], [block]))
    assert "error" not in changed, changed
    assert "no longer in the elements" in changed["blocks"][0]["plan"]["problem"]
