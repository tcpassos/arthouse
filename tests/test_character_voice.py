"""A character's voice in the elements: kept from an audio, said with `@Name`, brought in
as a recording, and made and tested on the Elements page."""
from __future__ import annotations

import asyncio
import base64
import json
import math
from array import array
from types import SimpleNamespace

import httpx
import pytest

from arthouse import attachments, elements_page, elements_server, modelpkg, server, voices
from arthouse import elements as elements_mod
from arthouse import elements_work as work
from arthouse.render import generate as gen_mod
from arthouse.render import workflow as workflow_mod
from arthouse.render.client import ComfyClient
from tests.test_edit import world  # noqa: F401  (a fixture)
from tests.test_elements_page import _out, _page, _save, _settle
from tests.test_render import FakeComfy

WORDS = "Eu cheguei nesta cidade num dia de chuva."
ABOUT = "A mature woman, very deep voice, calm"


def _sound(seconds: float = 5.0, rate: int = 24_000, loud: int = 9000) -> bytes:
    return voices.flac(voices.Recording(array("h", [
        int(loud * math.sin(i / 9)) for i in range(int(seconds * rate))]), rate))


def _audio(cfg, gen_id: str = "20260102-000000-aaaa", sound: bytes | None = None,
           **more) -> gen_mod.Generation:
    path = cfg.images_dir / f"{gen_id}.flac"
    path.write_bytes(sound or _sound())
    gen = gen_mod.Generation(**{
        "id": gen_id, "model": "voice", "operation": "design", "workflow": "design",
        "status": "done", "prompt_id": "x", "prompt": "", "seed": 1, "size": "", "width": 0,
        "height": 0, "images": [str(path)], "duration_seconds": 5.0, "transcript": WORDS,
        "params": {"voice": ABOUT, "text": WORDS}, **more})
    gen_mod.save_generation(cfg.generations_dir, gen)
    return gen


def _told(result) -> dict:
    return json.loads(result[0])


def _mira(cfg, voice: gen_mod.Generation | None = None) -> elements_mod.Entry:
    elements_server.elements("add", name="Mira", traits="green eyes",
                             generation_id=voice.id if voice else None)
    return elements_mod.find(cfg.data_dir, "Mira")


# --- the audio --------------------------------------------------------------------------

def test_an_audio_is_kept_whole_with_its_shape():
    sound = voices.read(_sound(4.0))
    assert (sound.seconds, sound.rate) == (4.0, 24_000)
    assert voices.read(voices.flac(sound)).samples == sound.samples
    half = voices.Recording(sound.samples[:48_000] + array("h", [0] * 48_000), 24_000)
    shape = voices.peaks(half)
    assert len(shape) == voices.PEAKS and shape[0] > 0.9 and shape[-1] == voices.PEAK_MIN


@pytest.mark.parametrize("data, code", [
    (b"not an audio", "not_audio"), (_sound(1.0), "too_short"), (_sound(33.0), "too_long"),
    (_sound(loud=20), "silent"), (b"x" * (voices.MAX_BYTES + 1), "too_large")])
def test_an_audio_that_cannot_be_a_voice_says_why(data, code):
    with pytest.raises(voices.VoiceError) as refused:
        voices.read(data)
    assert refused.value.code == code


# --- in the chat ------------------------------------------------------------------------

def test_an_audio_given_for_a_character_is_their_voice(world):  # noqa: F811
    _, cfg, source = world
    gen = _audio(cfg)
    told = _told(elements_server.elements("add", name="Mira", traits="green eyes",
                                          generation_id=gen.id))
    assert told["entry"]["voice"] == {"about": ABOUT, "says": WORDS, "seconds": 5.0}
    assert '"@Mira"' in told["next"]
    mira = elements_mod.find(cfg.data_dir, "Mira")
    assert mira.voice.from_generation == gen.id and not mira.pictures
    before = elements_mod.used_hash(cfg.data_dir, mira, None, "anima")
    # The copy is the entry's own: the audio it came from may go.
    (cfg.images_dir / f"{gen.id}.flac").unlink()
    assert elements_mod.voice_path(cfg.data_dir, mira, mira.voice).is_file()
    # A picture still goes where pictures go, and leaves the voice.
    elements_server.elements("update", name="Mira", generation_id=source.id)
    mira = elements_mod.find(cfg.data_dir, "Mira")
    assert mira.pictures and mira.voice and "voice" not in mira.field_versions
    assert "voice" not in _told(elements_server.elements("list"))["elements"][0]
    told = _told(elements_server.elements("remove", name="Mira", view="voice"))
    assert told["removed"] == "the voice of Mira"
    mira = elements_mod.find(cfg.data_dir, "Mira")
    assert mira.voice is None and mira.field_versions["voice"] == mira.version
    mira.pictures = []
    assert elements_mod.used_hash(cfg.data_dir, mira, None, "anima") == before


def test_what_cannot_be_a_voice_is_refused_with_the_way_out(world):  # noqa: F811
    _, cfg, _ = world
    _mira(cfg)

    def give(gen, **more):
        out = _told(elements_server.elements("update", name="Mira", generation_id=gen.id, **more))
        return out.get("error", "")
    line = _audio(cfg, "20260102-000000-bbbb", workflow="speak", operation="speak",
                  params={"sample": "20260102-000000-aaaa", "text": "Oi"})
    assert "in the voice 20260102-000000-aaaa" in give(line)
    assert "import_audio" in give(_audio(cfg, "20260102-000000-cccc", transcript=None))
    assert "3 to 30" in give(_audio(cfg, "20260102-000000-dddd", _sound(1.0)))
    good = _audio(cfg)
    assert "without `variant`" in give(good, variant="winter")
    elements_server.elements("add", name="Cafe", kind="place", traits="small")
    told = _told(elements_server.elements("update", name="Cafe", generation_id=good.id))
    assert "only a character" in told["error"]
    assert elements_mod.find(cfg.data_dir, "Mira").voice is None


def _check(inputs: dict, recent=()):
    pkg = server.packages()["voice"]
    return workflow_mod.check(pkg, "speak", inputs, lookup=server._lookup,
                              recent=lambda kind: list(recent))


def test_a_line_takes_the_voice_of_a_character_by_name(world):  # noqa: F811
    _, cfg, _ = world
    _mira(cfg, _audio(cfg))
    values, notes = _check({"sample": "@Mira:winter", "text": "Oi, tudo bem?"})
    ref = gen_mod.load_generation(cfg.generations_dir, values["sample"])
    assert (ref.transcript, ref.duration_seconds) == (WORDS, 5.0)
    assert ref.operation in server.INTERNAL_OPERATIONS and notes == [
        "sample: the voice of @Mira:winter"]
    assert _check({"sample": "@mira", "text": "Oi"})[0]["sample"] == ref.id  # one copy
    # What a corrected call sends keeps the name.
    with pytest.raises(workflow_mod.InputProblems) as refused:
        _check({"sample": "@Mira", "text": ""})
    assert refused.value.send["arguments"]["inputs"]["sample"] == "@Mira"


def test_a_name_with_no_voice_is_refused_saying_how_to_give_one(world):  # noqa: F811
    _, cfg, _ = world
    _mira(cfg)
    with pytest.raises(workflow_mod.InputProblems, match="Mira has no voice yet.*voice.design"):
        _check({"sample": "@Mira", "text": "Oi"})
    with pytest.raises(workflow_mod.InputProblems, match="no one called Bia"):
        _check({"sample": "@Bia", "text": "Oi"})


def test_a_name_with_a_space_is_never_taken_for_a_shorter_one(world):  # noqa: F811
    _, cfg, _ = world
    _mira(cfg, _audio(cfg))
    with pytest.raises(elements_mod.ElementError, match="no one called Mira Sol"):
        elements_server.voice_named("@Mira Sol")
    elements_server.elements("add", name="Mira Sol", traits="blue eyes")
    for written in ("@Mira Sol", "@[Mira Sol]"):
        with pytest.raises(elements_mod.ElementError, match="Mira Sol has no voice yet"):
            elements_server.voice_named(written)


def test_no_other_audio_is_offered_as_the_voice(world):  # noqa: F811
    _, cfg, _ = world
    gen = _audio(cfg)
    with pytest.raises(workflow_mod.InputProblems, match="@Name of a character") as refused:
        _check({"text": "Oi"}, recent=[gen.id])
    assert "sample" not in refused.value.send["arguments"]["inputs"]


def test_a_name_where_a_line_goes_is_told_apart(world):  # noqa: F811
    _, cfg, source = world
    _mira(cfg, _audio(cfg))
    with pytest.raises(workflow_mod.InputProblems, match="speech: it takes an audio.*not @Mira"):
        workflow_mod.check(server.packages()["h3"], "image_to_video",
                           {"prompt": "x", "image": source.id, "speech": "@Mira"},
                           lookup=server._lookup, recent=lambda kind: [])


def test_only_a_voice_input_is_marked_as_one():
    with pytest.raises(ValueError, match="voice_sample"):
        modelpkg.ParamSpec(slot="1.a", type="audio", required=True, voice_sample=True)


# --- a recording ------------------------------------------------------------------------

@pytest.fixture
def home(monkeypatch, tmp_path):
    folder = tmp_path / "home"
    (folder / "Documents").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(folder))
    monkeypatch.setenv("USERPROFILE", str(folder))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(folder / ".config"))
    return folder


async def _import(**kw) -> dict:
    return json.loads((await server.import_audio(**kw)).content[0].text)


@pytest.mark.asyncio
async def test_a_recording_on_the_computer_becomes_a_voice(world, home):  # noqa: F811
    _, cfg, _ = world
    path = home / "Documents" / "me.flac"
    path.write_bytes(_sound())
    told = await _import(path=str(path), says=f"  {WORDS}\n")
    assert told["status"] == "done" and told["says"] == WORDS and told["seconds"] == 5.0
    mira = _mira(cfg, gen_mod.load_generation(cfg.generations_dir, told["generation_id"]))
    assert (mira.voice.about, mira.voice.says) == ("", WORDS)
    assert elements_mod.summary(mira, long=True)["voice"]["about"] == "a recording"


@pytest.mark.asyncio
async def test_a_recording_is_refused_in_words(world, home, tmp_path):  # noqa: F811
    (home / "Documents" / "short.flac").write_bytes(_sound(1.0))
    (tmp_path / "out.flac").write_bytes(_sound())
    path = str(home / "Documents" / "short.flac")
    assert "3 to 30" in (await _import(path=path, says="Oi"))["error"]
    assert "`says` is empty" in (await _import(path=path, says=" "))["error"]
    assert "one of them" in (await _import(says="Oi"))["error"]
    told = await _import(path=str(tmp_path / "out.flac"), says="Oi")
    assert "Documents" in told["error"] and "elements_studio" in told["next"]


def test_the_audios_attached_in_a_chat_are_told_from_the_pictures():
    ids = {"image/png": "a" * 8, "audio/mpeg": "b" * 8, "audio/x-m4a": "c" * 8}
    chat = {"chat": {"history": {"messages": {"m1": {"role": "user", "parentId": None, "files": [
        {"type": "file", "id": i, "content_type": kind} for kind, i in ids.items()]}}}}}
    every, _ = attachments.chat_files(chat, "m1", attachments.AUDIO)
    assert every == ["b" * 8, "c" * 8]
    assert attachments.chat_files(chat, "m1")[0] == ["a" * 8]
    with pytest.raises(attachments.AttachmentError, match="no audio is attached"):
        attachments.pick([], [], "last", attachments.AUDIO)


# --- the page ---------------------------------------------------------------------------

class _VoiceComfy(FakeComfy):
    """Saves an audio under node 2, as the voice workflows do."""

    def __init__(self) -> None:
        super().__init__(polls_before_done=0, outputs={
            "2": {"audio": [{"filename": "a.flac", "subfolder": "", "type": "output"}]}})
        self.uploaded: list[str] = []
        self.fails = False
        self.graphs: list[dict] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/api/upload/image":
            self.uploaded.append("x")
            return httpx.Response(200, json={"name": f"up{len(self.uploaded)}.flac"})
        if path == "/api/view":
            return httpx.Response(200, content=_sound())
        if path == "/api/prompt":
            if self.fails:
                return httpx.Response(500, json={"error": "no room on the card"})
            self.graphs.append(json.loads(request.content)["prompt"])
        return super().__call__(request)


@pytest.fixture
def studio(world, monkeypatch):  # noqa: F811
    _, cfg, _ = world
    fake = _VoiceComfy()
    monkeypatch.setattr(server, "_client", lambda: ComfyClient(
        "http://comfy.test", transport=httpx.MockTransport(fake)))
    monkeypatch.setattr(work, "POLL", 0.05)

    async def info(client=None):
        return {}
    monkeypatch.setattr(server, "_object_info", info)
    monkeypatch.setattr(workflow_mod, "missing", lambda *a, **k: {})
    for kept in (work._tries, work._lines, work._voice_errors):
        kept.clear()
    return SimpleNamespace(fake=fake, cfg=cfg, mira=_mira(cfg))


def _make(entry_id: str, **more) -> dict:
    out = _page("voice", id=entry_id, voice={
        "about": ABOUT, "says": WORDS, "choices": {"who": "woman", "pitch": "deep"}}, **more)
    assert not out.is_error, _out(out)
    _settle(entry_id)
    return elements_page._entry_view(server.settings().data_dir, elements_mod.load(
        server.settings().data_dir, entry_id), [])


def test_the_page_makes_a_voice_and_the_save_keeps_it(studio):
    shown = _make(studio.mira.id)
    made = shown["voices"][0]
    assert studio.fake.graphs[0]["1"]["inputs"]["voice_design"] == ABOUT
    assert shown["voice"] is None and made["n"] == 1 and len(made["peaks"]) == 36
    whole = json.loads(elements_page.elements_audio(made["audio"]))
    assert whole["url"].startswith("data:audio/flac;base64,")
    out = _save(id=shown["id"], seen=shown["version"],
                fields={"voice": {"generation_id": made["generation_id"]}})
    voice = out["entry"]["voice"]
    assert voice["choices"]["pitch"] == "deep" and voice["about"] == ABOUT
    assert out["entry"]["field_versions"] == {"voice": 2}
    # Sent again as it is, nothing changes; null takes it out.
    kept = elements_mod.load(studio.cfg.data_dir, shown["id"]).voice
    _save(id=shown["id"], fields={"voice": {"generation_id": made["generation_id"]}})
    assert elements_mod.load(studio.cfg.data_dir, shown["id"]).voice == kept
    assert _save(id=shown["id"], fields={"voice": None})["entry"]["voice"] is None


def test_a_voice_changed_in_the_chat_meanwhile_is_a_conflict(studio):
    seen, gen = studio.mira.version, _audio(studio.cfg)
    elements_server.elements("update", name="Mira", generation_id=gen.id)
    out = _save(id=studio.mira.id, seen=seen, fields={"voice": None})
    assert out["code"] == "conflict" and out["conflicts"][0]["now"]["about"] == ABOUT


def test_the_last_voices_are_kept_and_the_one_in_the_draft(studio):
    first = _make(studio.mira.id)["voices"][0]["generation_id"]
    for _ in range(3):
        shown = _make(studio.mira.id, generation_id=first)
    assert [v["n"] for v in shown["voices"]] == [1, 2, 3, 4]
    shown = _make(studio.mira.id)
    assert [v["n"] for v in shown["voices"]] == [2, 3, 4, 5]
    assert gen_mod.load_generation(studio.cfg.generations_dir, first) is None


def test_a_line_is_said_in_the_voice_on_screen(studio):
    recorded = _out(_page("recording", data=base64.b64encode(_sound()).decode()))
    assert recorded["seconds"] == 5.0 and recorded["generation_id"] not in server._recent_media("audio")
    voice = {"generation_id": recorded["generation_id"], "says": WORDS}
    _page("line", id=studio.mira.id, text="Oi, tudo bem?", voice=voice)
    _settle(studio.mira.id)
    line = work.state(studio.mira.id)["lines"][0]
    assert line["status"] == "done" and line["voice"] == recorded["generation_id"]
    graph = studio.fake.graphs[-1]
    assert graph["4"]["inputs"]["prompt_text"] == WORDS
    assert graph["1"]["inputs"]["text"] == "Oi, tudo bem?"
    # Saved, the same recording is the character's: corrected words go with it.
    _save(id=studio.mira.id, fields={"voice": voice})
    _save(id=studio.mira.id, fields={"voice": {**voice, "says": "Outra frase."}})
    _page("line", id=studio.mira.id, text="E agora?", voice=voice)
    _settle(studio.mira.id)
    assert studio.fake.graphs[-1]["4"]["inputs"]["prompt_text"] == WORDS  # not saved yet
    _page("line", id=studio.mira.id, text="E agora?", voice={"generation_id": voice["generation_id"]})
    _settle(studio.mira.id)
    assert studio.fake.graphs[-1]["4"]["inputs"]["prompt_text"] == "Outra frase."
    assert _out(_page("recording", data=base64.b64encode(_sound(1.0)).decode()))[
        "code"] == "voice_too_short"


def test_a_failure_is_told_where_it_was_asked(studio):
    studio.fake.fails = True
    shown = _make(studio.mira.id)
    assert "no room" in shown["voice_error"] and not shown["voices"] and "vjob" not in shown
    gen = _audio(studio.cfg)
    _page("line", id=studio.mira.id, text="Oi", voice={"generation_id": gen.id})
    _settle(studio.mira.id)
    line = work.state(studio.mira.id)["lines"][0]
    assert line["status"] == "failed" and "no room" in line["error"]
    studio.fake.fails = False
    assert "voice_error" not in _make(studio.mira.id)


def test_a_voice_too_long_to_be_one_is_not_offered(studio, monkeypatch):
    monkeypatch.setattr(voices, "MAX_SECONDS", 4.0)
    shown = _make(studio.mira.id)
    assert shown["voice_error_code"] == "voice_made_long" and not shown["voices"]


def test_without_the_package_the_page_is_told_by_a_code(studio, monkeypatch):
    monkeypatch.setattr(workflow_mod, "missing", lambda *a, **k: {"nodes": ["VoxCPM_TTS"]})
    assert _make(studio.mira.id)["voice_error_code"] == "no_voice"


def test_cancel_stops_only_what_it_names(studio):
    gen = _audio(studio.cfg)
    with work._lock:
        work._alive = True          # no worker: the queue only fills
    try:
        _page("voice", id=studio.mira.id, voice={"about": ABOUT, "says": WORDS})
        _page("line", id=studio.mira.id, text="Oi", voice={"generation_id": gen.id})
        _page("cancel", id=studio.mira.id, what="line")
        state = work.state(studio.mira.id)
        assert state["vjob"] and not state["lines"]
        _page("cancel", id=studio.mira.id, what="voice")
        assert "vjob" not in work.state(studio.mira.id)
        assert _page("cancel", id=studio.mira.id, what="all").is_error
    finally:
        with work._lock:
            work._queue.clear()
            work._alive = False


def test_a_voice_being_made_when_arthouse_stopped_is_collected(studio, monkeypatch):
    asked: list = []
    monkeypatch.setattr(work, "_run", lambda: None)
    monkeypatch.setattr(work, "ask", asked.extend)
    item = work.Item(kind=work.VOICE, entry_id=studio.mira.id, voice={"about": ABOUT})
    work._set_pending(item, "20260102-000000-eeee")
    monkeypatch.setattr(work, "_collected", False)
    work.collect_after_restart()
    assert (asked[0].kind, asked[0].voice, asked[0].gen_id) == (
        work.VOICE, {"about": ABOUT}, "20260102-000000-eeee")


def test_a_recording_sent_to_the_address_is_kept_as_one(world):  # noqa: F811
    told = elements_page.take_upload("elements-voice-abc.bin", _sound())
    assert told["seconds"] == 5.0
    assert elements_page.take_upload("elements-voice-abc.bin", b"x")["code"] == "voice_not_audio"


def test_the_page_knows_whether_voices_can_be_made(studio, monkeypatch):
    async def none():
        return []
    monkeypatch.setattr(server, "available", none)
    monkeypatch.setattr(elements_page, "_models", None)
    assert json.loads(asyncio.run(elements_page.elements_models()))["voice"] == {"ready": True}
    monkeypatch.setattr(elements_page, "_models", None)
    monkeypatch.setattr(workflow_mod, "missing", lambda *a, **k: {"nodes": ["VoxCPM_TTS"]})
    assert json.loads(asyncio.run(elements_page.elements_models()))["voice"] == {"ready": False}
    monkeypatch.setattr(elements_page, "_models", None)
