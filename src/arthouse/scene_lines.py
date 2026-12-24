"""The audio of a scene block's line of speech, said in the voice of the character who
says it (`Block.speech`): asked by the editor, to hear it before the clip is made, or by
the scene's generation, which makes the lines its clips need first.

An audio made is kept with the scene (`Scene.lines`) without moving its version, as a
block's start picture is. What is being made and what failed is in memory only.
"""
from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections.abc import Callable

from arthouse import elements as elements_mod
from arthouse import elements_server, scene_server, scenes
from arthouse import server as srv
from arthouse.render import generate as gen_mod
from arthouse.render.client import ComfyError
from arthouse.scenes import SceneError

logger = logging.getLogger(__name__)
#: `operation` of the audios made here.
LINE = "scene_line"
#: How long one line is waited for once its turn comes in ComfyUI, in seconds, and how
#: often it is asked about.
WAIT = 600.0
STEP = 1.0

_lock = threading.Lock()
#: (scene, block) whose line is being made: one at a time.
_inflight: set[tuple[str, str]] = set()
#: Why a block's last line failed, and what it was to be made from (`scenes.line_key`).
_errors: dict[tuple[str, str], tuple[str, str]] = {}


def making(scene_id: str) -> set[str]:
    """The blocks of the scene whose line is being made."""
    with _lock:
        return {bid for sid, bid in _inflight if sid == scene_id}


def error(scene_id: str, bid: str, key: str) -> str | None:
    """Why what the block says now could not be made into an audio, when it was tried."""
    of, why = _errors.get((scene_id, bid), (None, None))
    return why if of == key else None


def ask(scene_id: str, bid: str) -> None:
    """Make the block's line in the background (again, when it has one)."""
    if not _take(scene_id, bid):
        return

    def work() -> None:
        try:
            asyncio.run(_make(scene_id, bid, None, again=True))
        except Exception as exc:  # (kept by _make for the editor to say)
            if not isinstance(exc, EXPECTED):
                logger.exception("line of block %s of %s", bid, scene_id)
        finally:
            _give_back(scene_id, bid)

    threading.Thread(target=work, daemon=True, name=f"line {scene_id} {bid}").start()


async def make(scene_id: str, bid: str, stop: Callable[[], bool]) -> str:
    """Make the block's line, wait for it and put it on the block: "done", "busy" (the
    editor asked for it already), "stopped" or "dropped" (no longer needed). Raises with
    why it failed. Never holds the scene while ComfyUI works."""
    if not _take(scene_id, bid):
        return "busy"
    try:
        return await _make(scene_id, bid, stop, again=False)
    finally:
        _give_back(scene_id, bid)


#: What a line can fail with that is told and not logged (a SceneError is a ValueError).
EXPECTED = (ComfyError, OSError, ValueError)


def _take(scene_id: str, bid: str) -> bool:
    with _lock:
        if (scene_id, bid) in _inflight:
            return False
        _inflight.add((scene_id, bid))
        return True


def _give_back(scene_id: str, bid: str) -> None:
    with _lock:
        _inflight.discard((scene_id, bid))


async def _make(scene_id: str, bid: str, stop: Callable[[], bool] | None, *,
                again: bool) -> str:
    cfg = srv.settings()
    with scenes.lock():
        scene = scenes.load(cfg.data_dir, scene_id)
        block, plan = next(((b, p) for b, p in zip(scene.blocks, scene_server._plans(scene))
                            if b.id == bid), (None, None))
    if block is None or plan is None or block.speech is None:
        return "dropped"
    speech = plan.get("speech")
    if speech is None:
        raise SceneError(plan.get("problem") or "it has no line to say")
    if speech["line"] is not None and not again:
        return "dropped"
    _errors.pop((scene_id, bid), None)
    try:
        gen = await _say(block.speech, stop)
    except Exception as exc:
        _errors[(scene_id, bid)] = (speech["key"], str(exc) or type(exc).__name__)
        raise
    if gen is None:
        return "stopped"
    with scenes.lock():
        scene = scenes.load(cfg.data_dir, scene_id)
        if all(b.id != bid for b in scene.blocks):
            return "dropped"
        scenes.keep_line(scene, bid, scenes.Line(
            generation_id=gen.id, key=speech["key"], seconds=gen.duration_seconds or 0.0))
        scenes.save(cfg.data_dir, scene)
    return "done"


async def _say(speech: scenes.Speech, stop: Callable[[], bool] | None
               ) -> gen_mod.Generation | None:
    """The finished audio of a line; None when stopped."""
    cfg = srv.settings()
    pkg = srv.packages().get(elements_server.VOICES)
    if pkg is None:
        raise SceneError("the voice package is not known here")
    sample = elements_server.voice_reference(elements_mod.load(cfg.data_dir, speech.who))
    gen = await scene_server._start_workflow(
        pkg, elements_server.VOICE_SPEAK,
        {"sample": sample.id, "text": elements_mod.said(speech.text)}, operation=LINE)
    client = srv._client_of(gen)
    op = pkg.workflows()[elements_server.VOICE_SPEAK]
    end = time.monotonic() + WAIT
    while gen.status == "running":
        stopped = stop is not None and stop()
        if not stopped and time.monotonic() > end and \
                await client.queued(gen.prompt_id) == "pending":
            end = time.monotonic() + WAIT  # behind other work, such as a clip
        if stopped or time.monotonic() > end:
            await scene_server._cancel([gen])
            if stopped:
                return None
            raise SceneError("it took too long")
        gen = await srv._finish_workflow_noting(client, gen, cfg.generations_dir,
                                                cfg.images_dir, timeout=STEP, op=op)
    if gen.status != "done" or not gen.images or not gen.duration_seconds:
        raise SceneError(gen.error or "the audio was not made")
    return gen
