"""Live progress of the prompts arthouse queued, read from ComfyUI's websocket.

ComfyUI sends a prompt's events (`execution_start`, `executing`, `progress`,
`progress_state`, the end) only to the websocket whose `clientId` queued it, and drops
them when that socket is not connected, with no replay. So this process has one
client id, `CLIENT_ID`, used for every prompt it sends, and one socket per ComfyUI
address, opened before a prompt is sent. A second socket with the same id would
replace the first, which is why the id is unique per process and never a constant.

Everything here is best effort. When the socket cannot be opened or drops, nothing
fails: `text` returns None (until the next event, after a drop) and callers keep
reporting what they reported before (the elapsed time, "running"). The same holds for
a prompt this process did not send, such as one collected after a restart.

Assumes one arthouse process per ComfyUI address talking to it, which is how the chat
image runs it (uvicorn without workers).
"""
from __future__ import annotations

import asyncio
import contextlib
import contextvars
import json
import logging
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

#: The client id of every prompt this process sends.
CLIENT_ID = f"arthouse-{uuid.uuid4().hex[:12]}"

#: How long a send waits for the socket to open before going ahead without progress.
CONNECT_WAIT = 3.0
#: After the socket fails, how long before the next send tries again.
RETRY_AFTER = 30.0
#: A socket with no prompt to follow for this long is closed.
IDLE_CLOSE = 600.0
#: A finished prompt is forgotten after this long.
KEEP_DONE = 600.0
#: A prompt nothing was heard about for this long is forgotten, finished or not (its
#: end was missed: the socket dropped, ComfyUI restarted, the wait gave up).
KEEP_SILENT = 4 * 3600.0
#: The shortest time between two reports that only move the step count.
STEP_REPORT_EVERY = 3.0

SAMPLERS = frozenset({"KSampler", "KSamplerAdvanced", "SamplerCustom", "SamplerCustomAdvanced"})

# Indirection the tests replace.
_now = time.monotonic


@dataclass
class PromptProgress:
    """Where one prompt is, as far as the websocket told."""
    classes: dict[str, str]
    started: bool = False
    finished: bool = False
    #: The socket dropped since the last event: what is stored may be out of date.
    stale: bool = False
    node: str | None = None
    value: float = 0
    maximum: float = 0
    samplers_seen: list[str] = field(default_factory=list)
    cached: set[str] = field(default_factory=set)
    touched: float = field(default_factory=lambda: _now())


def _label(cls: str) -> str:
    """What a node that is not a sampler is doing, in a few words."""
    low = cls.lower()
    if "decode" in low:
        return "Decoding"
    if low.startswith("save") or "videocombine" in low or low == "createvideo":
        return "Saving"
    if "interpolat" in low:
        return "Interpolating frames"
    if "upscale" in low or "seedvr2" in low:
        return "Upscaling"
    if "loader" in low or low.startswith("load"):
        return "Loading the model"
    if "encode" in low:
        return "Preparing"
    return "Working"


def describe(p: PromptProgress) -> tuple[str, str] | None:
    """(stage, text): the stage changes when the prompt moves to other work, the text
    on every step as well. None while the reading may be out of date."""
    if p.stale:
        return None
    if p.finished:
        return "finished", "Finishing"
    if not p.started:
        return "queued", "Waiting in ComfyUI's queue"
    cls = p.classes.get(p.node or "", "")
    stepping = p.maximum > 0 and p.value > 0
    if cls in SAMPLERS:
        if not stepping:
            # ComfyUI loads the model inside the sampler, before its first step.
            return f"load:{p.node}", "Loading the model"
        text = f"Step {int(p.value)} of {int(p.maximum)}"
        passes = [n for n, c in p.classes.items() if c in SAMPLERS and n not in p.cached]
        if len(passes) > 1 and p.node in p.samplers_seen:
            text = f"Pass {p.samplers_seen.index(p.node) + 1} of {len(passes)}, {text.lower()}"
        return f"sample:{p.node}", text
    label = _label(cls)
    if stepping and p.maximum > 1:
        return f"node:{p.node}", f"{label}, {int(p.value)} of {int(p.maximum)}"
    return f"label:{label}", label


class Listener:
    """The websocket to one ComfyUI address, and what it said about each prompt."""

    def __init__(self, base_url: str, headers: dict[str, str]) -> None:
        self.base_url = base_url
        self.headers = headers
        self.prompts: dict[str, PromptProgress] = {}
        self._connected = asyncio.Event()
        self._task: asyncio.Task | None = None
        self._loop = asyncio.get_running_loop()
        self._failed_at: float | None = None
        self._idle_since = _now()

    @property
    def ws_url(self) -> str:
        scheme, rest = self.base_url.split("://", 1)
        return f"{'wss' if scheme == 'https' else 'ws'}://{rest}/ws?clientId={CLIENT_ID}"

    async def ready(self, timeout: float = CONNECT_WAIT) -> bool:
        """Open the socket if it is not open, and wait up to `timeout` for it."""
        if self._connected.is_set():
            return True
        self.reopen()
        if self._task is None or self._task.done():
            return False
        try:
            await asyncio.wait_for(self._connected.wait(), timeout)
        except TimeoutError:
            return False
        return True

    def reopen(self) -> None:
        """Start opening the socket again if it dropped, without waiting for it. The
        events missed meanwhile are gone; the next one puts the prompt right."""
        if self._connected.is_set() or (self._task is not None and not self._task.done()):
            return
        if self._failed_at is not None and _now() - self._failed_at < RETRY_AFTER:
            return
        # A fresh context: the task outlives the request that opened it, and must not
        # keep that request's reporter or MCP context.
        self._task = asyncio.create_task(self._run(), name=f"comfyui-ws {self.base_url}",
                                         context=contextvars.Context())

    def watch(self, prompt_id: str, graph: dict) -> None:
        """Follow a prompt. Called before it is sent, so no event is missed."""
        classes = {str(k): str(v.get("class_type", "")) for k, v in graph.items()
                   if isinstance(v, dict)}
        # Not connected yet: events may be missed, so show nothing until one comes.
        self.prompts[prompt_id] = PromptProgress(classes=classes,
                                                 stale=not self._connected.is_set())
        self._forget_old()

    def rename(self, old: str, new: str) -> None:
        """ComfyUI gave the prompt another id than the one asked (an older ComfyUI
        mints its own)."""
        if old in self.prompts and old != new:
            self.prompts[new] = self.prompts.pop(old)

    def unwatch(self, prompt_id: str) -> None:
        self.prompts.pop(prompt_id, None)

    def _forget_old(self) -> None:
        now = _now()
        for pid in [pid for pid, p in self.prompts.items()
                    if now - p.touched > (KEEP_DONE if p.finished else KEEP_SILENT)]:
            del self.prompts[pid]

    def _active(self) -> bool:
        return any(not p.finished for p in self.prompts.values())

    async def _run(self) -> None:
        try:
            async with _connect(self.ws_url, additional_headers=self.headers, open_timeout=10,
                                max_size=None, ping_interval=20, ping_timeout=20) as ws:
                self._failed_at = None
                async for message in self._messages(ws):
                    try:
                        self._on(message)
                    except Exception:
                        logger.debug("ignored a ComfyUI event: %r", message, exc_info=True)
                    if not self._connected.is_set():
                        # The first message is ComfyUI's `status`: from here on it
                        # sends this id's events.
                        self._connected.set()
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - progress is best effort
            logger.info("no progress from %s: %s", self.base_url, exc)
            self._failed_at = _now()
        finally:
            self._connected.clear()
            # Events sent while the socket is down are gone: until its next event, a
            # prompt still followed shows nothing rather than an old step. Its wait goes
            # on by /history.
            for p in self.prompts.values():
                if not p.finished:
                    p.stale = True

    async def _messages(self, ws: Any):
        while True:
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=60)
            except TimeoutError:
                if self._active():
                    self._idle_since = _now()
                elif _now() - self._idle_since > IDLE_CLOSE:
                    return
                continue
            if isinstance(raw, bytes):
                continue  # binary previews
            try:
                message = json.loads(raw)
            except ValueError:
                continue
            if isinstance(message, dict):
                yield message

    def _on(self, message: dict) -> None:
        kind = message.get("type")
        data = message.get("data") if isinstance(message.get("data"), dict) else {}
        p = self.prompts.get(str(data.get("prompt_id", "")))
        if p is None:
            return
        p.touched = self._idle_since = _now()
        p.stale = False
        if kind == "execution_start":
            p.started = True
        elif kind == "execution_cached":
            p.started = True
            p.cached.update(str(n) for n in data.get("nodes") or [])
        elif kind == "executing":
            node = data.get("display_node") or data.get("node")
            p.started = True
            if data.get("node") is None:
                p.finished = True
            elif str(node) != p.node:
                self._enter(p, str(node))
        elif kind == "progress_state":
            for node, state in (data.get("nodes") or {}).items():
                if isinstance(state, dict) and state.get("state") == "running":
                    # A node inside an expanded group has an id of its own; the graph
                    # arthouse sent knows it by the node it was shown as.
                    node = state.get("display_node_id") or node
                    if str(node) != p.node:
                        self._enter(p, str(node))
                    p.value = float(state.get("value") or 0)
                    p.maximum = float(state.get("max") or 0)
                    break
        elif kind == "progress":
            node = str(data.get("display_node") or data.get("node") or "")
            if node and node != p.node:
                self._enter(p, node)
            p.value = float(data.get("value") or 0)
            p.maximum = float(data.get("max") or 0)
        elif kind in ("execution_success", "execution_error", "execution_interrupted"):
            p.finished = True

    @staticmethod
    def _enter(p: PromptProgress, node: str) -> None:
        p.started = True
        p.node, p.value, p.maximum = node, 0, 0
        if p.classes.get(node) in SAMPLERS and node not in p.samplers_seen:
            p.samplers_seen.append(node)

    def finish(self, prompt_id: str) -> None:
        """The wait saw the prompt end, whatever the socket said."""
        p = self.prompts.get(prompt_id)
        if p is not None:
            p.finished, p.touched = True, _now()

    def close(self) -> None:
        if self._task is not None:
            self._task.cancel()


def _connect(url: str, **kwargs: Any) -> Any:
    """websockets' connect, refusing redirects: a redirect to another host would carry
    the Authorization header there. ComfyUI never redirects its /ws. Imported here:
    only a process that renders needs websockets."""
    from websockets.asyncio.client import connect

    class NoRedirect(connect):
        def process_redirect(self, exc: Exception) -> Exception | str:
            return exc

    return NoRedirect(url, **kwargs)


_listeners: dict[str, Listener] = {}


def listener(base_url: str, headers: dict[str, str]) -> Listener:
    """The listener for a ComfyUI address, made on first use. A listener belongs to the
    event loop it was made in; a new loop (tests, a restarted server) gets a new one."""
    loop = asyncio.get_running_loop()
    found = _listeners.get(base_url)
    if found is None or found._loop is not loop or found.headers != headers:
        if found is not None and found._loop is loop:
            found.close()
        found = _listeners[base_url] = Listener(base_url, headers)
    return found


def lookup(prompt_id: str | None) -> PromptProgress | None:
    if not prompt_id:
        return None
    for each in _listeners.values():
        if prompt_id in each.prompts:
            return each.prompts[prompt_id]
    return None


def text(prompt_id: str | None) -> str | None:
    """Where a prompt this process sent is, in a few words, or None when unknown."""
    try:
        p = lookup(prompt_id)
        reading = describe(p) if p is not None else None
    except Exception:  # noqa: BLE001 - best effort
        return None
    return reading[1] if reading else None


def quiet_for(prompt_id: str | None) -> float | None:
    """Seconds since ComfyUI last said anything of a prompt this process sent. None when
    that says nothing of the prompt: not followed here, or the socket dropped since."""
    p = lookup(prompt_id)
    return None if p is None or p.stale else _now() - p.touched


# --- reporting to whoever waits ------------------------------------------------------

Report = Callable[[str], Awaitable[None]]

#: Set by a tool for the time it waits; ComfyClient.wait sends each change to it.
reporter: contextvars.ContextVar[Report | None] = contextvars.ContextVar(
    "arthouse_progress_reporter", default=None)


class Throttle:
    """Decides which readings are worth a report: every change of stage at once, step
    counts at most every STEP_REPORT_EVERY seconds. Each report is stored by the client
    (Open WebUI keeps every status line in its database), so fewer is better."""

    def __init__(self) -> None:
        self.stage: str | None = None
        self.text: str | None = None
        self.at = 0.0

    def due(self, stage: str, text: str) -> bool:
        now = _now()
        if stage != self.stage or (text != self.text and now - self.at >= STEP_REPORT_EVERY):
            self.stage, self.text, self.at = stage, text, now
            return True
        return False


async def report(prompt_id: str, throttle: Throttle) -> None:
    """Send the prompt's progress to the current reporter, when there is one and the
    reading is worth it. Never raises: a client that went away must not stop a wait."""
    with contextlib.suppress(Exception):
        send = reporter.get()
        p = lookup(prompt_id)
        if send is None or p is None:
            return
        reading = describe(p)
        if reading is None or not throttle.due(*reading):
            return
        # A client that stops reading must not hold the render's wait.
        await asyncio.wait_for(send(reading[1]), timeout=5)
