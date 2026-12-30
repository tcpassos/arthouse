"""ComfyUI HTTP client — submit a graph, wait for it, fetch the images.

Talks to ComfyUI's own routes directly (`/api/prompt`, `/api/history`,
`/api/view`, `/api/object_info`); no MCP server or custom node sits in between. Each failure mode
a caller must tell apart is its own exception, because the right reaction differs:
fix the workflow (validation), fix the environment (unreachable), change an input
(no new image), or just wait longer (timeout).
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from typing import Any

import httpx

from arthouse.render import progress

# While ComfyUI loads a large model its server can stall (7 s measured on a pod, more
# when big models swap). One poll of a running prompt waits at most POLL_TIMEOUT; polls
# that fail are retried until POLL_GRACE seconds have passed since the first of them
# was sent, or until the call's own time is up.
POLL_TIMEOUT = 20.0
POLL_GRACE = 90.0

# Indirections the tests replace with a fake clock.
_now = time.monotonic
_sleep = asyncio.sleep

logger = logging.getLogger(__name__)


class ComfyError(RuntimeError):
    """Base class for render failures."""


class ComfyUnreachable(ComfyError):
    """ComfyUI did not answer at the configured URL."""


class UnknownModelFolder(ComfyError):
    """ComfyUI has no model folder of that name (a custom node may bring it)."""


class ComfyUnauthorized(ComfyError):
    """ComfyUI (or the proxy in front of it) refused the credentials."""


class ComfyRejected(ComfyError):
    """ComfyUI refused the graph at submit time (validation / unknown node / missing model)."""


class ComfyExecutionFailed(ComfyError):
    """The graph was accepted but a node raised while running."""


class ComfyLost(ComfyError):
    """ComfyUI no longer knows the prompt: it is neither finished nor queued (ComfyUI
    was restarted, or its queue was cleared)."""


class ComfyTimeout(ComfyError):
    """The prompt had not finished when the wait budget ran out. It may still complete."""


def _describe_rejection(payload: Any, fallback: str) -> str:
    """Flatten ComfyUI's /prompt error body into one readable message."""
    if not isinstance(payload, dict):
        return fallback
    parts: list[str] = []
    error = payload.get("error")
    if isinstance(error, dict) and error.get("message"):
        parts.append(str(error["message"]))
    elif isinstance(error, str):
        parts.append(error)
    for node_id, info in (payload.get("node_errors") or {}).items():
        if not isinstance(info, dict):
            continue
        for err in info.get("errors") or []:
            detail = err.get("details") or err.get("message") or "invalid"
            parts.append(f"node {node_id} ({info.get('class_type', '?')}): {detail}")
    return "; ".join(parts) or fallback


def _execution_error(entry: dict) -> str | None:
    """The first execution error recorded in a /history entry, or None."""
    status = entry.get("status") or {}
    for message in status.get("messages") or []:
        if isinstance(message, (list, tuple)) and len(message) == 2 and message[0] == "execution_error":
            data = message[1] or {}
            return (f"node {data.get('node_id')} ({data.get('node_type')}): "
                    f"{data.get('exception_message', 'execution error')}").strip()
    if status.get("status_str") == "error":
        return "ComfyUI reported an execution error with no details"
    return None


def images_of(entry: dict) -> list[dict[str, str]]:
    """Image references in a /history entry, saved outputs before temp previews."""
    found: list[dict[str, str]] = []
    for output in (entry.get("outputs") or {}).values():
        for image in (output or {}).get("images") or []:
            if isinstance(image, dict) and image.get("filename"):
                found.append({"filename": image["filename"],
                              "subfolder": image.get("subfolder", ""),
                              "type": image.get("type", "output")})
    return sorted(found, key=lambda i: i["type"] != "output")


class ComfyClient:
    def __init__(self, base_url: str, *, auth: str = "",
                 transport: httpx.AsyncBaseTransport | None = None,
                 client_id: str | None = None, live: bool | None = None) -> None:
        self.base_url = base_url.rstrip("/")
        self._headers = {"Authorization": auth} if auth else {}
        self._transport = transport
        # Live progress comes from ComfyUI's websocket, which sends a prompt's events
        # only to the client id that queued it: one id for the whole process (see
        # render.progress). Off for clients built on a test transport.
        self._live = transport is None if live is None else live
        self.client_id = client_id or (progress.CLIENT_ID if self._live
                                       else f"arthouse-{uuid.uuid4().hex[:8]}")

    def _http(self, timeout: float) -> httpx.AsyncClient:
        return httpx.AsyncClient(base_url=self.base_url, timeout=timeout,
                                 headers=self._headers, transport=self._transport)

    async def _request(self, method: str, path: str, *, timeout: float = 30.0,
                       **kwargs: Any) -> httpx.Response:
        try:
            async with self._http(timeout) as http:
                response = await http.request(method, path, **kwargs)
        except httpx.HTTPError as exc:
            raise ComfyUnreachable(
                f"ComfyUI did not answer at {self.base_url} ({type(exc).__name__}). "
                "Is it running, and is ARTHOUSE_COMFYUI_URL correct?") from exc
        if response.status_code in (401, 403):
            # Never echo the credential itself, only whether one was sent.
            sent = "the configured credential was refused" if self._headers else "no credential is set"
            raise ComfyUnauthorized(
                f"ComfyUI at {self.base_url} answered HTTP {response.status_code}: {sent}. "
                "Set ARTHOUSE_COMFYUI_AUTH to the Authorization header value it expects.")
        return response

    async def submit(self, graph: dict, *, extra_pnginfo: dict | None = None) -> str:
        """Queue a graph. Returns the prompt id. Raises ComfyRejected on validation errors."""
        payload: dict[str, Any] = {"prompt": graph, "client_id": self.client_id}
        listener = asked = None
        if self._live and self.client_id == progress.CLIENT_ID:
            # Follow the prompt before it exists: ComfyUI does not replay the events a
            # socket missed, and on an idle queue they come before the POST's answer.
            # So the id is chosen here (ComfyUI takes a client's `prompt_id`; an older
            # one mints its own, and the entry is renamed), and the socket is given a
            # moment to open. Without it the render goes on, without progress.
            listener = progress.listener(self.base_url, self._headers)
            asked = str(uuid.uuid4())
            payload["prompt_id"] = asked
            await listener.ready()
            listener.watch(asked, graph)
        if extra_pnginfo:
            payload["extra_data"] = {"extra_pnginfo": extra_pnginfo}
        # Raw content with the stdlib encoder: a graph can carry NaN/Inf widget floats, which
        # ComfyUI's parser accepts but httpx's strict `json=` encoder rejects.
        try:
            prompt_id = await self._post_prompt(payload)
        except BaseException:
            if listener is not None:
                listener.unwatch(asked)
            raise
        if listener is not None:
            listener.rename(asked, prompt_id)
        return prompt_id

    async def _post_prompt(self, payload: dict[str, Any]) -> str:
        response = await self._request("POST", "/api/prompt", content=json.dumps(payload),
                                       headers={"Content-Type": "application/json"})
        try:
            data = response.json() if response.content else {}
        except ValueError:
            data = {}
        if response.status_code >= 400 or (isinstance(data, dict) and data.get("node_errors")):
            raise ComfyRejected(_describe_rejection(
                data, f"ComfyUI /api/prompt returned HTTP {response.status_code}: {response.text[:300]}"))
        prompt_id = data.get("prompt_id") if isinstance(data, dict) else None
        if not prompt_id:
            raise ComfyRejected(f"ComfyUI /api/prompt returned no prompt_id: {response.text[:300]}")
        return str(prompt_id)

    async def history(self, prompt_id: str, *, timeout: float = POLL_TIMEOUT) -> dict | None:
        """The /history entry for a prompt, or None while it is still queued or running."""
        response = await self._request("GET", f"/api/history/{prompt_id}", timeout=timeout)
        if response.status_code >= 500:
            # A proxy in front of a stopped or restarting ComfyUI (Runpod answers 502).
            raise ComfyUnreachable(f"ComfyUI at {self.base_url} answered HTTP "
                                   f"{response.status_code} for /api/history")
        if response.status_code != 200:
            return None
        try:
            entry = response.json().get(prompt_id)
        except (ValueError, AttributeError) as exc:
            raise ComfyUnreachable(f"ComfyUI at {self.base_url} answered /api/history with "
                                   "something that is not its JSON") from exc
        return entry if isinstance(entry, dict) else None

    async def queued(self, prompt_id: str, *, timeout: float = POLL_TIMEOUT) -> str | None:
        """Where a prompt is in ComfyUI's queue: "running", "pending", "absent", or
        None when /queue cannot say."""
        response = await self._request("GET", "/api/queue", timeout=timeout)
        if response.status_code >= 500:
            raise ComfyUnreachable(f"ComfyUI at {self.base_url} answered HTTP "
                                   f"{response.status_code} for /api/queue")
        try:
            data = response.json() if response.status_code == 200 else None
        except ValueError:
            data = None
        if not isinstance(data, dict):
            return None
        for key, state in (("queue_running", "running"), ("queue_pending", "pending")):
            for item in data.get(key) or []:
                if isinstance(item, (list, tuple)) and len(item) > 1 and item[1] == prompt_id:
                    return state
        return "absent"

    async def wait(self, prompt_id: str, *, timeout: float, poll: float = 1.0,
                   detect_lost: bool = False) -> dict:
        """Poll /history until the prompt finishes. Returns its entry.

        Raises ComfyExecutionFailed if a node raised, ComfyTimeout if `timeout` seconds
        pass first (the prompt keeps running in ComfyUI; call again to keep waiting).
        With `detect_lost`, raises ComfyLost when the prompt is in neither /history nor
        /queue on two readings in a row (one alone can fall between the two lists).
        Polls ComfyUI does not answer are retried (see POLL_GRACE); ComfyUnreachable
        comes out when none answered in this call, or none for POLL_GRACE seconds."""
        deadline = _now() + timeout
        throttle = progress.Throttle()
        try:
            entry = await self._wait(prompt_id, deadline, timeout, poll, detect_lost, throttle)
        except (ComfyExecutionFailed, ComfyLost):
            self._finished(prompt_id)
            raise
        self._finished(prompt_id)
        return entry

    async def _wait(self, prompt_id: str, deadline: float, timeout: float, poll: float,
                    detect_lost: bool, throttle: progress.Throttle) -> dict:
        missing = 0
        silent_since: float | None = None
        answered = False
        while True:
            await self._report(prompt_id, throttle)
            sent = _now()
            limit = min(POLL_TIMEOUT, max(5.0, deadline - sent))
            try:
                entry = await self.history(prompt_id, timeout=limit)
                answered = True
                state = None
                if entry is None and detect_lost:
                    left = min(POLL_TIMEOUT, max(5.0, deadline - _now()))
                    state = await self.queued(prompt_id, timeout=left)
            except ComfyUnreachable:
                silent_since = sent if silent_since is None else silent_since
                now = _now()
                if now - silent_since >= POLL_GRACE:
                    raise
                if now >= deadline:
                    if not answered:
                        raise
                    raise ComfyTimeout(f"prompt {prompt_id} still running after {timeout:.0f}s")
                await _sleep(max(poll, 1.0))
                continue
            silent_since = None
            if entry is None and detect_lost:
                missing = missing + 1 if state == "absent" else 0
                if missing >= 2:
                    raise ComfyLost(f"ComfyUI at {self.base_url} no longer has prompt "
                                    f"{prompt_id}: it was restarted or its queue was cleared")
                if missing:
                    await _sleep(min(poll, 1.0))
                    continue
            if entry is not None:
                error = _execution_error(entry)
                if error:
                    raise ComfyExecutionFailed(error)
                status = entry.get("status") or {}
                if status.get("completed") is True or status.get("status_str") == "success":
                    return entry
            if _now() >= deadline:
                raise ComfyTimeout(f"prompt {prompt_id} still running after {timeout:.0f}s")
            await _sleep(poll)

    def _finished(self, prompt_id: str) -> None:
        """The prompt ended (by /history): stop following it, whatever the socket said."""
        if self._live and progress.lookup(prompt_id) is not None:
            progress.listener(self.base_url, self._headers).finish(prompt_id)

    async def _report(self, prompt_id: str, throttle: progress.Throttle) -> None:
        """Pass the prompt's live progress to whoever waits on it (see
        progress.reporter), and reopen the socket if it dropped while the prompt runs."""
        if not self._live or progress.lookup(prompt_id) is None:
            return
        try:
            listener = progress.listener(self.base_url, self._headers)
            if prompt_id in listener.prompts:
                listener.reopen()
        except Exception:
            logger.debug("could not reopen ComfyUI's websocket", exc_info=True)
        await progress.report(prompt_id, throttle)

    async def cancel(self, prompt_id: str) -> None:
        """Take a prompt that has not started off ComfyUI's queue. Best effort: a prompt
        already running is left to finish."""
        try:
            await self._request("POST", "/api/queue", json={"delete": [prompt_id]})
        except ComfyError:
            logger.debug("could not take %s off the queue", prompt_id, exc_info=True)

    async def download(self, image: dict[str, str]) -> bytes:
        """Fetch one image's bytes through /view."""
        response = await self._request("GET", "/api/view", timeout=60.0, params=image)
        if response.status_code >= 500:
            raise ComfyUnreachable(f"ComfyUI at {self.base_url} answered HTTP "
                                   f"{response.status_code} for /api/view")
        if response.status_code != 200:
            raise ComfyError(f"ComfyUI /api/view returned HTTP {response.status_code} "
                             f"for {image.get('filename')}")
        return response.content

    async def download_start(self, file: dict[str, str], limit: int) -> bytes:
        """The first `limit` bytes of a file ComfyUI saved, through /view. A server that
        ignores the range is read no further than that."""
        data = bytearray()
        try:
            async with self._http(60.0) as http, http.stream(
                    "GET", "/api/view", params=file,
                    headers={"Range": f"bytes=0-{limit - 1}"}) as response:
                if response.status_code not in (200, 206):
                    raise ComfyError(f"ComfyUI /api/view returned HTTP {response.status_code} "
                                     f"for {file.get('filename')}")
                async for piece in response.aiter_bytes():
                    data += piece
                    if len(data) >= limit:
                        break
        except httpx.HTTPError as exc:
            raise ComfyUnreachable(f"ComfyUI at {self.base_url} did not send "
                                   f"{file.get('filename')} ({type(exc).__name__})") from exc
        return bytes(data[:limit])

    async def upload_image(self, name: str, data: bytes, *,
                           content_type: str = "image/png") -> str:
        """Put a file in ComfyUI's input folder (the route takes a video as well).
        Returns the name a `LoadImage` or `LoadVideo` node takes for it."""
        response = await self._request(
            "POST", "/api/upload/image", timeout=120.0,
            files={"image": (name, data, content_type)}, data={"overwrite": "true"})
        if response.status_code != 200:
            raise ComfyError(f"ComfyUI /api/upload/image returned HTTP {response.status_code}")
        info = response.json()
        sub = info.get("subfolder") or ""
        return f"{sub}/{info['name']}" if sub else str(info["name"])

    async def cancel(self, prompt_id: str) -> None:
        """Take a job off ComfyUI's queue, or stop it if it is the one running."""
        where = await self.queued(prompt_id)
        if where == "pending":
            await self._request("POST", "/api/queue", json={"delete": [prompt_id]})
        elif where == "running":
            await self._request("POST", "/api/interrupt", json={"prompt_id": prompt_id})

    async def system_stats(self) -> dict:
        """ComfyUI's version and devices (from /system_stats). A cheap "is it up" probe.

        A proxy in front of a machine that is still booting answers 404 or 5xx here, so
        any non-200 is reported as unreachable rather than as a ComfyUI error."""
        response = await self._request("GET", "/api/system_stats", timeout=15.0)
        if response.status_code != 200:
            raise ComfyUnreachable(
                f"ComfyUI at {self.base_url} answered HTTP {response.status_code} to "
                "/api/system_stats; it is not up yet, or the address is wrong")
        try:
            data = response.json()
        except ValueError:
            data = None
        if not isinstance(data, dict):
            raise ComfyUnreachable(f"{self.base_url} answered, but not as a ComfyUI")
        return data

    async def model_files(self, folder: str) -> list[str]:
        """File names ComfyUI will load from one model folder (`GET /api/models/<folder>`)."""
        response = await self._request("GET", f"/api/models/{folder}", timeout=30.0)
        if response.status_code != 200:
            kind = UnknownModelFolder if response.status_code == 404 else ComfyError
            raise kind(
                f"ComfyUI at {self.base_url} answered HTTP {response.status_code} to "
                f"/api/models/{folder}")
        try:
            data = response.json()
        except ValueError:
            data = None
        if not isinstance(data, list):
            raise ComfyError(f"/api/models/{folder} did not return a list of files")
        return [str(name) for name in data]

    async def object_info(self) -> dict[str, Any]:
        """Every node class ComfyUI has registered, with its inputs (from /object_info)."""
        response = await self._request("GET", "/api/object_info", timeout=60.0)
        if response.status_code != 200:
            raise ComfyUnreachable(
                f"ComfyUI at {self.base_url} answered HTTP {response.status_code} to "
                "/api/object_info; it is not up yet, or the address is wrong")
        data = response.json()
        if not isinstance(data, dict):
            raise ComfyUnreachable(f"{self.base_url} answered, but not as a ComfyUI")
        return data

    async def node_types(self) -> set[str]:
        """The name of every node class ComfyUI has registered."""
        return set(await self.object_info())
