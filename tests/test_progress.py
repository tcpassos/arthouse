"""Live progress from ComfyUI's websocket (render.progress) and its way to the client."""
from __future__ import annotations

import asyncio
import contextlib
import json

import httpx
import pytest
import websockets
from mcp import Client
from mcp.server.mcpserver import Context, MCPServer

from arthouse import server
from arthouse.render import progress
from arthouse.render.client import ComfyClient, ComfyRejected


@pytest.fixture(autouse=True)
def _no_listeners_between_tests():
    yield
    for each in progress._listeners.values():
        with contextlib.suppress(RuntimeError):
            each.close()
    progress._listeners.clear()


GRAPH = {
    "1": {"class_type": "UNETLoader"}, "2": {"class_type": "CLIPTextEncode"},
    "7": {"class_type": "KSampler"}, "8": {"class_type": "VAEDecode"},
    "9": {"class_type": "SaveImage"},
}
WAN = {
    "1": {"class_type": "UNETLoader"}, "10": {"class_type": "KSamplerAdvanced"},
    "11": {"class_type": "KSamplerAdvanced"}, "20": {"class_type": "VAEDecode"},
    "30": {"class_type": "SaveVideo"},
}


def _ev(kind: str, **data) -> dict:
    return {"type": kind, "data": {"prompt_id": "p1", **data}}


def _state(node: str, value: float, maximum: float) -> dict:
    return _ev("progress_state", nodes={node: {"state": "running", "value": value,
                                               "max": maximum}})


def _listener(graph: dict) -> progress.Listener:
    lst = progress.Listener.__new__(progress.Listener)
    lst.prompts = {}
    lst._idle_since = 0.0
    lst._connected = asyncio.Event()
    lst._connected.set()
    lst.watch("p1", graph)
    return lst


def _texts(graph: dict, events: list[dict]) -> list[str]:
    lst = _listener(graph)
    out = [progress.describe(lst.prompts["p1"])[1]]
    for event in events:
        lst._on(event)
        out.append(progress.describe(lst.prompts["p1"])[1])
    return out


def test_an_image_render_as_the_pod_sent_it():
    # The order measured on a pod (14/12): the loaders pass in under a second, and
    # the model loads inside the sampler, which sits at step 0 for 12 s.
    texts = _texts(GRAPH, [
        _ev("execution_start"), _ev("execution_cached", nodes=[]),
        _ev("executing", node="1"), _state("1", 0, 1),
        _ev("executing", node="7"), _state("7", 0, 1),
        _state("7", 1, 6), _ev("progress", node="7", value=4, max=6),
        _ev("executing", node="8"), _ev("executing", node="9"),
        _ev("execution_success"),
    ])
    assert texts == [
        "Waiting in ComfyUI's queue", "Working", "Working",
        "Loading the model", "Loading the model",
        "Loading the model", "Loading the model",
        "Step 1 of 6", "Step 4 of 6", "Decoding", "Saving", "Finishing",
    ]


def test_two_samplers_are_passes_and_cached_ones_do_not_count():
    texts = _texts(WAN, [
        _ev("execution_start"), _ev("executing", node="10"), _state("10", 2, 4),
        _ev("executing", node="11"), _state("11", 1, 4),
    ])
    assert texts[-3:] == ["Pass 1 of 2, step 2 of 4", "Loading the model",
                          "Pass 2 of 2, step 1 of 4"]
    texts = _texts(WAN, [_ev("execution_cached", nodes=["10"]),
                         _ev("executing", node="11"), _state("11", 3, 4)])
    assert texts[-1] == "Step 3 of 4"


def test_events_of_other_prompts_are_ignored():
    lst = _listener(GRAPH)
    lst._on({"type": "execution_start", "data": {"prompt_id": "other"}})
    lst._on({"type": "status", "data": {"status": {"exec_info": {"queue_remaining": 1}}}})
    assert not lst.prompts["p1"].started


def test_a_dropped_socket_hides_the_old_reading_until_the_next_event():
    lst = _listener(GRAPH)
    lst._on(_ev("executing", node="7"))
    lst._on(_state("7", 5, 20))
    lst.prompts["p1"].stale = True   # what _run does when the socket closes
    assert progress.describe(lst.prompts["p1"]) is None
    lst._on(_state("7", 9, 20))
    assert progress.describe(lst.prompts["p1"])[1] == "Step 9 of 20"


def test_one_step_sampler_and_display_node_ids():
    lst = _listener(GRAPH)
    lst._on(_ev("executing", node="7"))
    lst._on(_state("7", 1, 1))
    assert progress.describe(lst.prompts["p1"])[1] == "Step 1 of 1"
    # A node expanded at run time is reported by the node of the graph it came from.
    lst._on(_ev("executing", node="8.0.1", display_node="8"))
    assert progress.describe(lst.prompts["p1"])[1] == "Decoding"


def test_unfinished_prompts_are_forgotten_after_hours(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(progress, "_now", lambda: now[0])
    lst = _listener(GRAPH)
    now[0] = progress.KEEP_SILENT + 1
    lst.watch("p2", GRAPH)
    assert set(lst.prompts) == {"p2"}


def test_steps_are_throttled_but_stages_are_not(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(progress, "_now", lambda: now[0])
    t = progress.Throttle()
    assert t.due("sample:7", "Step 1 of 20")
    now[0] = 1.0
    assert not t.due("sample:7", "Step 2 of 20")
    assert t.due("decode", "Decoding")
    now[0] = 2.0
    assert not t.due("decode", "Decoding")
    now[0] = 5.0
    assert t.due("sample:7", "Step 9 of 20")


# --------------------------------------------------------------------------- #
# ComfyClient against a fake ComfyUI: HTTP by MockTransport, a real local websocket
# --------------------------------------------------------------------------- #

class FakeComfyWs:
    def __init__(self, events: list[dict]) -> None:
        self.events = events
        self.client_ids: list[str] = []
        self.submitted = asyncio.Event()
        self.sent = asyncio.Event()
        self.asked_ids: list[str] = []

    async def handler(self, ws) -> None:
        self.client_ids.append(ws.request.path.split("clientId=")[1])
        await ws.send(json.dumps({"type": "status", "data": {"status": {}}}))
        await self.submitted.wait()
        for event in self.events:
            await ws.send(json.dumps(event))
            await asyncio.sleep(0.1)
        self.sent.set()
        await ws.wait_closed()

    def http(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/prompt":
            self.submitted.set()
            body = json.loads(request.content)
            assert body["client_id"] == progress.CLIENT_ID
            self.asked_ids.append(body["prompt_id"])
            return httpx.Response(200, json={"prompt_id": "p1", "node_errors": {}})
        if request.url.path == "/api/history/p1":
            if not self.sent.is_set():
                return httpx.Response(200, json={})
            return httpx.Response(200, json={"p1": {
                "status": {"status_str": "success", "completed": True}, "outputs": {}}})
        return httpx.Response(404)


@pytest.mark.asyncio
async def test_wait_reports_each_stage_to_the_reporter(monkeypatch):
    monkeypatch.setattr(progress, "STEP_REPORT_EVERY", 0.0)
    fake = FakeComfyWs([
        _ev("execution_start"), _ev("executing", node="7"), _state("7", 3, 6),
        _ev("executing", node="8"), _ev("execution_success"),
    ])
    async with websockets.serve(fake.handler, "127.0.0.1", 0) as ws_server:
        port = ws_server.sockets[0].getsockname()[1]
        client = ComfyClient(f"http://127.0.0.1:{port}", live=True,
                             transport=httpx.MockTransport(fake.http))
        seen: list[str] = []

        async def collect(line: str) -> None:
            seen.append(line)

        token = progress.reporter.set(collect)
        try:
            pid = await client.submit(GRAPH)
            await client.wait(pid, timeout=10, poll=0.02)
        finally:
            progress.reporter.reset(token)
            progress.listener(client.base_url, {}).close()
    assert fake.client_ids == [progress.CLIENT_ID]
    assert seen[0] in ("Waiting in ComfyUI's queue", "Loading the model")
    assert "Step 3 of 6" in seen and "Decoding" in seen
    # The id arthouse chose was sent, and the entry follows the one ComfyUI answered.
    assert fake.asked_ids and fake.asked_ids[0] != "p1"
    assert progress.lookup(fake.asked_ids[0]) is None
    assert progress.lookup("p1").finished


@pytest.mark.asyncio
async def test_no_websocket_means_no_progress_and_no_failure(monkeypatch):
    monkeypatch.setattr(progress, "CONNECT_WAIT", 0.5)
    fake = FakeComfyWs([])
    fake.sent.set()
    # Nothing listens on this port: the socket fails, the render goes on.
    client = ComfyClient("http://127.0.0.1:9", live=True,
                         transport=httpx.MockTransport(fake.http))
    pid = await client.submit(GRAPH)
    await client.wait(pid, timeout=5, poll=0.0)
    # Followed, but never said to be waiting in a queue it may not be in.
    assert progress.text("p1") is None


@pytest.mark.asyncio
async def test_a_rejected_prompt_is_not_followed(monkeypatch):
    monkeypatch.setattr(progress, "CONNECT_WAIT", 0.2)
    client = ComfyClient("http://127.0.0.1:9", live=True, transport=httpx.MockTransport(
        lambda r: httpx.Response(400, json={"error": {"message": "bad"}})))
    with pytest.raises(ComfyRejected):
        await client.submit(GRAPH)
    assert not progress.listener(client.base_url, {}).prompts


def test_how_long_comfyui_has_been_quiet_about_a_prompt(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(progress, "_now", lambda: now[0])
    p = progress.PromptProgress(classes={})
    monkeypatch.setattr(progress, "lookup", lambda prompt_id: p if prompt_id == "p1" else None)
    now[0] += 90
    assert progress.quiet_for("p1") == 90
    assert progress.quiet_for("another") is None  # not sent by this process
    p.stale = True  # the socket dropped: the silence is its own
    assert progress.quiet_for("p1") is None


def test_a_test_transport_turns_live_progress_off():
    client = ComfyClient("http://comfy.test", transport=httpx.MockTransport(lambda r: None))
    assert client.client_id != progress.CLIENT_ID


# --------------------------------------------------------------------------- #
# from the reporter to MCP progress notifications
# --------------------------------------------------------------------------- #

@pytest.mark.asyncio
async def test_decorated_tool_sends_progress_notifications():
    mcp = MCPServer("t")

    @mcp.tool()
    @server._reports_progress
    async def slow(name: str, ctx: Context | None = None) -> str:
        send = progress.reporter.get()
        await send("Loading the model")
        await send("Step 1 of 2")
        return name

    got: list[tuple[float, str | None]] = []

    async def on_progress(value: float, total: float | None, message: str | None) -> None:
        got.append((value, message))

    async with Client(mcp) as client:
        tools = await client.list_tools()
        assert "ctx" not in tools.tools[0].input_schema["properties"]
        await client.call_tool("slow", {"name": "x"}, progress_callback=on_progress)
    assert got == [(1, "Loading the model"), (2, "Step 1 of 2")]
    assert progress.reporter.get() is None


def test_the_waiting_tools_receive_the_context():
    for name in ("render", "run_workflow", "get_generation", "edit"):
        assert server.mcp._tool_manager.get_tool(name).context_kwarg == "ctx", name
