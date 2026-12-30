"""Plugin render spine: slots, model packages, and a generation against a fake ComfyUI."""
from __future__ import annotations

import io
import json
from pathlib import Path

import httpx
import pytest

from arthouse import connection
from arthouse.modelpkg import PackageError, list_packages, load_package
from arthouse.render import generate as gen_mod
from arthouse.render import slots
from arthouse.render.client import (
    ComfyClient,
    ComfyRejected,
    ComfyUnauthorized,
    ComfyUnreachable,
)
from arthouse.settings import PROJECT_ROOT

MODELS_DIR = PROJECT_ROOT / "models"


# --------------------------------------------------------------------------- #
# slots
# --------------------------------------------------------------------------- #

def _graph() -> dict:
    return {
        "1": {"class_type": "Text", "_meta": {"title": "POSITIVE"}, "inputs": {"value": "a"}},
        "2": {"class_type": "Text", "_meta": {"title": "NEGATIVE"}, "inputs": {"value": "b"}},
        "9:3": {"class_type": "Seed", "inputs": {"seed": 1}},
        "4": {"class_type": "Encode", "inputs": {"text": ["1", 0]}},
    }


def test_slot_by_node_id_splits_on_last_dot():
    assert slots.resolve(_graph(), "seed", "9:3.seed") == [("9:3", "seed")]


def test_slot_by_class_type_and_title():
    spec = {"class_type": "Text", "input": "value", "title": "NEGATIVE"}
    assert slots.resolve(_graph(), "negative", spec) == [("2", "value")]


def test_slot_list_sets_every_target():
    graph = _graph()
    targets = slots.resolve(graph, "positive", ["1.value", "2.value"])
    slots.apply(graph, targets, "x")
    assert graph["1"]["inputs"]["value"] == graph["2"]["inputs"]["value"] == "x"


@pytest.mark.parametrize("spec, fragment", [
    ("99.value", "not in the workflow"),
    ("1.nope", "has no input"),
    ("novalue", "is not '<node id>.<input>'"),
    ({"class_type": "Text", "input": "value"}, "2 nodes"),
    ({"class_type": "Missing", "input": "value"}, "no node"),
    ("4.text", "wired from another node"),
    ([], "empty target list"),
])
def test_slot_errors_are_specific(spec, fragment):
    with pytest.raises(slots.SlotError, match=fragment):
        slots.resolve(_graph(), "s", spec)


# --------------------------------------------------------------------------- #
# model packages — the conformance test: every folder under models/ must load
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("name", list_packages(MODELS_DIR))
def test_every_model_package_loads(name):
    pkg = load_package(MODELS_DIR / name)
    assert pkg.name == name
    assert len(pkg.guide.text) > 200
    if "generate" not in pkg.operations:  # a package of video workflows
        assert pkg.workflows()
        return
    graph, resolved = gen_mod.build_graph(pkg, prompt="1girl, test", seed=7)
    assert resolved["width"] > 0 and resolved["height"] > 0
    # Building must not leave the source graph mutated.
    assert pkg.graphs["generate"] != graph


def _write_package(root: Path, manifest: str, graph: dict | None = None) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "model.yaml").write_text(manifest, encoding="utf-8")
    (root / "guide.md").write_text("# Demo guide. Write tags.", encoding="utf-8")
    (root / "wf.json").write_text(json.dumps(graph or _graph()), encoding="utf-8")
    return root


_MANIFEST = """
name: demo
negative: true
operations:
  generate:
    workflow: wf.json
    slots:
      positive: "1.value"
      negative: "2.value"
      seed: "9:3.seed"
      width: "5.width"
      height: "5.height"
    params:
      steps: {slot: "6.steps", default: 20}
    sizes:
      tall: [768, 1280]
      wide: [1280, 768]
"""


def _demo_graph() -> dict:
    graph = _graph()
    graph["5"] = {"class_type": "Latent", "inputs": {"width": 1, "height": 1}}
    graph["6"] = {"class_type": "Sched", "inputs": {"steps": 1}}
    return graph


def test_package_fills_every_slot(tmp_path):
    pkg = load_package(_write_package(tmp_path / "demo", _MANIFEST, _demo_graph()))
    graph, resolved = gen_mod.build_graph(pkg, prompt="p", negative_prompt="n", seed=42,
                                          size="wide", params={"steps": 30})
    assert graph["1"]["inputs"]["value"] == "p"
    assert graph["2"]["inputs"]["value"] == "n"
    assert graph["9:3"]["inputs"]["seed"] == 42
    assert (graph["5"]["inputs"]["width"], graph["5"]["inputs"]["height"]) == (1280, 768)
    assert graph["6"]["inputs"]["steps"] == 30
    assert resolved == {"size": "wide", "width": 1280, "height": 768, "params": {"steps": 30}}


def test_package_defaults(tmp_path):
    pkg = load_package(_write_package(tmp_path / "demo", _MANIFEST, _demo_graph()))
    graph, resolved = gen_mod.build_graph(pkg, prompt="p", seed=1)
    assert resolved["size"] == "tall" and resolved["params"] == {"steps": 20}
    assert graph["2"]["inputs"]["value"] == ""  # negative slot is cleared, not left stale


@pytest.mark.parametrize("kwargs, fragment", [
    ({"size": "huge"}, "unknown size"),
    ({"params": {"cfg": 3}}, "unknown param"),
    ({"params": {"steps": "many"}}, "param 'steps'"),
    ({"prompt": "  "}, "prompt is empty"),
])
def test_build_graph_rejects_bad_input(tmp_path, kwargs, fragment):
    pkg = load_package(_write_package(tmp_path / "demo", _MANIFEST, _demo_graph()))
    args = {"prompt": "p", "seed": 1, **kwargs}
    with pytest.raises(gen_mod.RenderInputError, match=fragment):
        gen_mod.build_graph(pkg, **args)


def test_package_with_unresolvable_slot_fails_at_load(tmp_path):
    with pytest.raises(PackageError, match="node '5' is not in the workflow"):
        load_package(_write_package(tmp_path / "demo", _MANIFEST))  # graph lacks node 5


def test_package_missing_required_slot_fails_at_load(tmp_path):
    manifest = _MANIFEST.replace('      negative: "2.value"\n', "")
    with pytest.raises(PackageError, match="missing required slot.*negative"):
        load_package(_write_package(tmp_path / "demo", manifest, _demo_graph()))


def test_package_without_a_guide_fails_at_load(tmp_path):
    root = _write_package(tmp_path / "demo", _MANIFEST, _demo_graph())
    (root / "guide.md").write_text("   ", encoding="utf-8")
    with pytest.raises(PackageError, match="guide.md is missing or empty"):
        load_package(root)


def test_ui_format_workflow_is_rejected(tmp_path):
    with pytest.raises(PackageError, match="UI-format workflow"):
        load_package(_write_package(tmp_path / "demo", _MANIFEST, {"nodes": [], "links": []}))


# --------------------------------------------------------------------------- #
# a generation against a fake ComfyUI
# --------------------------------------------------------------------------- #

def _png() -> bytes:
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), (200, 40, 90)).save(buffer, format="PNG")
    return buffer.getvalue()


class FakeComfy:
    """Just enough of ComfyUI's HTTP API: /prompt, /history/{id}, /view."""

    def __init__(self, *, polls_before_done: int = 2, outputs: dict | None = None,
                 reject: dict | None = None, error: dict | None = None) -> None:
        self.submitted: list[dict] = []
        self.polls = 0
        self.polls_before_done = polls_before_done
        self.outputs = outputs if outputs is not None else {
            "9": {"images": [{"filename": "temp.png", "subfolder": "", "type": "temp"},
                             {"filename": "out.png", "subfolder": "x", "type": "output"}]}}
        self.reject, self.error = reject, error
        self.viewed: list[dict] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/api/prompt":
            if self.reject:
                return httpx.Response(400, json=self.reject)
            self.submitted.append(json.loads(request.content))
            return httpx.Response(200, json={"prompt_id": "pid-1", "node_errors": {}})
        if path == "/api/history/pid-1":
            self.polls += 1
            if self.polls <= self.polls_before_done:
                return httpx.Response(200, json={})
            if self.error:
                return httpx.Response(200, json={"pid-1": {"status": {
                    "status_str": "error", "completed": False,
                    "messages": [["execution_error", self.error]]}, "outputs": {}}})
            return httpx.Response(200, json={"pid-1": {
                "status": {"status_str": "success", "completed": True}, "outputs": self.outputs}})
        if path == "/api/view":
            self.viewed.append(dict(request.url.params))
            return httpx.Response(200, content=_png())
        return httpx.Response(404)


def _client(fake) -> ComfyClient:
    return ComfyClient("http://comfy.test", transport=httpx.MockTransport(fake))


@pytest.fixture
def pkg(tmp_path):
    return load_package(_write_package(tmp_path / "demo", _MANIFEST, _demo_graph()))


async def _run(fake, pkg, tmp_path, *, timeout: float = 5.0, **kwargs):
    client = _client(fake)
    gens, images = tmp_path / "generations", tmp_path / "images"
    gen = await gen_mod.start(client, pkg, gens, prompt="p", **kwargs)
    return await gen_mod.finish(client, gen, gens, images, timeout=timeout, poll=0.0), gens, images


@pytest.mark.asyncio
async def test_generation_end_to_end(pkg, tmp_path):
    fake = FakeComfy()
    gen, gens, images = await _run(fake, pkg, tmp_path, negative_prompt="n", seed=123,
                                    scene="two friends, rain")

    assert gen.status == "done" and gen.seed == 123
    assert gen.scene == "two friends, rain"
    assert "scene" not in json.dumps(fake.submitted[0])  # the sheet never reaches ComfyUI
    sent = fake.submitted[0]["prompt"]
    assert sent["1"]["inputs"]["value"] == "p" and sent["9:3"]["inputs"]["seed"] == 123
    # Saved outputs are preferred over temp previews, and land under our own id.
    assert fake.viewed[0]["filename"] == "out.png"
    assert Path(gen.images[0]) == images / f"{gen.id}.png"
    assert Path(gen.images[0]).read_bytes() == _png()
    # The sidecar round-trips, so a later call can find the generation.
    assert gen_mod.load_generation(gens, gen.id) == gen


@pytest.mark.asyncio
async def test_generation_gets_a_random_seed_when_omitted(pkg, tmp_path):
    gen, _, _ = await _run(FakeComfy(), pkg, tmp_path)
    assert 0 <= gen.seed < 2**32


@pytest.mark.asyncio
async def test_slow_render_stays_running_and_resumes(pkg, tmp_path):
    fake = FakeComfy(polls_before_done=3)
    client = _client(fake)
    gens, images = tmp_path / "generations", tmp_path / "images"
    gen = await gen_mod.start(client, pkg, gens, prompt="p")

    gen = await gen_mod.finish(client, gen, gens, images, timeout=0.0, poll=0.0)
    assert gen.status == "running" and not gen.images

    reloaded = gen_mod.load_generation(gens, gen.id)
    done = await gen_mod.finish(client, reloaded, gens, images, timeout=5.0, poll=0.0)
    assert done.status == "done" and Path(done.images[0]).is_file()


@pytest.mark.asyncio
async def test_an_image_comfyui_lost_fails_only_where_it_was_sent(pkg, tmp_path):
    def restarted(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/queue":
            return httpx.Response(200, json={"queue_running": [], "queue_pending": []})
        known = request.url.path == "/api/history/pid-1"
        return httpx.Response(200 if known else 404, json={})

    gens, images = tmp_path / "generations", tmp_path / "images"
    gen = await gen_mod.start(_client(FakeComfy()), pkg, gens, prompt="p")
    assert gen.comfyui_url == "http://comfy.test"
    older = gen.model_copy(update={"comfyui_url": None})
    kept = await gen_mod.finish(_client(restarted), older, gens, images, timeout=0.2, poll=0.0)
    assert kept.status == "running"
    lost = await gen_mod.finish(_client(restarted), gen, gens, images, timeout=5.0, poll=0.0)
    assert lost.status == "failed" and "no longer has prompt" in lost.error


@pytest.mark.asyncio
async def test_a_slow_image_is_followed_like_a_video(pkg, tmp_path, monkeypatch):
    from arthouse import server
    monkeypatch.setenv("ARTHOUSE_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("ARTHOUSE_RENDER_WAIT", "0")
    monkeypatch.setattr(server, "_settings", None)

    def rendering(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/queue":
            return httpx.Response(200, json={"queue_running": [[0, "pid-1"]], "queue_pending": []})
        known = request.url.path == "/api/history/pid-1"
        return httpx.Response(200 if known else 404, json={})

    asked: list[str | None] = []
    monkeypatch.setattr(server, "_client_of",
                        lambda gen: asked.append(gen.comfyui_url) or _client(rendering))
    folder = server.settings().generations_dir
    gen = await gen_mod.start(_client(FakeComfy()), pkg, folder, prompt="p")
    told = json.loads((await server.get_generation(gen.id))[0])
    assert told["next"] == server._CALL_AGAIN and "prompt" not in told
    assert set(asked) == {"http://comfy.test"}  # where it was sent, whatever `connect` says now
    gen.created_at -= 3 * 3600
    gen_mod.save_generation(folder, gen)
    told = json.loads((await server.get_generation(gen.id))[0])
    assert told["next"].startswith("Not done 2 hours after")


@pytest.mark.asyncio
async def test_finished_without_images_is_reported(pkg, tmp_path):
    gen, _, _ = await _run(FakeComfy(outputs={}), pkg, tmp_path)
    assert gen.status == "failed" and "no image" in gen.error


@pytest.mark.asyncio
async def test_execution_error_names_the_node(pkg, tmp_path):
    fake = FakeComfy(error={"node_id": "12", "node_type": "KSampler",
                            "exception_message": "CUDA out of memory"})
    gen, _, _ = await _run(fake, pkg, tmp_path)
    assert gen.status == "failed"
    assert "node 12 (KSampler): CUDA out of memory" in gen.error


@pytest.mark.asyncio
async def test_validation_error_is_flattened(pkg, tmp_path):
    fake = FakeComfy(reject={
        "error": {"message": "Prompt outputs failed validation"},
        "node_errors": {"8": {"class_type": "UNETLoader", "errors": [
            {"message": "Value not in list", "details": "unet_name: 'x' not in [...]"}]}}})
    with pytest.raises(ComfyRejected, match=r"node 8 \(UNETLoader\): unet_name"):
        await gen_mod.start(_client(fake), pkg, tmp_path / "g", prompt="p")


@pytest.mark.asyncio
async def test_unreachable_comfyui_says_so(pkg, tmp_path):
    def refuse(request):
        raise httpx.ConnectError("refused")

    with pytest.raises(ComfyUnreachable, match="did not answer"):
        await gen_mod.start(_client(refuse), pkg, tmp_path / "g", prompt="p")


@pytest.mark.parametrize("bad_id", ["../secret", "a/b", "C:\\x", "x.json", ""])
def test_generation_id_cannot_escape_the_directory(tmp_path, bad_id):
    assert gen_mod.load_generation(tmp_path, bad_id) is None


@pytest.mark.asyncio
async def test_auth_header_is_sent_on_every_request(pkg, tmp_path):
    fake, seen = FakeComfy(), []

    def record(request):
        seen.append(request.headers.get("authorization"))
        return fake(request)

    client = ComfyClient("http://comfy.test", auth="Bearer s3cret",
                         transport=httpx.MockTransport(record))
    gen = await gen_mod.start(client, pkg, tmp_path / "g", prompt="p")
    gen = await gen_mod.finish(client, gen, tmp_path / "g", tmp_path / "i", timeout=5.0, poll=0.0)
    assert gen.status == "done"
    assert len(seen) >= 3 and set(seen) == {"Bearer s3cret"}  # /prompt, /history, /view


@pytest.mark.asyncio
@pytest.mark.parametrize("auth, fragment", [
    ("", "no credential is set"),
    ("Bearer wrong", "the configured credential was refused"),
])
async def test_refused_credentials_are_explained_without_leaking(pkg, tmp_path, auth, fragment):
    client = ComfyClient("http://comfy.test", auth=auth,
                         transport=httpx.MockTransport(lambda r: httpx.Response(401)))
    with pytest.raises(ComfyUnauthorized, match=fragment) as err:
        await gen_mod.start(client, pkg, tmp_path / "g", prompt="p")
    assert "wrong" not in str(err.value)


# --------------------------------------------------------------------------- #
# connection: which ComfyUI, switchable at runtime
# --------------------------------------------------------------------------- #

def test_connection_round_trip_and_reset(tmp_path):
    assert connection.read(tmp_path) is None
    connection.write(tmp_path, "https://pod-8188.proxy.runpod.net/")
    assert connection.read(tmp_path) == "https://pod-8188.proxy.runpod.net"
    connection.write(tmp_path, None)
    assert connection.read(tmp_path) is None


@pytest.mark.parametrize("url, fragment", [
    ("ftp://host", "not an http"),
    ("pod-8188.proxy.runpod.net", "not an http"),
    ("https://user:secret@host", "no credentials in the URL"),
    ("https://host/?token=abc", "base address"),
    ("", "not an http"),
])
def test_connection_rejects_bad_addresses(url, fragment):
    with pytest.raises(connection.ConnectionError_, match=fragment):
        connection.normalize(url)


def test_unreadable_connection_file_means_no_override(tmp_path):
    (tmp_path / connection.FILE_NAME).write_text("{not json", encoding="utf-8")
    assert connection.read(tmp_path) is None
    (tmp_path / connection.FILE_NAME).write_text('{"url": "javascript:alert(1)"}', encoding="utf-8")
    assert connection.read(tmp_path) is None


@pytest.mark.parametrize("url, allowed", [
    ("https://pod-8188.proxy.runpod.net", True),
    ("http://127.0.0.1:8188", True),
    ("http://localhost:8188", True),
    ("http://203.0.113.7:8188", False),   # plain HTTP to another host would expose it
])
def test_credential_only_travels_where_it_stays_private(url, allowed):
    assert connection.may_carry_auth(url) is allowed


# --------------------------------------------------------------------------- #
# package requirements
# --------------------------------------------------------------------------- #

_REQUIREMENTS = """
requirements:
  min_vram_gb: 8
  container_disk_gb: 20
  volume_gb: 30
  comfyforge_config: deploy.json
"""


def test_package_requirements_load(tmp_path):
    root = _write_package(tmp_path / "demo", _MANIFEST + _REQUIREMENTS, _demo_graph())
    (root / "deploy.json").write_text('{"nodes": [], "models": []}', encoding="utf-8")
    pkg = load_package(root)
    assert (pkg.requirements.min_vram_gb, pkg.requirements.volume_gb) == (8, 30)


def test_package_with_missing_comfyforge_config_fails_at_load(tmp_path):
    root = _write_package(tmp_path / "demo", _MANIFEST + _REQUIREMENTS, _demo_graph())
    with pytest.raises(PackageError, match="comfyforge config for demo not found"):
        load_package(root)


def test_requirements_are_optional(pkg):
    assert pkg.requirements is None


@pytest.mark.parametrize("name", list_packages(MODELS_DIR))
def test_shipped_package_is_presented(name):
    """A shipped package says what it is, and the README's table lists it."""
    pkg = load_package(MODELS_DIR / name)
    assert pkg.title and pkg.description
    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    row = next((line for line in readme.splitlines() if line.startswith(f"| `{name}` |")), None)
    assert row is not None, f"README.md has no row for the package '{name}'"
    assert pkg.title in row and pkg.status in row


def test_catalog_is_up_to_date():
    """models/index.json is generated; regenerate it with `python -m arthouse.catalog`."""
    from arthouse.catalog import INDEX_FILE, render_index
    assert (MODELS_DIR / INDEX_FILE).read_text(encoding="utf-8") == render_index(MODELS_DIR)


class FakeClock:
    """time.monotonic and asyncio.sleep for ComfyClient.wait, without waiting."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.now += seconds


class StallingComfy(FakeComfy):
    """/history and /queue time out (each costing `stall` fake seconds) on the polls
    listed in `silent`, counted from 1; the prompt is done on poll `done_on`."""

    def __init__(self, clock: FakeClock, *, silent: set[int], done_on: int = 10**9,
                 stall: float = 20.0, queue: str = "running") -> None:
        super().__init__(polls_before_done=0)
        self.clock, self.silent, self.done_on, self.stall = clock, silent, done_on, stall
        self.queue_state, self.calls = queue, 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path in ("/api/history/pid-1", "/api/queue"):
            if path == "/api/history/pid-1":
                self.calls += 1
            if self.calls in self.silent:
                self.clock.now += self.stall
                raise httpx.ReadTimeout("no answer", request=request)
            if path == "/api/queue":
                running = [[0, "pid-1"]] if self.queue_state == "running" else []
                return httpx.Response(200, json={"queue_running": running, "queue_pending": []})
            if self.calls < self.done_on:
                return httpx.Response(200, json={})
        return super().__call__(request)


@pytest.fixture
def clock(monkeypatch):
    from arthouse.render import client as client_mod
    fake = FakeClock()
    monkeypatch.setattr(client_mod, "_now", fake)
    monkeypatch.setattr(client_mod, "_sleep", fake.sleep)
    return fake


@pytest.mark.asyncio
async def test_wait_rides_out_a_comfyui_that_stops_answering(clock):
    comfy = StallingComfy(clock, silent={2, 3, 4}, done_on=5)
    entry = await _client(comfy).wait("pid-1", timeout=300, poll=1.0, detect_lost=True)
    assert entry["status"]["status_str"] == "success"


@pytest.mark.asyncio
async def test_wait_gives_up_after_the_grace_without_an_answer(clock):
    from arthouse.render.client import POLL_GRACE
    comfy = StallingComfy(clock, silent=set(range(2, 10**6)))
    with pytest.raises(ComfyUnreachable):
        await _client(comfy).wait("pid-1", timeout=10**4, poll=1.0)
    assert clock.now >= POLL_GRACE


@pytest.mark.asyncio
async def test_wait_out_of_time_while_silent_is_still_running(clock):
    from arthouse.render.client import ComfyTimeout
    comfy = StallingComfy(clock, silent=set(range(2, 10**6)))
    with pytest.raises(ComfyTimeout):
        await _client(comfy).wait("pid-1", timeout=30, poll=1.0)


@pytest.mark.asyncio
async def test_wait_that_never_heard_comfyui_says_unreachable(clock):
    comfy = StallingComfy(clock, silent=set(range(1, 10**6)))
    with pytest.raises(ComfyUnreachable):
        await _client(comfy).wait("pid-1", timeout=30, poll=1.0)


@pytest.mark.asyncio
async def test_wait_silence_restarts_after_an_answer(clock):
    # 4 silent polls (80 s), one answer, 4 more: never 90 s in a row.
    comfy = StallingComfy(clock, silent={1, 2, 3, 4, 6, 7, 8, 9}, done_on=10)
    entry = await _client(comfy).wait("pid-1", timeout=10**4, poll=1.0)
    assert entry["status"]["status_str"] == "success"


@pytest.mark.asyncio
async def test_wait_lost_prompt_after_a_silent_gap(clock):
    from arthouse.render.client import ComfyLost
    comfy = StallingComfy(clock, silent={2, 3}, queue="absent")
    with pytest.raises(ComfyLost):
        await _client(comfy).wait("pid-1", timeout=10**4, poll=1.0, detect_lost=True)


@pytest.mark.asyncio
async def test_history_502_counts_as_silence(clock):
    seen = {"n": 0}

    def proxy(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/history/pid-1":
            seen["n"] += 1
            if seen["n"] <= 2:
                return httpx.Response(502)
            return httpx.Response(200, json={"pid-1": {
                "status": {"status_str": "success", "completed": True}, "outputs": {}}})
        return httpx.Response(404)

    entry = await _client(proxy).wait("pid-1", timeout=300, poll=1.0)
    assert entry["status"]["completed"] is True
