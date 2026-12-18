"""check_environment: `ready` is always reported, and waiting retries until ComfyUI is up."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from arthouse import server
from arthouse.modelpkg import PackageError, load_package
from arthouse.render.client import ComfyUnauthorized, ComfyUnreachable

ONLY_PACKAGE = "anima"
MODELS = next(p for p in Path(server.__file__).parents if (p / "models" / "anima").is_dir()) / "models"


class _Client:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = 0

    async def node_types(self):
        self.calls += 1
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


@pytest.fixture
def env(monkeypatch, tmp_path):
    monkeypatch.setenv("ARTHOUSE_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(server, "_settings", None)
    monkeypatch.setattr(server, "_packages", None)
    naps = []

    async def nap(seconds):
        naps.append(seconds)

    monkeypatch.setattr(server.asyncio, "sleep", nap)

    def use(outcomes):
        client = _Client(outcomes)
        monkeypatch.setattr(server, "_client", lambda: client)
        return client

    return use, naps


def _installed():
    pkg = server.package()
    graph = pkg.graphs["generate"]
    types = {node["class_type"] for node in graph.values()}
    types.update(entry.insert.class_type for entry in pkg.library.values() if entry.insert)
    return types


@pytest.mark.asyncio
async def test_not_up_reports_ready_false_without_waiting(env):
    use, naps = env
    client = use([ComfyUnreachable("not up yet")])
    report = json.loads(await server.check_environment())
    assert report["ready"] is False and "not up yet" in report["comfyui"]
    assert client.calls == 1 and naps == []


@pytest.mark.asyncio
async def test_waiting_retries_until_comfyui_answers(env):
    use, naps = env
    client = use([ComfyUnreachable("404"), ComfyUnreachable("502"), _installed()])
    report = json.loads(await server.check_environment(wait_seconds=60))
    assert report["ready"] is True and report["comfyui"] == "ok"
    assert client.calls == 3 and len(naps) == 2


@pytest.mark.asyncio
async def test_a_refused_credential_is_not_waited_on(env):
    use, naps = env
    client = use([ComfyUnauthorized("refused")])
    report = json.loads(await server.check_environment(wait_seconds=60))
    assert report["ready"] is False and "refused" in report["comfyui"]
    assert client.calls == 1 and naps == []


@pytest.mark.asyncio
async def test_a_missing_default_weight_does_not_clear_ready(env):
    use, _ = env
    client = use([_installed() | {"LoraLoaderModelOnly"}])

    async def model_files(folder):
        assert folder in ("diffusion_models", "model_patches", "geometry_estimation", "loras",
                          "background_removal", "upscale_models")
        return [r"ANIMA\other.safetensors"]

    client.model_files = model_files
    report = json.loads(await server.check_environment())
    assert report["ready"] is True
    assert report["weights"][0]["file"] == "anima-turbo-v1.2b.safetensors"
    assert report["weights"][0]["installed"] is False
    # The file of a control is reported the same way, with where to get it.
    lines = next(w for w in report["weights"] if w["kind"] == "control:lines")
    assert lines["kind"] == "control:lines" and lines["installed"] is False
    assert lines["url"].endswith("/anima-lllite-any-test-like-v2.safetensors")
    # Its nodes are not among the ones the test ComfyUI has: said apart from `ready`.
    assert "AnimaLLLiteApply" in report["controls_unavailable"]["lines"]
    # What to do about each: a node of ComfyUI's own asks for an update, a node the
    # package says a custom node provides asks for that custom node.
    remedies = report["to_get_the_missing_nodes"]
    own = next(r for r in remedies if "AnimaLLLiteApply" in r["node_types"])
    assert "custom_node" not in own and "Update ComfyUI" in own["do"]
    custom = next(r for r in remedies if "AnimaRoleRefKVApply" in r["node_types"])
    assert custom["custom_node"] == {
        "url": "https://huggingface.co/AnticPan/Anima-Role-Ref-KV",
        "ref": "54fa54cf949b3cba9f07dd015c8da570e406cdba", "subdir": "comfyui"}
    assert custom["node_types"] == ["AnimaRoleRefKVApply"]


@pytest.mark.asyncio
async def test_missing_nodes_mean_not_ready(env):
    use, _ = env
    use([{"SaveImage"}])
    report = json.loads(await server.check_environment())
    assert report["ready"] is False and "KSampler" in report["missing_node_types"]["generate"]
    assert any("KSampler" in r["node_types"] for r in report["to_get_the_missing_nodes"])


def test_declared_custom_nodes_are_listed_and_used():
    packages = [load_package(MODELS / name) for name in ("anima", "krea2")]
    assert all(pkg.custom_nodes for pkg in packages)
    for pkg in packages:
        used = {n.get("class_type") for g in pkg.graphs.values() for n in g.values() if isinstance(n, dict)}
        used.update(n["class_type"] for c in pkg.controls.values() for n in c.nodes.values())
        used.update(e.insert.class_type for e in pkg.library.values() if e.insert is not None)
        if pkg.instruct():
            used.update(n["class_type"] for n in pkg.instruct().nodes.values())
        for url, types in pkg.custom_nodes.items():
            assert set(types) <= used, f"{pkg.name}: {url} is said to provide a type the package does not use"


def test_a_custom_node_the_config_does_not_install_is_refused(tmp_path):
    copy = tmp_path / "anima"
    shutil.copytree(MODELS / "anima", copy)
    text = (copy / "model.yaml").read_text(encoding="utf-8")
    (copy / "model.yaml").write_text(text.replace("AnticPan/Anima-Role-Ref-KV: [", "someone/else: ["), encoding="utf-8")
    with pytest.raises(PackageError, match="custom_nodes names"):
        load_package(copy)
