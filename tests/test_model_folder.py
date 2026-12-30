"""A package whose model comes as a folder of files (`model_folder` in model.yaml): how it
is declared, installed as a whole, and told apart from a node that only offers its name."""
from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import pytest

from arthouse import comfy_paths, install, jobs, server
from arthouse.modelpkg import PackageError, load_package
from arthouse.render.client import ComfyClient, ComfyError
from tests.test_install import _safetensors
from tests.test_install_package import _wait
from tests.test_install_pinned import _sha, _transport

pytestmark = pytest.mark.anyio

FOLDER = "tts/VoxCPM/VoxCPM2"
REPO = "https://huggingface.co/someone/voice/resolve/abc/"
#: In the order of the package's list: the file the node looks for is the last.
BODIES = {"config.json": b'{"architecture": "voice"}', "audiovae.pth": b"\x80\x02pickle" * 64,
          "model.safetensors": _safetensors(4096)}
MANIFEST = """
name: voice
requirements: {min_vram_gb: 8, container_disk_gb: 20, volume_gb: 6, comfyforge_config: comfyforge.json}
model_folder: {node: Speak, input: model_name, name: VoxCPM2, folder: tts/VoxCPM/VoxCPM2}
operations:
  speak:
    workflow: speak.json
    slots: {positive: "1.text"}
    output: {node: "2", type: video}
"""
GRAPH = {"1": {"class_type": "Speak", "inputs": {"model_name": "VoxCPM2", "text": ""}},
         "2": {"class_type": "SaveVideo", "inputs": {"video": ["1", 0]}}}


def _entries() -> list[dict]:
    return [{"category": FOLDER, "url": REPO + name, "sha256": _sha(body)}
            for name, body in BODIES.items()]


def _package(folder, models=None, manifest=MANIFEST):
    root = folder / "voice"
    root.mkdir(parents=True, exist_ok=True)
    (root / "model.yaml").write_text(manifest, encoding="utf-8")
    (root / "guide.md").write_text("# Voice guide.", encoding="utf-8")
    (root / "speak.json").write_text(json.dumps(GRAPH), encoding="utf-8")
    (root / "comfyforge.json").write_text(json.dumps(
        {"nodes": [], "models": _entries() if models is None else models}), encoding="utf-8")
    return root


@pytest.fixture
def comfy(monkeypatch, tmp_path):
    """The package beside a ComfyUI whose node offers the model's name, installed or not."""
    _package(tmp_path / "packages")
    disk = tmp_path / "comfy" / "models"
    disk.mkdir(parents=True)
    monkeypatch.setenv("ARTHOUSE_MODELS_DIR", str(tmp_path / "packages"))
    monkeypatch.setenv("ARTHOUSE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("ARTHOUSE_COMFYUI_MODELS_DIR", str(disk))
    monkeypatch.setattr(server, "_settings", None)
    monkeypatch.setattr(server, "_packages", None)
    monkeypatch.setattr(jobs, "_jobs", {})
    fake = SimpleNamespace(disk=disk, bodies={REPO + n: b for n, b in BODIES.items()},
                           node=True, separator="/", status=200)

    def answer(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/object_info":
            nodes = {"SaveVideo": {"input": {"required": {}}}}
            if fake.node:
                nodes["Speak"] = {"input": {"required": {
                    "model_name": ["COMBO", {"options": ["VoxCPM2", "VoxCPM1.5"]}]}}}
            return httpx.Response(200, json=nodes)
        if request.url.path == "/api/models/tts" and fake.node:
            found = [p.relative_to(disk / "tts").as_posix().replace("/", fake.separator)
                     for p in disk.rglob("*") if p.suffix in (".safetensors", ".pth")]
            return httpx.Response(fake.status, json=found)
        return httpx.Response(404)

    monkeypatch.setattr(server, "_client", lambda *_: ComfyClient(
        "http://comfy", transport=httpx.MockTransport(answer)))
    pinned, size = install.install_pinned, install.size_of
    monkeypatch.setattr(install, "install_pinned", lambda *a, **kw: pinned(
        *a, transport=_transport(fake.bodies), **kw))
    monkeypatch.setattr(install, "size_of", lambda url: size(
        url, transport=_transport(fake.bodies)))
    return fake


async def _install() -> jobs.Job:
    said = json.loads(await server.install_package("voice", confirm=True))
    assert said["status"] in ("running", "done", "failed"), said
    return _wait("package:voice")


async def _lacks() -> dict:
    return (await server._workflow_states())["voice.speak"]


async def test_the_whole_folder_is_installed_in_its_place(comfy):
    first = json.loads(await server.install_package("voice"))
    assert [(m["folder"], m["file"]) for m in first["models"]] == [(FOLDER, n) for n in BODIES]
    assert (await _install()).status == "done"
    assert {p.name: p.read_bytes() for p in (comfy.disk / FOLDER).iterdir()} == BODIES
    assert json.loads(await server.install_package("voice"))["status"] == "nothing to install"


async def test_the_model_is_there_only_when_all_its_files_are(comfy):
    lacking = {"values": [{"node": "Speak", "input": "model_name", "value": "VoxCPM2"}]}
    assert await _lacks() == lacking
    await _install()
    assert await _lacks() == {}
    for name, body in BODIES.items():
        (comfy.disk / FOLDER / name).unlink()
        assert await _lacks() == lacking
        (comfy.disk / FOLDER / name).write_bytes(body)


@pytest.mark.parametrize("separator", ["/", "\\"])
async def test_on_another_machine_what_comfyui_lists_says_it(comfy, monkeypatch, separator):
    monkeypatch.delenv("ARTHOUSE_COMFYUI_MODELS_DIR")
    monkeypatch.setenv("ARTHOUSE_COMFYUI_URL", "http://pod.example:8188")
    monkeypatch.setattr(server, "_settings", None)
    comfy.separator = separator
    assert "values" in await _lacks()
    (comfy.disk / FOLDER).mkdir(parents=True)
    for name, body in BODIES.items():
        (comfy.disk / FOLDER / name).write_bytes(body)
    assert await _lacks() == {}
    (comfy.disk / FOLDER / "audiovae.pth").unlink()
    assert "values" in await _lacks()
    comfy.status = 500  # no answer is not an absence
    with pytest.raises(ComfyError, match="HTTP 500"):
        await server._object_info()


async def test_it_goes_to_the_first_folder_comfyui_names_for_the_kind(comfy, monkeypatch):
    first, second = comfy.disk.parent / "shared" / "tts", comfy.disk / "tts"
    monkeypatch.delenv("ARTHOUSE_COMFYUI_MODELS_DIR")
    monkeypatch.setattr(server, "_settings", None)
    monkeypatch.setattr(comfy_paths, "discover", lambda *_, **__: comfy_paths.Found(
        models=comfy.disk, custom_nodes=None, folders={"tts": (first, second)}))
    (second / "VoxCPM" / "VoxCPM2").mkdir(parents=True)
    for name, body in BODIES.items():
        (second / "VoxCPM" / "VoxCPM2" / name).write_bytes(body)
    assert "values" in await _lacks()  # the node reads the first only
    assert (await _install()).status == "done"
    assert {p.name for p in (first / "VoxCPM" / "VoxCPM2").iterdir()} == set(BODIES)
    assert await _lacks() == {}
    assert json.loads(await server.install_package("voice"))["status"] == "nothing to install"


async def test_a_run_without_it_points_at_install_package(comfy):
    out = json.loads((await server.run_workflow("voice.speak", {"prompt": "Good morning."}))[0])
    assert out["status"] == "error"
    [problem] = out["problems"]
    assert problem.startswith("The model VoxCPM2 is not installed.")
    assert 'install_package(package="voice")' in problem and "offers" not in problem
    state = json.loads(await server.check_environment())["workflows"]["voice.speak"]
    assert "install_package" in state["to_get_the_missing_files"]


async def test_without_the_node_only_the_node_is_lacking(comfy):
    comfy.node = False
    assert await _lacks() == {"node_types": ["Speak"]}


async def test_a_file_that_fails_leaves_the_folder_without_its_last(comfy):
    whole, comfy.bodies = comfy.bodies, {**comfy.bodies, REPO + "config.json": b'{"architecture": "another"}'}
    job = await _install()
    assert [("failed" in n, n["file"]) for n in job.done] == [(True, name) for name in BODIES]
    assert "sha256 differs" in job.done[0]["failed"]
    assert "another file of the same model failed" in job.done[1]["failed"]
    assert not list((comfy.disk / "tts").rglob("*.*"))
    comfy.bodies = whole
    await _install()
    assert {p.name for p in (comfy.disk / FOLDER).iterdir()} == set(BODIES)


@pytest.mark.parametrize("change, error", [
    (lambda m: m[:0], "lists no files"),
    (lambda m: m[::-1], "its last is not a weight"),
    (lambda m: [{k: v for k, v in m[0].items() if k != "sha256"},
                *m[1:]], "sha256"),
    (lambda m: [{**m[0], "optional": True}, *m[1:]], "optional"),
    (lambda m: [{**m[0], "url": REPO + "tokenization.py"}, *m[1:]], "can be installed"),
])
def test_a_folder_that_could_be_half_or_unpinned_is_refused(tmp_path, change, error):
    with pytest.raises(PackageError, match=error):
        load_package(_package(tmp_path, change(_entries())))


def test_a_folder_needs_the_list_that_says_where_it_comes_from(tmp_path):
    bare = "\n".join(line for line in MANIFEST.splitlines() if "requirements" not in line)
    with pytest.raises(PackageError, match="comfyforge_config"):
        load_package(_package(tmp_path, manifest=bare))
    for folder in ("tts", "../tts/x", "tts/../x", "/tts/x"):
        with pytest.raises(PackageError, match="folder"):
            load_package(_package(tmp_path, manifest=MANIFEST.replace(FOLDER, folder)))


@pytest.mark.parametrize("right, wrong", [
    ("node: Speak", "node: Speek"), ("input: model_name", "input: model"),
    ("name: VoxCPM2", "name: VoxCPM")])
def test_a_name_no_workflow_uses_is_refused(tmp_path, right, wrong):
    with pytest.raises(PackageError, match="no workflow has"):
        load_package(_package(tmp_path, manifest=MANIFEST.replace(right, wrong)))


@pytest.mark.parametrize("name", ["model.pth", "config.json"])
def test_these_files_are_never_taken_from_a_link(name):
    with pytest.raises(install.InstallError, match="only .safetensors"):
        install.sanitize_name(name)


def test_code_beside_the_weights_is_never_installed(tmp_path):
    with pytest.raises(install.InstallError, match="can be installed"):
        install.install_pinned(REPO + "tokenization.py", tmp_path, name="tokenization.py",
                               sha256="0" * 64)
