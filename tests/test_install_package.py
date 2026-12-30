"""install_package and install_node: described first, run in the background once the
person agreed, and never past what the disk or the rules allow."""
from __future__ import annotations

import json
import subprocess
import threading
import time
from pathlib import Path

import httpx
import pytest

from arthouse import install, jobs, nodes, server
from tests.conftest import MODELS_DIR
from tests.test_install import FakeHost, _safetensors
from tests.test_install_pinned import CIVITAI, HF, PT, _sha, _transport, _zip

pytestmark = pytest.mark.anyio


@pytest.fixture
def comfy(monkeypatch, tmp_path):
    """arthouse beside a ComfyUI folder (models and custom_nodes), and a fake ComfyUI."""
    root = tmp_path / "comfy"
    (root / "models").mkdir(parents=True)
    (root / "custom_nodes").mkdir()
    monkeypatch.setenv("ARTHOUSE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("ARTHOUSE_COMFYUI_MODELS_DIR", str(root / "models"))
    monkeypatch.setattr(server, "_settings", None)
    monkeypatch.setattr(server, "_packages", None)
    monkeypatch.setattr(jobs, "_jobs", {})

    class Client:
        async def system_stats(self):
            return {"system": {"argv": ["main.py"]}}

        async def node_types(self):
            return set()

        async def model_files(self, folder):
            return []

    monkeypatch.setattr(server, "_client", lambda: Client())
    monkeypatch.setattr(nodes, "interpreter", lambda argv, root: Path("/usr/bin/python3"))
    return root


def _host(monkeypatch, body: bytes) -> FakeHost:
    host = FakeHost(body)
    transport = httpx.MockTransport(host)
    real_install, real_size = install.install, install.size_of
    monkeypatch.setattr(install, "install",
                        lambda *a, **kw: real_install(*a, transport=transport, **kw))
    monkeypatch.setattr(install, "size_of", lambda url: real_size(url, transport=transport))
    return host


def _wait(key: str) -> jobs.Job:
    deadline = time.monotonic() + 20
    while jobs.get(key).status == "running":
        assert time.monotonic() < deadline, "the job did not end"
        time.sleep(0.02)
    return jobs.get(key)


class FakeGit:
    """Stands in for git and pip: a clone makes the folder, with what `files` names."""

    def __init__(self, files=("__init__.py",), pip=0):
        self.files, self.pip, self.calls = files, pip, []

    def __call__(self, cmd, **kw):
        self.calls.append(cmd)
        if cmd[0] == "git" and cmd[1] == "clone":
            repo = Path(cmd[-1])
            for name in self.files:
                (repo / name).parent.mkdir(parents=True, exist_ok=True)
                (repo / name).write_text("x")
        return subprocess.CompletedProcess(cmd, self.pip if "pip" in cmd else 0, "", "boom")


def _git(monkeypatch, fake: FakeGit) -> FakeGit:
    real = nodes.install
    monkeypatch.setattr(nodes, "install", lambda *a, **kw: real(*a, run=fake, **kw))
    monkeypatch.setattr(nodes, "restart", lambda url, headers, command: "restarting")
    monkeypatch.setattr(nodes, "wait_restarted", lambda url, headers: "restarted")
    return fake


async def test_a_package_is_described_before_anything_is_downloaded(comfy, monkeypatch):
    host = _host(monkeypatch, _safetensors(4096))
    report = json.loads(await server.install_package("video"))
    assert report["status"] == "not started"
    assert [m["folder"] for m in report["models"]] and report["custom_nodes"] == []
    assert report["download_mb"] == 0 and "confirm=true" in report["next"]
    assert not any((comfy / "models").iterdir())
    assert all(r.headers.get("range") == "bytes=0-0" for r in host.requests)


async def test_a_confirmed_package_lands_in_the_folders_of_its_list(comfy, monkeypatch):
    _host(monkeypatch, _safetensors(4096))
    listed = json.loads((MODELS_DIR / "video" / "comfyforge.json").read_text())["models"]
    report = json.loads(await server.install_package("video", confirm=True))
    assert report["status"] == "running"
    job = _wait("package:video")
    assert job.status == "done", job.done
    for model in listed:
        assert (comfy / "models" / model["category"] / model["url"].rsplit("/", 1)[-1]).is_file()
    again = json.loads(await server.install_package("video", confirm=True))
    assert again["status"] == "nothing to install"
    assert json.loads(await server.check_environment())["installing"][0]["status"] == "done"


async def test_a_package_gets_only_what_the_variant_in_use_lacks(comfy, monkeypatch):
    """A Krea 2 on its smaller file, from before the upscale model joined the list."""
    _host(monkeypatch, _safetensors(4096))
    listed = json.loads((MODELS_DIR / "krea2" / "comfyforge.turbo_nvfp4.json").read_text())
    for model in listed["models"]:
        if model["category"] != "upscale_models":
            path = comfy / "models" / model["category"] / model["url"].rsplit("/", 1)[-1]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"x")

    async def model_files(self, folder):
        return [p.name for p in (comfy / "models" / folder).glob("*")]
    monkeypatch.setattr(type(server._client()), "model_files", model_files, raising=False)
    monkeypatch.setattr(server, "_packages",
                        {"krea2": server.load_package(MODELS_DIR / "krea2")})
    report = json.loads(await server.install_package("krea2"))
    assert [m["file"] for m in report["models"]] == ["2xNomosUni_esrgan_multijpg.safetensors"]


async def test_a_package_too_large_for_the_disk_is_refused(comfy, monkeypatch):
    _host(monkeypatch, _safetensors(4096))
    monkeypatch.setattr(server.shutil, "disk_usage",
                        lambda path: type("U", (), {"free": 1 << 20})())
    report = json.loads(await server.install_package("video", confirm=True))
    assert report["status"] == "refused" and "room" in report["error"]
    assert jobs.get("package:video") is None


async def test_an_unknown_package_names_the_ones_there_are(comfy):
    assert "wan22" in await server.install_package("nope")


def test_every_shipped_file_keeps_its_name_when_installed():
    configs = [*MODELS_DIR.glob("*/comfyforge*.json"), *MODELS_DIR.glob("addons/*.json")]
    for config in configs:
        for model in json.loads(config.read_text())["models"]:
            raw = (model.get("extract") or model.get("filename")
                   or model["url"].split("?")[0].rsplit("/", 1)[-1])
            if "sha256" in model:
                install.check_sha256(model["sha256"])
                assert install.sanitize_name(raw, install.PINNED_EXTENSIONS) == raw, raw
            else:
                assert install.sanitize_name(raw) == raw, (config.parent.name, raw)
            install.check_url(model["url"])


async def test_a_node_is_placed_only_after_the_person_agreed(comfy, monkeypatch):
    fake = _git(monkeypatch, FakeGit(files=("__init__.py", "requirements.txt")))
    url = "https://github.com/someone/ComfyUI-Thing"
    first = json.loads(await server.install_node(url, ref="abc123"))
    assert first["status"] == "not started" and first["custom_nodes"][0]["url"] == url
    assert "yourself" in first["restart"] and not fake.calls
    json.loads(await server.install_node(url, ref="abc123", confirm=True))
    job = _wait("node:ComfyUI-Thing")
    assert job.status == "done", job.done
    assert (comfy / "custom_nodes" / "ComfyUI-Thing" / "__init__.py").is_file()
    assert ["git", "-C"] == fake.calls[1][:2] and fake.calls[1][-1] == "abc123"
    assert fake.calls[2][:4] == ["/usr/bin/python3", "-m", "pip", "install"]
    assert {"custom_node": "ComfyUI-Thing", "requirements": "installed"} in job.done
    assert {"comfyui": "restarted"} in job.done
    assert not list(comfy.glob(".arthouse-node-*"))
    assert json.loads(await server.install_node(url))["status"] == "nothing to install"


async def test_only_a_subfolder_of_a_repository_can_be_the_node(comfy, monkeypatch):
    _git(monkeypatch, FakeGit(files=("comfyui/snap/__init__.py", "weights.bin")))
    await server.install_node("https://huggingface.co/someone/snapref", subdir="comfyui/snap",
                              confirm=True)
    assert _wait("node:snapref").status == "done"
    assert sorted(p.name for p in (comfy / "custom_nodes" / "snapref").iterdir()) == ["__init__.py"]


async def test_requirements_that_fail_are_said_and_the_node_stays(comfy, monkeypatch):
    _git(monkeypatch, FakeGit(files=("requirements.txt",), pip=1))
    await server.install_node("https://github.com/someone/thing", confirm=True)
    job = _wait("node:thing")
    assert "pip failed: boom" in job.done[0]["requirements"]
    assert (comfy / "custom_nodes" / "thing").is_dir()


@pytest.mark.parametrize("url", [
    "http://github.com/a/b", "https://user:pw@github.com/a/b", "git@github.com:a/b.git",
    "https://github.com/a/b?x=1", "https://github.com/a/..",
])
async def test_a_link_that_is_not_a_plain_https_repository_is_refused(comfy, url):
    assert json.loads(await server.install_node(url, confirm=True))["status"] == "refused"


# --- ComfyUI's models folder without its custom_nodes (arthouse in a container) -----------

KJ = "https://github.com/kijai/ComfyUI-KJNodes"


@pytest.fixture
def only_models(comfy, monkeypatch):
    """`comfy` without its custom_nodes folder, and what its ComfyUI says it loaded."""
    (comfy / "custom_nodes").rmdir()
    info: dict[str, dict] = {}

    async def object_info(client=None):
        return info
    monkeypatch.setattr(server, "_object_info", object_info)
    return info


async def test_the_files_go_in_and_the_missing_nodes_are_named(only_models, comfy, monkeypatch):
    _host(monkeypatch, _safetensors(4096))
    fake = _git(monkeypatch, FakeGit())
    report = json.loads(await server.install_package("wan22"))
    assert report["status"] == "not started" and report["models"]
    assert report["custom_nodes"] == [] and "restart" not in report
    assert [n["url"] for n in report["custom_nodes_to_add"]] == [KJ]
    assert report["custom_nodes_to_add"][0]["ref"] and "themselves" in report["custom_nodes_note"]
    report = json.loads(await server.install_package("wan22", confirm=True))
    assert report["status"] == "running" and report["custom_nodes_to_add"]
    job = _wait("package:wan22")
    assert job.status == "done" and not fake.calls
    # Only the node is left: said the same way, and no job starts.
    monkeypatch.setattr(jobs, "_jobs", {})
    report = json.loads(await server.install_package("wan22", confirm=True))
    assert report["status"] == "custom nodes missing" and not jobs._jobs
    assert [n["url"] for n in report["custom_nodes_to_add"]] == [KJ] and "restart" not in report


async def test_nodes_are_named_when_only_an_optional_file_is_left(only_models, comfy, monkeypatch):
    async def refused(*a, **kw):
        return {"status": "no key"}
    monkeypatch.setattr(server, "_ask_key", refused)

    def size_of(url):
        raise install.InstallError("the host refused it")
    monkeypatch.setattr(install, "size_of", size_of)
    for model in server._addons()["areas"]["models"]:
        if not model.get("optional"):
            path = comfy / "models" / model["category"] / model["url"].rsplit("/", 1)[-1]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"x")
    report = json.loads(await server.install_package("areas", confirm=True))
    assert report["skipped"] and len(report["custom_nodes_to_add"]) == 2


async def test_nodes_are_not_called_missing_when_comfyui_is_down(only_models, monkeypatch):
    async def down(client=None):
        raise server.ComfyError("down")
    monkeypatch.setattr(server, "_object_info", down)
    _host(monkeypatch, _safetensors(4096))
    note = json.loads(await server.install_package("wan22"))["custom_nodes_note"]
    assert "did not answer" in note and "missing" not in note


async def test_install_node_says_why_it_cannot(only_models):
    report = json.loads(await server.install_node(KJ, confirm=True))
    assert report["status"] == "refused" and "custom_nodes" in report["custom_nodes"][0]["cannot"]


@pytest.mark.parametrize("loaded", ["by its node types", "by its folder"])
async def test_a_node_comfyui_loaded_is_not_missing(only_models, comfy, monkeypatch, loaded):
    _host(monkeypatch, _safetensors(4096))
    if loaded == "by its folder":  # the registry writes it in lower case
        only_models["SetNode"] = {"python_module": "custom_nodes.comfyui-kjnodes"}
    else:
        only_models.update({name: {} for name in server.packages()["wan22"].custom_nodes[KJ]})
    report = json.loads(await server.install_package("wan22"))
    assert report["status"] == "not started" and "custom_nodes_to_add" not in report


async def test_a_comfyui_that_does_not_answer_has_no_known_nodes(only_models, monkeypatch):
    async def down(client=None):
        raise server.ComfyError("down")
    monkeypatch.setattr(server, "_object_info", down)
    lacking = await server._missing_nodes({"nodes": [{"url": KJ}]})
    assert [n["url"] for n in lacking] == [KJ] and "did not answer" in lacking[0]["unsure"]


async def test_a_ref_or_subdir_that_could_be_an_option_is_refused(comfy, monkeypatch):
    fake = _git(monkeypatch, FakeGit())
    for extra in ({"ref": "--upload-pack=x"}, {"subdir": "../.."}):
        await server.install_node("https://github.com/a/b", confirm=True, **extra)
        job = _wait("node:b")
        assert job.status == "failed" and "failed" in job.done[0]
    assert not fake.calls and not (comfy / "custom_nodes" / "b").exists()


async def test_without_a_shared_disk_the_tools_say_why(monkeypatch, tmp_path):
    monkeypatch.delenv("ARTHOUSE_COMFYUI_MODELS_DIR", raising=False)
    monkeypatch.setattr(server, "_settings", None)
    for answer in (await server.install_package("video"),
                   await server.install_node("https://github.com/a/b")):
        assert "cannot install" in answer and "Do not download" in answer
        assert "ARTHOUSE_COMFYUI_MODELS_DIR" in answer  # ComfyUI is on this computer
    monkeypatch.setenv("ARTHOUSE_COMFYUI_URL", "https://pod.example")
    monkeypatch.setattr(server, "_settings", None)
    answer = await server.install_package("video")
    # An address does not say which: a cloud pod, or this computer seen from a container.
    assert "If that ComfyUI is on another machine" in answer and "Do not download" in answer
    assert "in a container" in answer and "ARTHOUSE_COMFYUI_MODELS_DIR" in answer


def test_the_python_that_runs_comfyui_is_read_from_its_process(tmp_path):
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    (venv / "bin" / "python").write_text("")
    for pid, line, env in (("11", b"bash\0-c\0x\0", b""),
                           ("12", b"python3\0main.py\0--listen\0", b"VIRTUAL_ENV=" + str(venv).encode() + b"\0")):
        (tmp_path / "proc" / pid).mkdir(parents=True)
        (tmp_path / "proc" / pid / "cmdline").write_bytes(line)
        (tmp_path / "proc" / pid / "environ").write_bytes(env)
    found = nodes.interpreter(["main.py", "--listen"], tmp_path / "comfy", proc=tmp_path / "proc")
    assert found == venv / "bin" / "python"
    assert nodes.interpreter(["other.py"], tmp_path / "comfy", proc=tmp_path / "proc") is None


def test_comfyui_is_not_restarted_while_it_works(tmp_path):
    state = {"busy": 2, "ran": 0}

    def comfy(request):
        if request.url.path == "/api/queue":
            state["busy"] -= 1
            return httpx.Response(200, json={"queue_running": [1] * max(state["busy"], 0),
                                             "queue_pending": []})
        return httpx.Response(404)

    def run(cmd, **kw):
        assert state["busy"] <= 0
        state["ran"] += 1
        return subprocess.CompletedProcess(cmd, 0, "", "")

    said = nodes.restart("http://c", {}, "comfy-restart now", run=run, sleep=lambda s: None,
                         transport=httpx.MockTransport(comfy))
    assert said == "restarting" and state["ran"] == 1
    state["busy"] = 10**6
    said = nodes.restart("http://c", {}, "comfy-restart", run=run, sleep=lambda s: None,
                         wait=0, transport=httpx.MockTransport(comfy))
    assert said.startswith("not restarted") and state["ran"] == 1


def test_without_a_command_comfyui_manager_restarts_it_when_there():
    asked = []

    def comfy(request):
        asked.append((request.method, request.url.path))
        if request.url.path == "/api/queue":
            return httpx.Response(200, json={"queue_running": [], "queue_pending": []})
        if request.url.path in ("/api/manager/version", "/api/manager/reboot"):
            return httpx.Response(200, text="V3")
        return httpx.Response(404)

    assert nodes.restart("http://c", {}, "", transport=httpx.MockTransport(comfy)) == "restarting"
    assert ("POST", "/api/manager/reboot") in asked
    none = httpx.MockTransport(lambda r: httpx.Response(404))
    assert "yourself" in nodes.restart("http://c", {}, "", transport=none)


async def test_the_guide_names_what_could_be_installed(comfy, monkeypatch):
    lines = "\n".join(await server._video_lines())
    assert "`install_package` adds one" in lines and "- `wan22`:" in lines
    monkeypatch.delenv("ARTHOUSE_COMFYUI_MODELS_DIR")
    monkeypatch.setattr(server, "_settings", None)
    assert await server._video_lines() == []


RIFE = "rife_v4.26.safetensors"
RIFE_URL = ("https://huggingface.co/Comfy-Org/Frame-Interpolation/resolve/main/"
            "frame_interpolation/rife_v4.26.safetensors")
NO_RIFE = {"values": [{"node": "FrameInterpolationModelLoader", "input": "model_name",
                       "value": RIFE}]}


async def test_a_file_a_workflow_lacks_points_at_install_package_not_at_its_link(comfy):
    pkg, _ = server._workflows()["video.interpolate"]
    [line] = server._lacking_lines(pkg, "video.interpolate", NO_RIFE)
    assert 'install_package(package="video")' in line and "install_file" in line
    assert "https://" not in line
    assert server._lacks_package_files(pkg, NO_RIFE)
    assert not server._lacks_package_files(pkg, {"node_types": ["RIFE"]})


async def test_while_the_package_installs_a_run_is_told_to_wait_for_it(comfy):
    release = threading.Event()
    jobs.start("package:video", "package video", lambda job: release.wait(10))
    try:
        pkg, _ = server._workflows()["video.interpolate"]
        [line] = server._lacking_lines(pkg, "video.interpolate", NO_RIFE)
        assert "being installed now" in line and "check_environment(wait_seconds=" in line
    finally:
        release.set()
    _wait("package:video")


async def test_without_a_shared_disk_the_person_is_told_which_package(comfy, monkeypatch):
    monkeypatch.delenv("ARTHOUSE_COMFYUI_MODELS_DIR")
    monkeypatch.setattr(server, "_settings", None)
    pkg, _ = server._workflows()["video.interpolate"]
    [line] = server._lacking_lines(pkg, "video.interpolate", NO_RIFE)
    assert "package `video`" in line and "cannot install" in line
    assert "install_package(" not in line


async def test_install_file_refuses_a_package_file_meant_for_another_folder(comfy, monkeypatch):
    host = _host(monkeypatch, _safetensors(4096))
    assert server._package_file(RIFE_URL) == ("video", "frame_interpolation")
    for spelling in (RIFE_URL + "?download=true", RIFE_URL.replace("/resolve/", "/blob/"),
                     RIFE_URL.replace("https://huggingface.co", "https://www.HuggingFace.co")):
        assert server._package_file(spelling) == ("video", "frame_interpolation"), spelling
    assert server._package_file(
        "https://huggingface.co/someone/else/resolve/main/x.safetensors") is None
    report = json.loads(await server.install_file(RIFE_URL, kind="lora", package="wan22"))
    assert report["status"] == "refused" and report["install_package"] == "video"
    assert not host.requests and not any((comfy / "models").iterdir())


async def test_a_lora_a_package_lists_is_not_refused_as_a_lora(comfy):
    lora = next(m for m in json.loads((MODELS_DIR / "wan22" / "comfyforge.json").read_text())
                ["models"] if m["category"] == "loras")
    assert server._package_file(lora["url"]) == ("wan22", "loras")
    assert server.packages()["wan22"].library["lora"].folder == "loras"


async def test_a_variant_file_is_known_too(comfy):
    variant = json.loads((MODELS_DIR / "krea2" / "comfyforge.turbo_nvfp4.json").read_text())
    url = next(m["url"] for m in variant["models"] if "nvfp4" in m["url"])
    assert server._package_file(url)[0] == "krea2"


async def test_a_file_two_packages_share_names_the_one_in_use(comfy):
    shared = {m["url"] for m in json.loads((MODELS_DIR / "anima" / "comfyforge.json").read_text())["models"]}
    shared &= {m["url"] for m in json.loads((MODELS_DIR / "krea2" / "comfyforge.json").read_text())["models"]}
    url = sorted(shared)[0]
    assert server._package_file(url, prefer="krea2")[0] == "krea2"
    assert server._package_file(url, prefer="anima")[0] == "anima"


async def test_while_installing_the_refusal_does_not_offer_the_install_again(comfy):
    release = threading.Event()
    jobs.start("package:video", "package video", lambda job: release.wait(10))
    try:
        pkg, _ = server._workflows()["video.interpolate"]
        assert "being installed now" in server._package_remedy(pkg)
    finally:
        release.set()
    _wait("package:video")


async def test_the_areas_add_on_installs_every_detector_at_once(comfy, monkeypatch):
    sam, archive = _safetensors(4096), _zip("nsfw.pt", PT)
    sam_url = "https://huggingface.co/Comfy-Org/sam3.1/resolve/main/checkpoints/sam.safetensors"
    addon = {"license": "GPL here", "nodes": [{"url": "https://github.com/x/ComfyUI-Pack",
                                               "ref": "abc"}],
             "models": [
                 {"category": "checkpoints", "url": sam_url},
                 {"category": "ultralytics/bbox", "url": HF, "sha256": _sha(PT)},
                 {"category": "ultralytics/segm", "url": CIVITAI, "sha256": _sha(archive),
                  "extract": "nsfw.pt", "extract_sha256": _sha(PT)}]}
    monkeypatch.setattr(server, "_addons", lambda: {"areas": addon})
    transport = _transport({sam_url: sam, HF: PT, CIVITAI: archive})
    real_install, real_pinned, real_size = install.install, install.install_pinned, install.size_of
    monkeypatch.setattr(install, "install",
                        lambda *a, **kw: real_install(*a, transport=transport, **kw))
    monkeypatch.setattr(install, "install_pinned",
                        lambda *a, **kw: real_pinned(*a, transport=transport, **kw))
    monkeypatch.setattr(install, "size_of", lambda url: real_size(url, transport=transport))
    _git(monkeypatch, FakeGit())

    first = json.loads(await server.install_package("areas"))
    assert first["status"] == "not started" and first["license"] == "GPL here"
    assert [m["file"] for m in first["models"]] == ["sam.safetensors", "face.pt", "nsfw.pt"]
    json.loads(await server.install_package("areas", confirm=True))
    job = _wait("addon:areas")
    assert job.status == "done", job.done
    models = comfy / "models"
    assert (models / "checkpoints" / "sam.safetensors").read_bytes() == sam
    assert (models / "ultralytics" / "bbox" / "face.pt").read_bytes() == PT
    assert (models / "ultralytics" / "segm" / "nsfw.pt").read_bytes() == PT
    assert (comfy / "custom_nodes" / "ComfyUI-Pack").is_dir()
    assert json.loads(await server.install_package("areas"))["status"] == "nothing to install"


async def test_a_zip_entry_without_its_sha256_is_refused(comfy, monkeypatch):
    addon = {"models": [{"category": "ultralytics/segm", "url": CIVITAI, "extract": "x.pt"}]}
    monkeypatch.setattr(server, "_addons", lambda: {"areas": addon})
    report = json.loads(await server.install_package("areas"))
    assert report["status"] == "refused" and "sha256" in report["models"][0]["cannot"]
    assert jobs.get("addon:areas") is None


@pytest.mark.parametrize("folder", ["ultralytics/..", "a/b/..", "a//b", "/abs", "..", "x/"])
async def test_a_listed_folder_outside_the_models_folder_is_refused(comfy, monkeypatch, folder):
    addon = {"models": [{"category": folder, "url": HF, "sha256": _sha(PT)}]}
    monkeypatch.setattr(server, "_addons", lambda: {"areas": addon})
    report = json.loads(await server.install_package("areas"))
    assert report["status"] == "refused" and "not a model folder" in report["models"][0]["cannot"]


async def test_an_optional_file_that_cannot_be_had_is_skipped(comfy, monkeypatch):
    _host(monkeypatch, _safetensors(4096))
    config = {"models": [
        {"category": "loras", "url": "https://huggingface.co/a/b/resolve/main/x.safetensors"},
        {"category": "ultralytics/bbox", "url": HF, "optional": True}]}  # a .pt without sha
    monkeypatch.setattr(server, "_package_config", lambda pkg: config)
    report = json.loads(await server.install_package("video"))
    assert report["status"] == "not started"
    assert [m["file"] for m in report["models"]] == ["x.safetensors"]
    assert report["skipped"][0]["file"] == "face.pt"


async def test_an_image_package_that_brings_the_detectors_says_their_license(comfy, monkeypatch):
    _host(monkeypatch, _safetensors(4096))
    _git(monkeypatch, FakeGit())
    report = json.loads(await server.install_package("anima"))
    assert "GPL" in report.get("license", "")
    assert "ComfyUI-Impact-Pack" in json.dumps(report["custom_nodes"])


async def test_the_areas_report_offers_the_add_on_where_it_can_install(comfy):
    report = server._area_report({})
    assert 'install_package(package="areas")' in report["to_install"]
    old = server._area_report({"CheckpointLoaderSimple": {}})
    assert "update" in old["update_comfyui"]


async def test_install_file_never_takes_a_pt(comfy):
    for url in (HF, HF.replace("face.pt", "face.zip")):
        told = await server.install_file(url, kind="lora", package="anima")
        assert "only .safetensors" in told, told
    assert not list((comfy / "models").rglob("*.pt"))


def test_the_nsfw_detector_never_holds_back_the_other_detectors():
    addon = json.loads((MODELS_DIR / "addons" / "areas.json").read_text())
    zipped = [m for m in addon["models"] if "extract" in m]
    assert zipped and all(m.get("optional") is True for m in zipped)


async def test_only_skipped_files_left_is_nothing_to_install(comfy, monkeypatch):
    config = {"models": [{"category": "ultralytics/bbox", "url": HF, "optional": True}]}
    monkeypatch.setattr(server, "_package_config", lambda pkg: config)
    report = json.loads(await server.install_package("video", confirm=True))
    assert report["status"] == "nothing to install" and report["skipped"][0]["file"] == "face.pt"
    assert jobs.get("package:video") is None


async def test_a_listed_file_with_its_sha256_has_no_size_limit(comfy, monkeypatch):
    big = _safetensors(4096)
    url = "https://huggingface.co/MiniMax/h3/resolve/main/model.safetensors"
    addon = {"models": [{"category": "diffusion_models", "url": url, "sha256": _sha(big)}]}
    monkeypatch.setattr(server, "_addons", lambda: {"areas": addon})
    transport = _transport({url: big})
    real_pinned, real_size = install.install_pinned, install.size_of
    # A small default limit, as MAX_PINNED is for a file bigger than 4 GB: the package's
    # list must lift it.
    monkeypatch.setattr(install, "install_pinned",
                        lambda *a, **kw: real_pinned(*a, transport=transport,
                                                     **{"max_bytes": 100, **kw}))
    monkeypatch.setattr(install, "size_of", lambda url: real_size(url, transport=transport))
    json.loads(await server.install_package("areas", confirm=True))
    job = _wait("addon:areas")
    assert job.status == "done", job.done
    assert (comfy / "models" / "diffusion_models" / "model.safetensors").read_bytes() == big


# ----- following an install to its end -----------------------------------------------------

async def test_the_wait_ends_with_the_install_and_says_to_go_on(comfy):
    release = threading.Event()
    jobs.start("package:video", "package video", lambda job: release.wait(10))
    threading.Timer(0.3, release.set).start()
    report = json.loads(await server.check_environment(wait_seconds=30))
    assert report["installing"][0]["status"] == "done" and "ready" in report
    assert "Installed: package video" in report["installs_next"]
    assert "without asking" in report["installs_next"]
    assert "again now" not in report["installs_next"]


async def test_an_install_still_going_gets_a_short_answer(comfy):
    release = threading.Event()
    jobs.start("package:video", "package video", lambda job: release.wait(10))
    try:
        report = json.loads(await server.check_environment(wait_seconds=1))
        assert set(report) == {"installing", "comfyui", "installs_next"} and report["comfyui"] == "ok"
        assert report["installing"][0]["status"] == "running"
        assert "again now" in report["installs_next"]
        # Without a wait, the whole report, as before.
        assert "ready" in json.loads(await server.check_environment())
    finally:
        release.set()
    _wait("package:video")


async def test_a_failed_install_is_told_and_not_started_again(comfy):
    release = threading.Event()

    def work(job):
        release.wait(10)
        job.note(file="x.safetensors", failed="HTTP 404")
    jobs.start("package:video", "package video", work)
    threading.Timer(0.3, release.set).start()
    said = json.loads(await server.check_environment(wait_seconds=30))["installs_next"]
    assert "Failed: package video" in said and "Installed" not in said


async def test_an_install_that_ended_between_two_calls_is_told_once(comfy):
    jobs.start("package:video", "package video", lambda job: None)
    jobs.start("package:wan22", "package wan22", lambda job: job.note(failed="HTTP 404"))
    _wait("package:video")
    _wait("package:wan22")
    said = json.loads(await server.check_environment(wait_seconds=30))["installs_next"]
    assert "Installed: package video" in said and "Failed: package wan22" in said
    assert "installs_next" not in json.loads(await server.check_environment(wait_seconds=30))


async def test_a_comfyui_not_restarted_is_said_before_going_on(comfy):
    jobs.start("node:x", "custom node x", lambda job: job.note(comfyui="not restarted: busy"))
    _wait("node:x")
    said = json.loads(await server.check_environment())["installs_next"]
    assert "ComfyUI was not restarted" in said


async def test_other_jobs_do_not_hold_the_wait(comfy):
    release = threading.Event()
    jobs.start("scene:1", "a scene", lambda job: release.wait(10))
    try:
        began = time.monotonic()
        report = json.loads(await server.check_environment(wait_seconds=30))
        assert time.monotonic() - began < 5
        assert "installs_next" not in report
    finally:
        release.set()
    _wait("scene:1")


async def test_the_wait_never_passes_what_one_call_may_take(comfy, monkeypatch):
    monkeypatch.setenv("ARTHOUSE_RENDER_WAIT", "1")
    monkeypatch.setattr(server, "_settings", None)
    release = threading.Event()
    jobs.start("package:video", "package video", lambda job: release.wait(10))
    try:
        began = time.monotonic()
        report = json.loads(await server.check_environment(wait_seconds=90))
        assert time.monotonic() - began < 5
        assert "wait_seconds=1)" in report["installs_next"]
    finally:
        release.set()
    _wait("package:video")


async def test_packages_in_line_are_waited_for_only_when_comfyui_answers(comfy, monkeypatch):
    monkeypatch.setattr(server.preinstall, "waiting", lambda: ["video"])
    assert await server._wait_installs(time.monotonic() - 1) is False

    async def down(self):
        raise server.ComfyUnreachable("down")
    monkeypatch.setattr(type(server._client()), "system_stats", down)
    assert await server._wait_installs(time.monotonic() + 30) is True


async def test_the_wait_says_what_is_being_installed(comfy):
    release, said = threading.Event(), []

    def work(job):
        job.step("downloading a.safetensors (10 MB)")
        release.wait(10)

    async def send(line):
        said.append(line)
        release.set()
    jobs.start("package:video", "package video", work)
    token = server.progress.reporter.set(send)
    try:
        assert await server._wait_installs(time.monotonic() + 30) is True
    finally:
        server.progress.reporter.reset(token)
    assert said == ["Downloading a.safetensors (10 MB)"]


@pytest.mark.parametrize("answers, said", [
    ([200, 200, 502, None, 200], "restarted"),
    ([200, "slow", 200, 200, 200], "restarted, or never stopped"),
    ([None] * 9, "not restarted: ComfyUI did not come back"),
])
def test_a_restart_is_over_when_comfyui_went_away_and_came_back(monkeypatch, answers, said):
    clock, left = [0.0], list(answers)
    monkeypatch.setattr(nodes, "GONE_WAIT", 3.0)
    monkeypatch.setattr(nodes, "BACK_WAIT", 4.0)
    monkeypatch.setattr(nodes.time, "monotonic", lambda: clock[0])

    def comfyui(request):
        assert request.url.path == "/api/system_stats"
        status = left.pop(0)
        if status is None:
            raise httpx.ConnectError("gone")
        if status == "slow":
            raise httpx.ReadTimeout("busy")
        return httpx.Response(status, json={})

    def sleep(seconds):
        clock[0] += seconds
    assert nodes.wait_restarted("http://c", {}, transport=httpx.MockTransport(comfyui),
                                sleep=sleep).startswith(said)
