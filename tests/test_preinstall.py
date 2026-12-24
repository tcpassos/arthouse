"""ARTHOUSE_PACKAGES: the model files of the packages it names, downloaded at start."""
from __future__ import annotations

import asyncio
import json
import os
import time

import pytest

from arthouse import choices, http, install, jobs, preinstall, server, wanted
from arthouse.render.client import ComfyError
from arthouse.wanted import Own, Wanted
from tests.conftest import MODELS_DIR
from tests.test_install import _safetensors
from tests.test_install_package import FakeGit, _git, _host, comfy  # noqa: F401

pytestmark = pytest.mark.anyio


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    monkeypatch.setattr(preinstall, "ASK_AGAIN", 0.01)
    monkeypatch.setattr(preinstall, "LOOK_AGAIN", 0.01)
    monkeypatch.setattr(preinstall, "_waiting", [])


def _files(comfy, name="video", listed="comfyforge.json"):  # noqa: F811
    models = json.loads((MODELS_DIR / name / listed).read_text(encoding="utf-8"))["models"]
    return [comfy / "models" / m["category"] / m["url"].rsplit("/", 1)[-1] for m in models]


async def _installing() -> dict[str, dict]:
    report = json.loads(await server.check_environment())
    return {job["what"]: job for job in report.get("installing", [])}


def test_the_setting_is_a_list_of_names(monkeypatch):
    monkeypatch.setenv("ARTHOUSE_PACKAGES", " anima, krea2:turbo_nvfp4,,anima ")
    assert server.load_settings().packages == (Wanted("anima"), Wanted("krea2", "turbo_nvfp4"))
    monkeypatch.delenv("ARTHOUSE_PACKAGES")
    assert server.load_settings().packages == ()


async def test_the_named_package_is_installed_and_left_alone_after(comfy, monkeypatch):  # noqa: F811
    host = _host(monkeypatch, _safetensors(4096))
    await preinstall.run(wanted.parse("video"))
    assert jobs.get("package:video").status == "done"
    assert all(path.is_file() for path in _files(comfy))
    host.requests.clear()
    await preinstall.run(wanted.parse("video"))
    assert host.requests == []


async def test_custom_nodes_are_never_installed(comfy, monkeypatch):  # noqa: F811
    _host(monkeypatch, _safetensors(4096))
    git = _git(monkeypatch, FakeGit())
    monkeypatch.setattr(install, "install_pinned", lambda *a, **kw: pytest.fail("not in wan22"))
    await preinstall.run(wanted.parse("wan22"))
    assert jobs.get("package:wan22").status == "done", jobs.get("package:wan22").done
    assert git.calls == [] and not any((comfy / "custom_nodes").iterdir())


async def test_a_variant_is_the_one_named(comfy, monkeypatch):  # noqa: F811
    seen = {}
    monkeypatch.setattr(server, "_measure", _sized)
    monkeypatch.setattr(server, "_install_work", lambda models, wanted, python, root:
                        lambda job: seen.update(files=[m["file"] for m in models], nodes=wanted))
    await preinstall.run(wanted.parse("krea2:turbo_nvfp4"))
    assert any("nvfp4" in f for f in seen["files"]) and seen["nodes"] == []


async def _sized(model):
    model["size_mb"] = 1


async def test_what_cannot_be_installed_says_why_and_the_next_goes_on(comfy, monkeypatch):  # noqa: F811
    _host(monkeypatch, _safetensors(4096))
    await preinstall.run(wanted.parse("nope,krea2:nope,video"))
    said = await _installing()
    assert "no package of that name" in said["package number 1 of ARTHOUSE_PACKAGES"]["done"][0]["failed"]
    assert "no variant" in said["package krea2"]["done"][0]["failed"]
    assert said["package video"]["status"] == "done"


async def test_a_file_that_needs_a_key_is_told_and_nobody_is_asked(comfy, monkeypatch):  # noqa: F811
    async def refused(model):
        model["cannot"] = "accept its terms"

    async def ask(*a, **kw):
        pytest.fail("no one is there to answer")
    monkeypatch.setattr(server, "_measure", refused)
    monkeypatch.setattr(server, "_ask_key", ask)
    await preinstall.run(wanted.parse("ltx25"))
    assert "accept its terms" in (await _installing())["package ltx25"]["done"][0]["failed"]


async def test_no_room_on_the_disk(comfy, monkeypatch):  # noqa: F811
    monkeypatch.setattr(server, "_measure", _sized)
    monkeypatch.setattr(preinstall.shutil, "disk_usage",
                        lambda path: type("U", (), {"free": 1 << 20})())
    await preinstall.run(wanted.parse("video"))
    assert "room" in jobs.get("package:video").done[0]["failed"]
    assert not any((comfy / "models").iterdir())


async def test_without_comfyuis_disk_it_says_so(comfy, monkeypatch):  # noqa: F811
    monkeypatch.delenv("ARTHOUSE_COMFYUI_MODELS_DIR")
    monkeypatch.setenv("ARTHOUSE_COMFYUI_URL", "http://192.168.1.50:8188")
    monkeypatch.setattr(server, "_settings", None)
    await preinstall.run(wanted.parse("video"))
    assert "another machine" in jobs.get("package:video").done[0]["failed"]


async def test_it_waits_for_comfyui_and_shows_what_is_in_line(comfy, monkeypatch):  # noqa: F811
    _host(monkeypatch, _safetensors(4096))
    up = False
    real = type(server._client()).system_stats

    async def stats(self):
        if not up:
            raise ComfyError("off")
        return await real(self)
    monkeypatch.setattr(type(server._client()), "system_stats", stats)
    task = asyncio.create_task(preinstall.run(wanted.parse("video")))
    await asyncio.sleep(0.05)
    assert jobs.get("package:video") is None
    assert server._installing(server.packages()["video"])
    assert (await _installing())["package video"]["status"] == "waiting"
    up = True
    await asyncio.wait_for(task, 20)
    assert jobs.get("package:video").status == "done" and preinstall.reports() == []


async def test_partial_files_left_by_a_stop_are_removed(comfy, monkeypatch):  # noqa: F811
    _host(monkeypatch, _safetensors(4096))
    folder = _files(comfy)[0].parent
    folder.mkdir(parents=True)
    old, new, other = (folder / n for n in (
        ".a.safetensors.0123abcd.part", ".b.safetensors.0123abcd.part", "mine.part"))
    for path in (old, new, other):
        path.write_bytes(b"x")
    for path in (old, other):
        os.utime(path, (time.time() - 7200,) * 2)
    await preinstall.run(wanted.parse("video"))
    assert not old.exists() and new.exists() and other.exists()


async def test_it_runs_beside_the_http_server():
    began, ended = asyncio.Event(), asyncio.Event()

    async def work():
        began.set()
        try:
            await asyncio.sleep(60)
        finally:
            ended.set()
    app = http.build_app(server.mcp, host="127.0.0.1", token="", on_start=work)
    async with app.router.lifespan_context(app):
        await asyncio.wait_for(began.wait(), 5)
    assert ended.is_set()


async def test_partial_files_go_also_when_nothing_is_missing(comfy, monkeypatch):  # noqa: F811
    _host(monkeypatch, _safetensors(4096))
    await preinstall.run(wanted.parse("video"))
    left = _files(comfy)[0].parent / ".a.safetensors.0123abcd.part"
    left.write_bytes(b"x")
    os.utime(left, (time.time() - 7200,) * 2)
    await preinstall.run(wanted.parse("video"))
    assert not left.exists()


async def test_a_failure_is_still_told_the_next_day(comfy, monkeypatch):  # noqa: F811
    await preinstall.run(wanted.parse("nope"))
    job = jobs.get("package:number 1 of ARTHOUSE_PACKAGES")
    deadline = time.monotonic() + 5
    while job.finished is None and time.monotonic() < deadline:
        await asyncio.sleep(0.01)
    job.finished -= 86400
    assert [j["what"] for j in jobs.reports()] == ["package number 1 of ARTHOUSE_PACKAGES"]


async def test_an_address_that_cannot_be_asked_is_told(comfy, monkeypatch):  # noqa: F811
    async def stats(self):
        raise ValueError("bad port")
    monkeypatch.setattr(type(server._client()), "system_stats", stats)
    await preinstall.run(wanted.parse("video,anima"))
    said = {job["what"]: job["done"][0]["failed"] for job in jobs.reports()}
    assert "bad port" in said["package video"] and "bad port" in said["package anima"]


async def test_a_host_out_of_reach_is_asked_again(comfy, monkeypatch):  # noqa: F811
    asked = []

    def size_of(url):
        asked.append(url)
        if len(asked) == 1:
            raise OSError("no network yet")
        return 1 << 20
    monkeypatch.setattr(install, "size_of", size_of)
    monkeypatch.setattr(server, "_install_work", lambda *a: lambda job: job.note(file="x"))
    await preinstall.run(wanted.parse("video"))
    assert jobs.get("package:video").status == "done" and asked[0] == asked[1]


async def test_an_optional_file_left_out_is_told(comfy, monkeypatch):  # noqa: F811
    async def measure(model):
        model["size_mb"] = 1
        if model.get("optional"):
            model["cannot"] = "needs a key"
    monkeypatch.setattr(server, "_measure", measure)
    monkeypatch.setattr(server, "_install_work", lambda models, *a:
                        lambda job: [job.note(file=m["file"]) for m in models])
    await preinstall.run(wanted.parse("video"))
    job = jobs.get("package:video")
    assert job.status == "done" and any(d.get("skipped") == "needs a key" for d in job.done)


async def test_the_variant_named_is_the_one_offered_until_another_is_there(comfy, monkeypatch):  # noqa: F811
    monkeypatch.setenv("ARTHOUSE_PACKAGES", "krea2:turbo_nvfp4")
    monkeypatch.setattr(server, "_settings", None)
    monkeypatch.setattr(server, "_measure", _sized)
    report = json.loads(await server.install_package("krea2"))
    assert any("turbo_nvfp4" in m["file"] for m in report["models"])
    # Also where a file the person chose stands in for the package's own model.
    monkeypatch.setattr(server, "_replaced_files", lambda pkg: {
        ("diffusion_models", "krea2_turbo_nvfp4.safetensors")})
    seen = []
    monkeypatch.setattr(server, "_install_work", lambda models, *a:
                        lambda job: seen.extend(m["file"] for m in models))
    await preinstall.run(wanted.parse("krea2:turbo_nvfp4"))
    assert "krea2_turbo_nvfp4.safetensors" in seen


# --- a file of the person's in place of the package's model ----------------------------

LINK = "https://huggingface.co/me/mine/resolve/main/x.safetensors?token=hush"


def _own(monkeypatch, setting, comfy, more=()):  # noqa: F811
    """The setting in effect, and a ComfyUI that lists what is on its disk."""
    monkeypatch.setenv("ARTHOUSE_PACKAGES", setting)
    monkeypatch.setattr(server, "_settings", None)

    async def listed(self, folder):
        at = comfy / "models" / folder
        return [*more, *(p.relative_to(at).as_posix() for p in at.rglob("*.*")
                         if p.suffix in (".safetensors", ".gguf"))] if at.is_dir() else list(more)
    monkeypatch.setattr(type(server._client()), "model_files", listed)
    monkeypatch.setattr(server, "LISTED_WAIT", 0)
    return server.settings().packages


def _put(comfy, file, folder="diffusion_models"):  # noqa: F811
    path = comfy / "models" / folder / file
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_safetensors(4096))
    return path


def _package_files(monkeypatch, comfy):  # noqa: F811
    """The package's own files arrive without a host: the person's still go through one."""
    monkeypatch.setattr(server, "_measure", _sized)
    monkeypatch.setattr(server, "_install_work", lambda models, *a: lambda job: [
        job.note(file=_put(comfy, m["file"], m["folder"]).name) for m in models])


def _names(comfy, folder="diffusion_models"):  # noqa: F811
    at = comfy / "models" / folder
    return {p.name for p in at.iterdir()} if at.is_dir() else set()


def _chosen(package):
    return choices.read(server.settings().model_state_dir, package)


def test_a_file_of_ones_own_is_read():
    assert wanted.parse(
        "krea2:turbo_nvfp4+model=a%20b%2C1.safetensors@https://civitai.com/api/download/models/1"
        "?fileId=2&x=y@z%2Cw wan22+model_high=sub%5Ch.gguf+model_low=l.gguf") == (
        Wanted("krea2", "turbo_nvfp4", (Own(
            "model", "a_b_1.safetensors",
            "https://civitai.com/api/download/models/1?fileId=2&x=y@z%2Cw"),)),
        Wanted("wan22", "", (Own("model_high", "sub/h.gguf"), Own("model_low", "l.gguf"))))


@pytest.mark.parametrize("text", [
    "anima+model", "anima+=x.safetensors", "anima+model=", "anima+model=../x.safetensors",
    "anima+model=https://civitai.com/x", "anima+model=x.safetensors@http://civitai.com/x",
    "anima+model=C:/x.safetensors", "anima+model=x.exe@https://civitai.com/x",
    "anima+model=a.safetensors+model=b.safetensors", "anima,anima+model=a.safetensors",
    "anima+model=x.safetensors@civitai.com/x?token=hush", "anima@https://civitai.com/x?token=hush",
    "anima,anima+model"])
def test_a_slip_is_told(text):
    assert all(each.wrong and not each.own for each in wanted.parse(text))


@pytest.mark.parametrize("setting", [
    "anima+mdel=x.safetensors", "anima+model=https://civitai.com/x",
    "wan22+model_high=a.safetensors", "anima+model=x.gguf",
    "wan22+model_high=a.safetensors+model_low=A.safetensors",
    "wan22+checkpoint=c.safetensors+model_low=l.safetensors"])
async def test_a_slip_downloads_nothing(comfy, monkeypatch, setting):  # noqa: F811
    asked = _own(monkeypatch, setting, comfy)
    host = _host(monkeypatch, _safetensors(4096))
    await preinstall.run(asked)
    assert host.requests == [] and jobs.get(f"package:{asked[0].name}").status == "failed"


async def test_a_file_by_link_takes_the_place_of_the_model(comfy, monkeypatch, caplog):  # noqa: F811
    asked = _own(monkeypatch, f"anima+model=mine.safetensors@{LINK}", comfy)
    _host(monkeypatch, _safetensors(4096))
    _package_files(monkeypatch, comfy)
    await preinstall.run(asked)
    default = server.packages()["anima"].operation("generate").params["model"].default
    assert "mine.safetensors" in _names(comfy) and default not in _names(comfy)
    assert _names(comfy, "text_encoders") and _names(comfy, "vae")
    assert _chosen("anima") == {"model": "mine.safetensors"}
    assert "hush" not in json.dumps(jobs.reports()) + caplog.text


async def test_a_file_that_is_there_is_used_and_the_chat_decides_after(comfy, monkeypatch):  # noqa: F811
    asked = _own(monkeypatch, "krea2:turbo_nvfp4+model=sub/mine.safetensors", comfy)
    _host(monkeypatch, _safetensors(4096))
    _package_files(monkeypatch, comfy)
    _put(comfy, "sub/mine.safetensors")
    _put(comfy, "other.safetensors")
    await preinstall.run(asked)
    assert _chosen("krea2") == {"model": "sub/mine.safetensors"}
    assert not any("turbo" in name and "krea2_turbo_" in name and "nvfp4" in name
                   for name in _names(comfy))
    assert json.loads(await server.use_file("model", "other.safetensors", "krea2"))["status"] == "ok"
    await preinstall.run(asked)
    assert _chosen("krea2") == {"model": "other.safetensors"}


async def test_what_cannot_be_had_is_told_and_the_default_does_not_come(comfy, monkeypatch):  # noqa: F811
    asked = _own(monkeypatch, "anima+model=mine.safetensors", comfy)
    _host(monkeypatch, _safetensors(4096))
    _package_files(monkeypatch, comfy)
    await preinstall.run(asked)
    said = await _installing()
    assert "is not in ComfyUI's" in said["file mine.safetensors"]["done"][0]["failed"]
    assert said["package anima"]["status"] == "done"
    assert not any("anima-turbo" in name for name in _names(comfy)) and _chosen("anima") == {}

    async def refuse(*a, **kw):
        return json.dumps({"status": "refused", "error": "needs CIVITAI_TOKEN"})
    monkeypatch.setattr(server, "_install_file", refuse)
    await preinstall.run(_own(monkeypatch, f"anima+model=new.safetensors@{LINK}", comfy))
    said = await _installing()
    assert "CIVITAI_TOKEN" in said["file new.safetensors"]["done"][0]["failed"]


async def test_a_host_that_needs_a_key_does_not_ask_for_it(comfy, monkeypatch):  # noqa: F811
    def install_one(*a, **kw):
        raise install.KeyNeeded("needs a key", "civitai")
    asked = _own(monkeypatch, f"anima+model=mine.safetensors@{LINK}", comfy)
    _host(monkeypatch, _safetensors(4096))
    _package_files(monkeypatch, comfy)
    real = install.install
    monkeypatch.setattr(install, "install", lambda url, *a, **kw: (
        install_one() if "mine" in url else real(url, *a, **kw)))
    monkeypatch.setattr(server, "_ask_key", lambda *a, **kw: pytest.fail("no one is there"))
    await preinstall.run(asked)
    assert "key" in jobs.get("own:anima.model").done[0]["failed"]


async def test_taking_it_out_of_the_setting_goes_back(comfy, monkeypatch):  # noqa: F811
    _host(monkeypatch, _safetensors(4096))
    _package_files(monkeypatch, comfy)
    _put(comfy, "mine.safetensors")
    await preinstall.run(_own(monkeypatch, "anima+model=mine.safetensors", comfy))
    assert _chosen("anima") == {"model": "mine.safetensors"}
    await preinstall.run(_own(monkeypatch, "anima", comfy))
    default = server.packages()["anima"].operation("generate").params["model"].default
    assert default in _names(comfy)
    await server.available()
    assert _chosen("anima") == {}


async def test_a_pair_and_a_single_checkpoint(comfy, monkeypatch):  # noqa: F811
    _host(monkeypatch, _safetensors(4096))
    _package_files(monkeypatch, comfy)
    seen = []
    monkeypatch.setattr(server, "_measure", _sized)
    monkeypatch.setattr(server, "_install_work", lambda models, *a:
                        lambda job: seen.append({(m["folder"], m["file"]) for m in models}))
    pkg = server.packages()["wan22"]
    high, low = (("diffusion_models", pkg.params[p].default) for p in ("model_high", "model_low"))
    for setting, gone in (("model_high=h.safetensors+model_low=l.safetensors", {high, low}),
                          ("model_low=l.safetensors", {low}),
                          ("checkpoint=c.safetensors", {high, low})):
        seen.clear()
        await preinstall.run(_own(monkeypatch, f"wan22+{setting}", comfy))
        assert {high, low} - seen[0] == gone and any(f == "vae" for f, _ in seen[0]), setting


async def test_a_gguf_without_its_node_says_which(comfy, monkeypatch):  # noqa: F811
    asked = _own(monkeypatch, "ltx25+model=mine.gguf", comfy)
    monkeypatch.setattr(server, "_measure", _sized)
    monkeypatch.setattr(server, "_install_work", lambda *a: lambda job: job.note(file="x"))
    await preinstall.run(asked)
    assert "ComfyUI-GGUF" in jobs.get("own:ltx25.model").done[0]["failed"]


async def test_a_comfyui_on_another_computer_only_takes_the_file(comfy, monkeypatch):  # noqa: F811
    asked = _own(monkeypatch, "anima+model=mine.safetensors", comfy, more=["mine.safetensors"])
    monkeypatch.delenv("ARTHOUSE_COMFYUI_MODELS_DIR")
    monkeypatch.setenv("ARTHOUSE_COMFYUI_URL", "http://192.168.1.50:8188")
    monkeypatch.setattr(server, "_settings", None)
    await preinstall.run(asked)
    assert _chosen("anima") == {"model": "mine.safetensors"} and jobs.reports() == []


async def test_the_setting_wins_over_the_config(comfy, monkeypatch, tmp_path):  # noqa: F811
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"models": [
        {"category": "diffusion_models", "url": "https://x.test/theirs.safetensors",
         "role": "arthouse:anima.model"}]}), encoding="utf-8")
    monkeypatch.setenv("ARTHOUSE_COMFYUI_CONFIG", str(config))
    _own(monkeypatch, "anima+model=mine.safetensors", comfy)
    _put(comfy, "mine.safetensors")
    _put(comfy, "theirs.safetensors")
    await server.available()
    assert _chosen("anima") == {"model": "mine.safetensors"}


async def test_a_file_use_file_refuses_is_told(comfy, monkeypatch):  # noqa: F811
    asked = _own(monkeypatch, "anima+model=mine.safetensors", comfy)
    _host(monkeypatch, _safetensors(4096))
    _package_files(monkeypatch, comfy)
    _put(comfy, "mine.safetensors")

    async def refuse(*a, **kw):
        return json.dumps({"status": "error", "kind": "ValueError", "error": "not a anima model"})
    monkeypatch.setattr(server, "use_file", refuse)
    await preinstall.run(asked)
    assert "not in use" in jobs.get("own:anima.model").done[0]["failed"]


async def test_a_key_in_a_slip_is_not_shown(comfy, monkeypatch, caplog):  # noqa: F811
    asked = _own(monkeypatch, "anima@https://civitai.com/x?token=hush,krea2+model=x.safetensors@"
                 "https://civitai.com/x?token=ab,hush", comfy)
    _host(monkeypatch, _safetensors(4096))
    _package_files(monkeypatch, comfy)
    monkeypatch.setattr(preinstall, "_waiting", list(asked))
    assert "hush" not in json.dumps(preinstall.reports())
    await preinstall.run(asked)
    assert "hush" not in json.dumps(jobs.reports()) + caplog.text
    assert jobs.get("package:number 3 of ARTHOUSE_PACKAGES").status == "failed"


async def test_a_slip_leaves_the_model_in_use(comfy, monkeypatch):  # noqa: F811
    _put(comfy, "mine.safetensors")
    _own(monkeypatch, "anima+model=mine.safetensors", comfy)
    await server.available()
    for slip in ("anima+model=mine.safetensors+", "anima+mdel=mine.safetensors", "anima:nope",
                 "anima +model=mine.safetensors", "anima,+model=mine.safetensors",
                 "amina+model=mine.safetensors", "Anima+model=mine.safetensors"):
        _own(monkeypatch, slip, comfy)
        await server.available()
        assert _chosen("anima") == {"model": "mine.safetensors"}, slip
    assert server.roles.applied(server.settings().model_state_dir)["anima"] == {
        "model": "mine.safetensors"}


async def test_the_name_in_use_is_the_one_comfyui_lists(comfy, monkeypatch):  # noqa: F811
    _put(comfy, "sub/Mine.safetensors")
    _own(monkeypatch, "anima+model=sub/mine.safetensors", comfy)
    listed = "sub\\Mine.safetensors"

    async def files(self, folder):
        return [listed, server.packages()["anima"].operation("generate").params["model"].default]
    monkeypatch.setattr(type(server._client()), "model_files", files)
    await server.available()
    assert _chosen("anima") == {"model": listed}
    monkeypatch.setenv("ARTHOUSE_PACKAGES", "anima")
    monkeypatch.setattr(server, "_settings", None)
    _put(comfy, server.packages()["anima"].operation("generate").params["model"].default)
    await server.available()
    assert _chosen("anima") == {}


async def test_a_low_half_that_leaves_goes_back(comfy, monkeypatch):  # noqa: F811
    pkg = server.packages()["wan22"]
    high, low = (pkg.params[p].default for p in ("model_high", "model_low"))
    for file in (high, low, "h.safetensors", "l.safetensors", "l2.safetensors"):
        _put(comfy, file)

    def in_use():
        now = server._profiled(server.packages()["wan22"]).params
        return now["model_high"].default, now["model_low"].default
    for setting, expected in (
            ("+model_low=l.safetensors", (high, "l.safetensors")), ("", (high, low)),
            ("+model_high=h.safetensors+model_low=l.safetensors", ("h.safetensors", "l.safetensors")),
            ("+model_low=l2.safetensors", (high, "l2.safetensors")), ("", (high, low))):
        _own(monkeypatch, "wan22" + setting, comfy)
        await server.available()
        assert in_use() == expected, setting


async def test_a_refusal_is_told_at_every_start_until_the_file_is_in_use(comfy, monkeypatch):  # noqa: F811
    asked = _own(monkeypatch, "anima+model=mine.safetensors", comfy)
    _host(monkeypatch, _safetensors(4096))
    _package_files(monkeypatch, comfy)
    file = _put(comfy, "mine.safetensors")
    real = server.use_file

    async def refuse(*a, **kw):
        return json.dumps({"status": "error", "kind": "ValueError", "error": "not a anima model"})
    monkeypatch.setattr(server, "use_file", refuse)
    for _ in range(2):
        jobs._jobs.clear()
        await preinstall.run(asked)
        assert "not a anima model" in jobs.get("own:anima.model").done[0]["failed"]
    monkeypatch.setattr(server, "use_file", real)
    file.write_bytes(_safetensors(8192))
    await server.available()
    assert _chosen("anima") == {"model": "mine.safetensors"} and jobs.get("own:anima.model") is None


async def test_a_file_that_is_not_whole_is_told(comfy, monkeypatch):  # noqa: F811
    asked = _own(monkeypatch, "anima+model=mine.safetensors", comfy)
    _host(monkeypatch, _safetensors(4096))
    _package_files(monkeypatch, comfy)
    file = _put(comfy, "mine.safetensors")
    file.with_name(file.name + ".aria2").write_bytes(b"x")
    await preinstall.run(asked)
    assert "not whole" in jobs.get("own:anima.model").done[0]["failed"]


async def test_comfyui_closed_meanwhile_does_not_undo_the_package(comfy, monkeypatch):  # noqa: F811
    asked = _own(monkeypatch, "anima+model=mine.safetensors", comfy)
    _host(monkeypatch, _safetensors(4096))
    _package_files(monkeypatch, comfy)
    _put(comfy, "mine.safetensors")

    async def closed(entry):
        raise ComfyError("closed")
    monkeypatch.setattr(server, "_entry_files", closed)
    await preinstall.run(asked)
    assert jobs.get("package:anima").status == "done"


async def test_a_download_the_person_started_is_waited_for(monkeypatch):
    running = jobs.start("file:x", "file x", lambda job: time.sleep(0.8))
    report = await server._download_job("file:x", False, None, None, wait=None)
    assert running.status == "done" == report["status"]


async def test_the_high_half_of_the_chat_stays_when_the_low_one_leaves(comfy, monkeypatch):  # noqa: F811
    pkg = server.packages()["wan22"]
    high, low = (pkg.params[p].default for p in ("model_high", "model_low"))
    for file in (high, low, "h.safetensors", "l.safetensors"):
        _put(comfy, file)
    _own(monkeypatch, "wan22", comfy)
    assert json.loads(await server.use_file("model", "h.safetensors", "wan22",
                                            {"low": low}))["status"] == "ok"
    for setting, expected in (("+model_low=l.safetensors", "l.safetensors"), ("", low)):
        _own(monkeypatch, "wan22" + setting, comfy)
        await server.available()
        now = server._profiled(server.packages()["wan22"]).params
        assert (now["model_high"].default, now["model_low"].default) == ("h.safetensors", expected)


async def test_a_low_half_that_leaves_the_config_goes_back(comfy, monkeypatch, tmp_path):  # noqa: F811
    pkg = server.packages()["wan22"]
    low = pkg.params["model_low"].default
    for file in (low, "h.safetensors", "l.safetensors"):
        _put(comfy, file)
    config = tmp_path / "config.json"
    monkeypatch.setenv("ARTHOUSE_COMFYUI_CONFIG", str(config))

    def write(**halves):
        config.write_text(json.dumps({"models": [
            {"category": "diffusion_models", "url": f"https://x.test/{file}",
             "role": f"arthouse:wan22.{param}"} for param, file in halves.items()]}), "utf-8")
    write(model_high="h.safetensors", model_low="l.safetensors")
    _own(monkeypatch, "", comfy)
    await server.available()
    write(model_high="h.safetensors")
    await server.available()
    now = server._profiled(server.packages()["wan22"]).params
    assert (now["model_high"].default, now["model_low"].default) == ("h.safetensors", low)
