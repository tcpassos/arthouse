"""Another model in a package's place, by chat: which file of a Civitai version, the
download that goes on in the background and switches, deleting the old one, and the next
machine finding the choice (h3 as shipped)."""
import asyncio
import json
import os
import threading

import httpx
import pytest

from arthouse import choices, install, jobs, pages, profiles, removed, roles, server, state
from arthouse.render import workflow as workflow_mod
from test_install import _model

pytestmark = pytest.mark.asyncio

OWN = "minimax_h3_fl2va_pruned_w6a8.safetensors"
EROS = "10Eros_Max_8stepTurbo_v1.0_hybrid-int8_HQ.safetensors"
LAYOUT = {f"blocks.{i}.attn.weight": [64, 64] for i in range(20)}
FILES = [
    {"id": 1, "name": "10Eros_Max_raw_v1.0_ref2va_int8.safetensors", "size": 20 << 30,
     "primary": True},
    {"id": 2, "name": EROS, "size": 21 << 30, "primary": False},
    {"id": 3, "name": "10Eros_Max_8stepTurbo_v1.0_hybrid.safetensors", "size": 37 << 30,
     "primary": False}]
PAGE = {"source": "civitai", "version": "v1.0", "base_model": "MiniMax H3", "files": FILES,
        "origin": None, "tags": [], "trained_words": [], "siblings": [],
        "text": "Sampler notes: er_sde/sgm_uniform was used for the previews. "
                "LCM/Simple with 8-12 steps works best. Turbo is baked in."}
LINK = "https://civitai.com/api/download/models/77"


class Comfy:
    queue: dict = {"queue_running": [], "queue_pending": []}
    base_url = "http://127.0.0.1:8188"

    def __init__(self, models):
        self.models, self.posted = models, []

    async def model_files(self, folder):
        root = self.models / folder
        return sorted(p.name for p in root.iterdir() if not p.name.startswith(".")) \
            if root.is_dir() else []

    async def _request(self, method, path, **kwargs):
        self.posted.append((method, path))
        if path not in ("/api/queue", "/api/free"):
            return httpx.Response(404)
        return httpx.Response(200, json=self.queue)


@pytest.fixture
def pod(monkeypatch, tmp_path):
    models = tmp_path / "models"
    (models / "diffusion_models").mkdir(parents=True)
    (models / "loras").mkdir()
    (models / "diffusion_models" / OWN).write_bytes(_model(LAYOUT))
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"models": [
        {"category": "diffusion_models", "url": f"https://x.test/{OWN}"},
        {"category": "loras", "url": "https://x.test/style.safetensors"}]}))
    monkeypatch.setenv("ARTHOUSE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("ARTHOUSE_COMFYUI_MODELS_DIR", str(models))
    monkeypatch.setenv("ARTHOUSE_COMFYUI_CONFIG", str(config))
    monkeypatch.setattr(jobs, "_jobs", {})
    monkeypatch.setattr(server, "DOWNLOAD_WAIT", 20.0)
    monkeypatch.setattr(server, "INSTALL_HEADROOM", 0)
    monkeypatch.setattr(state, "RETRY", 0.0)
    comfy = Comfy(models)
    monkeypatch.setattr(server, "_client", lambda *_: comfy)
    monkeypatch.setattr(pages, "read", lambda *a, **k: PAGE)
    restart(monkeypatch)
    return models


def restart(monkeypatch):
    server._deleted.clear()
    monkeypatch.setattr(server, "_settings", None)
    monkeypatch.setattr(server, "_packages", None)
    server._fit_cache.clear()
    server._shape_cache.clear()


def serve(monkeypatch, body, name, seen=None):
    real = install.install

    def host(request):
        if seen is not None:
            seen.append(str(request.url))
        head = {"content-disposition": f'attachment; filename="{name}"'}
        rng = request.headers.get("range")
        if not rng:
            return httpx.Response(200, content=body, headers=head)
        start, end = (int(x) for x in rng.removeprefix("bytes=").split("-"))
        end = min(end, len(body) - 1)
        return httpx.Response(206, content=body[start:end + 1], headers={
            **head, "content-range": f"bytes {start}-{end}/{len(body)}"})
    monkeypatch.setattr(server.install_mod, "install", lambda *a, **kw: real(
        *a, transport=httpx.MockTransport(host), **kw))


async def get(url=LINK, **extra):
    return json.loads(await server.install_file(url, kind="model", package="h3", **extra))


async def delete(name=OWN, kind="model", **extra):
    return json.loads(await server.remove_file(kind, name, package="h3", **extra))


def put(models, name, body=None):
    (models / "diffusion_models" / name).write_bytes(body or _model(LAYOUT))


async def use(name=None, **extra):
    return json.loads(await server.use_file("model", name, package="h3", **extra))


# ----- which file ------------------------------------------------------------------------

async def test_a_version_with_several_files_that_suit_asks_which(pod, monkeypatch):
    seen = []
    serve(monkeypatch, _model(LAYOUT), "x.safetensors", seen)
    out = await get()
    assert out["status"] == "choose" and not seen
    raw, eros, _ = out["files"]
    assert "ref2va" in raw["does_not_suit"] and raw["turbo"].startswith("not merged in")
    assert "does_not_suit" not in eros and eros["link"] == f"{LINK}?fileId=2"
    assert eros["turbo"].startswith("merged in") and eros["size_gb"] == 21


async def test_a_version_where_nothing_suits_says_why(pod, monkeypatch):
    monkeypatch.setattr(pages, "read", lambda *a, **k: {**PAGE, "files": [
        FILES[0], {"id": 4, "name": "eros.gguf", "size": 1, "primary": False}]})
    out = await get()
    assert out["status"] == "refused" and all("does_not_suit" in f for f in out["files"])


async def test_the_only_file_that_suits_is_taken(pod, monkeypatch):
    seen = []
    serve(monkeypatch, _model(LAYOUT), EROS, seen)
    monkeypatch.setattr(pages, "read", lambda *a, **k: {**PAGE, "files": FILES[:2]})
    out = await get()
    assert out["status"] == "installed" and out["file"] == EROS, out
    assert seen[0].endswith("?fileId=2")


async def test_a_file_of_the_other_form_is_downloaded_only_after_a_yes(pod, monkeypatch):
    name = FILES[0]["name"]
    serve(monkeypatch, _model(LAYOUT), name)
    out = await get(f"{LINK}?fileId=1", name="mine.safetensors")
    assert out["status"] == "refused" and "ref2va" in out["error"] and "confirm=true" in out["error"]
    assert [p.name for p in (pod / "diffusion_models").iterdir()] == [OWN]
    out = await get(f"{LINK}?fileId=1", confirm=True)
    assert out["status"] == "installed" and "ref2va" in out["other_form"]


async def test_no_room_on_the_disk_downloads_nothing(pod, monkeypatch):
    serve(monkeypatch, _model(LAYOUT), EROS)
    monkeypatch.setattr(server, "INSTALL_HEADROOM", 1 << 60)
    out = await get(f"{LINK}?fileId=2")
    assert out["status"] == "refused" and "does not have room" in out["error"]
    assert jobs.reports() == []


# ----- download and switch ---------------------------------------------------------------

async def test_a_download_with_use_switches_with_the_recipe(pod, monkeypatch):
    serve(monkeypatch, _model(LAYOUT), EROS)
    out = await get(f"{LINK}?fileId=2", use=True)
    assert out["use_file"]["in_use"] == EROS and "remove_file" in out["next"]
    params = out["use_file"]["params"]
    assert (params["steps"], params["sampler"], params["speed_lora"]) == (8, "lcm", 0.0)
    pkg, name = server._workflows()["h3.text_to_video"]
    values = {k: s.default for k, s in workflow_mod.inputs_of(pkg, name).items()
              if s.default is not None}
    graph = workflow_mod.build(pkg, name, {**values, "prompt": "x"}, {})
    assert "5" not in graph and graph["8"]["inputs"]["model"] == graph["6"]["inputs"]["model"]
    assert EROS in json.dumps(graph)


async def test_a_long_download_goes_on_in_the_background(pod, monkeypatch):
    serve(monkeypatch, _model(LAYOUT), EROS)
    go = threading.Event()
    real = install._fetch
    monkeypatch.setattr(install, "_fetch", lambda *a: (go.wait(20), real(*a)))
    monkeypatch.setattr(server, "DOWNLOAD_WAIT", 0.05)
    out = await get(f"{LINK}?fileId=2", use=True)
    assert out["status"] == "running" and EROS in out["what"] 
    assert "check_environment(wait_seconds=" in out["next"] and "without asking" in out["next"]
    assert (await get(f"{LINK}?fileId=2", use=True))["status"] == "running"  # not twice
    assert (await delete())["status"] == "refused"
    assert choices.read(pod.parent / "data", "h3") == {}
    go.set()
    for _ in range(200):
        if not jobs.running("file:"):
            break
        await asyncio.sleep(0.05)
    report = jobs.reports()[0]
    assert report["status"] == "done" and report["done"][0]["use_file"]["in_use"] == EROS
    assert choices.read(pod.parent / "data", "h3") == {"model": EROS}


async def test_a_download_that_fails_leaves_the_model_in_use(pod, monkeypatch):
    serve(monkeypatch, _model({f"down.{i}.w": [3] for i in range(20)}), EROS)
    out = await get(f"{LINK}?fileId=2", use=True)
    assert out["status"] == "refused" and choices.read(pod.parent / "data", "h3") == {}


async def test_without_the_packages_model_the_family_is_read_from_its_link(pod, monkeypatch):
    (pod / "diffusion_models" / OWN).unlink()
    seen = []
    serve(monkeypatch, _model(LAYOUT), EROS, seen)
    out = await get(f"{LINK}?fileId=2")
    assert out["checked_against"] == OWN and any("huggingface.co" in u for u in seen)


# ----- what the name and the page say ------------------------------------------------------

async def test_the_name_decides_whether_a_turbo_is_merged_in(pod):
    raw = "ErosMaxRaw_fl2va.safetensors"
    put(pod, raw)
    monkey = server._suggested(raw, PAGE, server._recipe_specs(server.packages()["h3"]))
    values, _, ask = monkey
    assert values["speed_lora"] == 1.0 and "Ask the person" in ask
    # a name that says nothing, of a version with a turbo file
    values, _, ask = server._suggested("eros_v1.safetensors", PAGE,
                                       server._recipe_specs(server.packages()["h3"]))
    assert values["speed_lora"] == 1.0 and "does not say" in ask
    # alone on its page, the page's word is enough
    values, _, ask = server._suggested("eros_v1.safetensors", {**PAGE, "files": FILES[:1]},
                                       server._recipe_specs(server.packages()["h3"]))
    assert values["speed_lora"] == 0 and ask is None


# ----- delete ----------------------------------------------------------------------------

async def test_the_model_in_use_and_a_packages_parts_stay(pod):
    out = await delete()
    assert out["status"] == "refused" and "h3 uses" in out["error"]
    turbo = next(f for d, f in server._fixed_files() if d == "loras" and "h3" in f)
    (pod / "loras" / turbo).write_bytes(b"x")
    out = await delete(turbo, kind="lora")
    assert out["status"] == "refused" and "does not run without it" in out["error"]
    out = await delete("../../config.json")
    assert out["status"] == "refused" and (pod.parent / "config.json").exists()


async def test_the_old_model_is_deleted_in_two_steps_and_does_not_come_back(pod):
    put(pod, EROS)
    assert (await use(EROS))["status"] == "ok"
    out = await delete()
    assert out["status"] == "not deleted" and (pod / "diffusion_models" / OWN).exists()
    assert out["to_get_it_back"].startswith("https://huggingface.co/") and EROS in out["comes_back"]
    out = await delete(confirm=True)
    assert out["status"] == "deleted" and not (pod / "diffusion_models" / OWN).exists()
    assert ("POST", "/api/free") in server._client().posted
    assert json.loads((pod / removed.FILE_NAME).read_text()) == {
        f"diffusion_models/{OWN}": f"diffusion_models/{EROS}"}

    # nothing takes the package for incomplete, and the default does not go back in use
    h3 = server.packages()["h3"]
    lacking = [m["file"] for m in server._missing_models(
        server._package_config(h3), server._replaced_files(h3))]
    assert lacking and OWN not in lacking
    out = await use()
    assert out["status"] != "ok" and "use=true" in json.dumps(out)
    assert choices.read(pod.parent / "data", "h3") == {"model": EROS}


async def test_deleting_waits_for_a_render(pod, monkeypatch):
    put(pod, EROS)
    await use(EROS)
    monkeypatch.setattr(Comfy, "queue", {"queue_running": [[0, "id"]], "queue_pending": []})
    out = await delete(confirm=True)
    assert out["status"] == "refused" and "still rendering" in out["error"]


async def test_a_file_that_cannot_be_deleted_is_off_the_list_again(pod, monkeypatch):
    put(pod, EROS)
    await use(EROS)

    def busy(path):
        raise PermissionError(13, "in use")
    monkeypatch.setattr(server, "_delete", busy)
    out = await delete(confirm=True)
    assert out["status"] == "refused" and removed.read(pod) == {}


async def test_a_lora_of_the_config_is_said_to_come_back(pod):
    (pod / "loras" / "style.safetensors").write_bytes(b"x")
    out = await delete("style.safetensors", kind="lora", confirm=True)
    assert out["status"] == "deleted" and "downloads it again" in out["comes_back"]
    assert removed.read(pod) == {}


async def test_the_replaced_list_follows_the_file_in_use(tmp_path):
    removed.record(tmp_path, "d/a", "d/b")
    removed.record(tmp_path, "d/b", "d/c")
    assert removed.read(tmp_path) == {"d/a": "d/c", "d/b": "d/c"}
    removed.record(tmp_path, "d/c", "d/a")   # back to the first one
    assert removed.read(tmp_path) == {"d/b": "d/a", "d/c": "d/a"}


# ----- the next machine --------------------------------------------------------------------

async def test_the_choice_is_found_by_the_next_machine_on_the_same_models(pod, monkeypatch,
                                                                         tmp_path):
    put(pod, EROS)
    await use(EROS)
    shared = pod / ".arthouse"
    monkeypatch.setenv("ARTHOUSE_MODEL_STATE_DIR", str(shared))
    restart(monkeypatch)
    server.settings()                          # what the data directory had is copied once
    assert choices.read(shared, "h3") == {"model": EROS}
    monkeypatch.setenv("ARTHOUSE_DATA_DIR", str(tmp_path / "another"))
    restart(monkeypatch)
    pkg, _ = server._workflows()["h3.text_to_video"]
    assert pkg.params["model"].default == EROS and pkg.params["speed_lora"].default == 0


async def test_a_file_that_cannot_be_read_is_not_written_over(tmp_path, monkeypatch):
    monkeypatch.setattr(state, "RETRY", 0.0)
    path = tmp_path / choices.FILE_NAME
    path.write_text('{"h3": {"mod')
    assert choices.read(tmp_path, "h3") == {}
    with pytest.raises(state.Unreadable):
        choices.write(tmp_path, "h3", "model", "x.safetensors")
    assert path.read_text() == '{"h3": {"mod'


async def test_use_file_says_when_the_choice_cannot_be_kept(pod):
    put(pod, EROS)
    data = pod.parent / "data"
    data.mkdir(exist_ok=True)
    (data / choices.FILE_NAME).write_text("{torn")
    out = await use(EROS)
    assert out["status"] == "error" and "left as it is" in out["error"], out


async def test_roles_of_two_configs_on_shared_models_do_not_alternate(tmp_path):
    one, two = tmp_path / "1.json", tmp_path / "2.json"
    for path, name in ((one, "a"), (two, "b")):
        path.write_text(json.dumps({"models": [
            {"url": f"https://x.test/{name}.safetensors", "role": "arthouse:h3.model"}]}))
    where = tmp_path / "state"
    for path, name in ((one, "a"), (two, "b")):
        assert roles.pending(path, where, shared=True) == {"h3": {"model": f"{name}.safetensors"}}
        roles.mark(where, "h3", {"model": f"{name}.safetensors"}, shared=True)
    assert roles.pending(one, where, shared=True) == {} == roles.pending(two, where, shared=True)
    empty = tmp_path / "3.json"
    empty.write_text('{"models": []}')
    assert roles.pending(empty, where, shared=True) == {}      # and none is undone


# ----- names -------------------------------------------------------------------------------

@pytest.mark.parametrize("name, merged", [
    (EROS, True), ("h3_distilled.safetensors", True), ("ErosMaxRaw.safetensors", False),
    ("10Eros_Max_raw_v1.safetensors", False), ("h3_non-turbo.safetensors", False),
    ("undistilled-q8.gguf", False), ("drawing.safetensors", None), ("CRAWL.safetensors", None),
    ("raw_turbo.safetensors", True)])
async def test_what_a_name_says_of_a_merged_speed_up(name, merged):
    assert profiles.speed_merged(name) is merged


async def test_a_loader_built_into_comfyui_is_not_a_merged_turbo():
    specs = server._recipe_specs(server.packages()["h3"])
    assert pages.extract("Load it with the built-in UNETLoader node.", specs)[0] == {}
    assert pages.extract("Integrated custom 4-step Turbo distillation LoRA.", specs)[0][
        "speed_lora"] == 0


# ----- what must never be deleted ------------------------------------------------------------

HIGH = "wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors"
LOW = "wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors"


async def test_another_spelling_or_a_link_does_not_get_past_the_guards(pod):
    put(pod, EROS)
    folder = pod / "diffusion_models"
    (folder / "sub").mkdir()
    (folder / "alias.safetensors").symlink_to(folder / OWN)
    for name in (f"./{OWN}", f"sub/../{OWN}", f"sub//../{OWN}", str(folder / OWN),
                 "alias.safetensors"):
        out = await delete(name, confirm=True)
        assert out["status"] == "refused", name
    # ComfyUI reads the older folder name too: the same file is in use there
    (folder / OWN).rename(pod / "diffusion_models" / "sub" / "x")
    (pod / "unet").mkdir()
    (pod / "unet" / OWN).write_bytes(b"x")
    assert (await delete(confirm=True))["status"] == "refused"
    assert (pod / "unet" / OWN).exists()


@pytest.mark.parametrize("link", ["file", "folder", "inside a linked folder"])
async def test_a_file_in_use_through_a_link_is_not_deleted(pod, link, monkeypatch):
    folder = pod / "diffusion_models"
    if link == "file":
        (folder / OWN).rename(folder / "real.safetensors")
        (folder / OWN).symlink_to(folder / "real.safetensors")
        real = "real.safetensors"
    elif link == "inside a linked folder":
        real = "real.safetensors"
        (folder / OWN).rename(folder / real)
        apart = pod.parent / "apart"
        apart.mkdir()
        (apart / OWN).symlink_to(folder / real)
        (apart / "back").symlink_to(folder)  # a loop
        (pod / "unet").mkdir()
        (pod / "unet" / "link").symlink_to(apart)
        monkeypatch.setattr(server, "_files_in_use",
                            lambda: {("diffusion_models", f"link/{OWN}"): "h3"})
    else:  # the older folder's name leads to a folder inside the newer one
        (folder / "sub").mkdir()
        (folder / OWN).rename(folder / "sub" / OWN)
        (pod / "unet").symlink_to(folder / "sub")
        real = f"sub/{OWN}"
    out = await delete(real, confirm=True)
    assert out["status"] == "refused" and "h3 uses" in out["error"]
    assert (folder / real).exists()


async def test_nothing_is_deleted_when_a_folder_cannot_be_listed(pod, monkeypatch):
    put(pod, "other.safetensors")
    real = os.scandir

    def broken(path):
        if str(path).endswith("loras"):
            raise OSError(5, "Input/output error")
        return real(path)
    monkeypatch.setattr(os, "scandir", broken)
    out = await delete("other.safetensors", confirm=True)
    assert out["status"] == "refused" and "cannot be told" in out["error"]
    assert (pod / "diffusion_models" / "other.safetensors").exists()


async def test_deleting_does_not_look_for_every_file_the_packages_name(pod, monkeypatch):
    # On an object store each look for a file that is not there is a request.
    put(pod, "other.safetensors")
    missed, loop = [], threading.get_ident()

    def counted(real):
        def call(path, *args, **kwargs):
            if real.__name__ == "scandir" and str(path).startswith(str(pod)):
                assert threading.get_ident() != loop, "listed on the event loop"
            try:
                return real(path, *args, **kwargs)
            except FileNotFoundError:
                if str(path).startswith(str(pod)):
                    missed.append(str(path))
                raise
        return call
    for name in ("stat", "lstat", "scandir"):
        monkeypatch.setattr(os, name, counted(getattr(os, name)))
    out = await delete("other.safetensors", confirm=True)
    assert out["status"] == "deleted"
    assert len(missed) < 90, missed


@pytest.mark.parametrize("file", ["choices.json", "profiles.json"])
async def test_nothing_is_deleted_when_what_is_in_use_cannot_be_read(pod, file):
    put(pod, EROS)
    await use(EROS)
    (pod.parent / "data" / file).write_text("{torn")
    out = await delete(EROS, confirm=True)
    assert out["status"] == "refused" and "cannot be" in out["error"]
    assert (pod / "diffusion_models" / EROS).exists()


async def test_a_lora_a_graph_names_stays(pod):
    name = "ltx-2.5-22b-distilled-lora-450-bf16.safetensors"
    (pod / "loras" / name).write_bytes(b"x")
    out = await delete(name, kind="lora", confirm=True)
    assert out["status"] == "refused" and "ltx25" in out["error"]


async def test_a_choice_made_while_it_waits_stops_the_deletion(pod, monkeypatch):
    put(pod, EROS)
    await use(EROS)
    real = Comfy._request

    async def meanwhile(self, method, path, **kwargs):
        if path == "/api/free":
            assert (await use())["status"] == "ok"     # back to the package's own
        return await real(self, method, path, **kwargs)
    monkeypatch.setattr(Comfy, "_request", meanwhile)
    out = await delete(confirm=True)
    assert out["status"] == "refused" and (pod / "diffusion_models" / OWN).exists()
    assert removed.read(pod) == {}


async def test_the_package_of_the_file_counts_not_the_one_named(pod):
    put(pod, EROS)
    put(pod, "anima-turbo-v1.2b.safetensors")
    await use(EROS)
    out = json.loads(await server.remove_file("model", OWN, package="anima", confirm=True))
    assert out["status"] == "deleted" and "huggingface.co" in out["to_get_it_back"]
    assert removed.read(pod) == {f"diffusion_models/{OWN}": f"diffusion_models/{EROS}"}
    # a file that is nobody's has nothing in its place
    put(pod, "flux.safetensors")
    assert (await delete("flux.safetensors", confirm=True))["status"] == "deleted"
    assert len(removed.read(pod)) == 1


async def wan(kind="model", name=None):
    return json.loads(await server.use_file(kind, name, package="wan22"))


async def test_wan_goes_back_only_to_a_whole_pair(pod):
    names = (HIGH, LOW, "Smooth_High.safetensors", "Smooth_Low.safetensors")
    for name in names:
        put(pod, name)
    assert (await wan(name=names[2]))["low"] == names[3]
    for name in names[2:]:
        assert (await delete(name, confirm=True))["status"] == "refused"
    out = json.loads(await server.remove_file("model", LOW, package="wan22", confirm=True))
    assert out["status"] == "deleted"
    assert removed.read(pod) == {f"diffusion_models/{LOW}": f"diffusion_models/{names[3]}"}
    out = await wan()
    assert out["status"] != "ok" and LOW in json.dumps(out)


async def test_a_single_file_checkpoint_stands_in_for_the_pair(pod):
    (pod / "checkpoints").mkdir()
    aio = "wan2.2-i2v-rapid-aio-v10.safetensors"
    (pod / "checkpoints" / aio).write_bytes(_model(LAYOUT))
    for name in (HIGH, LOW):
        put(pod, name)
    assert (await wan("checkpoint", aio))["status"] == "ok"
    for name in (HIGH, LOW):
        out = json.loads(await server.remove_file("model", name, package="wan22", confirm=True))
        assert out["status"] == "deleted", out
    assert set(removed.read(pod).values()) == {f"checkpoints/{aio}"}
    pkg = server.packages()["wan22"]
    lacking = {m["file"] for m in server._missing_models(server._package_config(pkg),
                                                         server._replaced_files(pkg))}
    assert not lacking & {HIGH, LOW}
    for kind in ("model", "checkpoint"):
        assert (await wan(kind))["status"] != "ok"


async def test_with_the_own_model_gone_another_family_is_still_refused(pod):
    put(pod, EROS)
    await use(EROS)
    await delete(confirm=True)
    put(pod, "sdxl.safetensors", _model({f"down.{i}.w": [3] for i in range(20)}))
    assert (await use("sdxl.safetensors"))["status"] != "ok"


async def test_asking_to_use_it_while_it_downloads_counts(pod, monkeypatch):
    serve(monkeypatch, _model(LAYOUT), EROS)
    go = threading.Event()
    real = install._fetch
    monkeypatch.setattr(install, "_fetch", lambda *a: (go.wait(20), real(*a)))
    monkeypatch.setattr(server, "DOWNLOAD_WAIT", 0.05)
    assert (await get(f"{LINK}?fileId=2"))["use_when_done"] is False
    assert (await get(f"{LINK}?fileId=2", use=True))["use_when_done"] is True
    go.set()
    while jobs.running("file:"):
        await asyncio.sleep(0.02)
    assert choices.read(pod.parent / "data", "h3") == {"model": EROS}


async def test_a_role_record_that_cannot_be_read_changes_nothing(pod):
    put(pod, EROS)
    await use(EROS)
    (pod.parent / "config.json").write_text(json.dumps({"models": [
        {"category": "diffusion_models", "url": f"https://x.test/{OWN}",
         "role": "arthouse:h3.model"}]}))
    (pod.parent / "data" / roles.APPLIED).write_text("")
    await server._apply_roles()
    assert choices.read(pod.parent / "data", "h3") == {"model": EROS}


async def test_without_the_chosen_file_the_packages_own_stays(pod):
    put(pod, EROS)
    await use(EROS)
    (pod / "diffusion_models" / EROS).unlink()           # by hand
    assert (await delete(confirm=True))["status"] == "refused"
    (pod / "diffusion_models" / OWN).unlink()
    assert (await use())["status"] == "ok"               # nothing better to stay with


async def test_a_role_that_left_waits_for_the_packages_own_file(pod):
    put(pod, EROS)
    await use(EROS)
    data = pod.parent / "data"
    roles.mark(data, "h3", {"model": EROS})
    (pod / "diffusion_models" / OWN).unlink()
    (pod.parent / "config.json").write_text('{"models": []}')
    await server._apply_roles()
    assert roles.applied(data)["h3"] == {"model": EROS}  # not done yet
    put(pod, OWN)
    await server._apply_roles()
    assert choices.read(data, "h3") == {} and roles.applied(data)["h3"] == {}


async def test_a_file_in_the_older_folder_is_recorded_where_it_is(pod):
    put(pod, EROS)
    await use(EROS)
    (pod / "unet").mkdir()
    (pod / "unet" / OWN).write_bytes(b"x")
    out = await delete(confirm=True)
    assert out["status"] == "deleted" and "unet" in out["other_copy"]
    assert (await delete(confirm=True))["status"] == "deleted"
    assert set(removed.read(pod)) == {f"diffusion_models/{OWN}", f"unet/{OWN}"}


async def test_a_single_file_that_is_replaced_hands_over_its_place(pod):
    (pod / "checkpoints").mkdir()
    aio = "wan2.2-i2v-rapid-aio-v10.safetensors"
    (pod / "checkpoints" / aio).write_bytes(_model(LAYOUT))
    for name in (HIGH, LOW, "Smooth_High.safetensors", "Smooth_Low.safetensors"):
        put(pod, name)
    await wan("checkpoint", aio)
    for name in (HIGH, LOW):
        await server.remove_file("model", name, package="wan22", confirm=True)
    await wan(name="Smooth_High.safetensors")
    out = json.loads(await server.remove_file("checkpoint", aio, package="wan22", confirm=True))
    assert out["status"] == "deleted"
    assert all("Smooth" in new for new in removed.read(pod).values())


# ----- one file for two packages ---------------------------------------------------------

async def test_a_hybrid_in_use_offers_the_other_package(pod, monkeypatch):
    put(pod, EROS)
    out = await use(EROS)
    assert out["status"] == "ok" and "other_form" not in out
    assert 'package="h3_ref"' in out["also_runs_in"] and EROS in out["also_runs_in"]
    there = json.loads(await server.use_file("model", EROS, package="h3_ref"))
    assert there["in_use"] == EROS and there["params"]["speed_lora"] == 0
    # chosen in both: nothing left to offer
    assert "also_runs_in" not in there and "also_runs_in" not in await use(EROS)
    # one file, two packages: it cannot be deleted while either uses it
    await use()
    assert (await delete(EROS))["status"] == "refused"


async def test_a_file_whose_page_says_hybrid_is_not_of_the_other_form(pod, monkeypatch):
    name = "dasiwa_ref2va_int8.safetensors"
    put(pod, name)
    monkeypatch.setattr(pages, "read", lambda *a, **k: {**PAGE, "version": "v4 Hybrid"})
    monkeypatch.setattr(server, "_page_key", lambda *a: "civitai:77")
    out = await use(name)
    assert "other_form" not in out and "h3_ref" in out["also_runs_in"]


async def test_a_model_page_that_lists_every_form_makes_no_file_a_hybrid(pod, monkeypatch):
    name = "minimax_ref2va_int8.safetensors"
    put(pod, name)
    monkeypatch.setattr(pages, "read", lambda *a, **k: {
        **PAGE, "model": "H3 FL2VA / REF2VA / Hybrid", "version": "ref2va int8"})
    monkeypatch.setattr(server, "_page_key", lambda *a: "civitai:77")
    out = await use(name)
    assert "ref2va" in out["other_form"] and "also_runs_in" not in out
