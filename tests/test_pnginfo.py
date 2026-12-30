"""Civitai resources in a generated image: the source record, the text, the PNG chunk."""
from __future__ import annotations

import asyncio
import io
import json
from pathlib import Path

import httpx
import pytest
from PIL import Image

from arthouse import install, server, sources
from arthouse.modelpkg import load_package
from arthouse.render import generate as gen_mod
from arthouse.render import pnginfo
from arthouse.render.client import ComfyClient
from arthouse.settings import PROJECT_ROOT

ONLY_PACKAGE = "anima"

ANIMA = PROJECT_ROOT / "models" / "anima"
DEFAULT_MODEL = "anima-turbo-v1.2b.safetensors"
DEFAULT_VERSION = 3499121


def _png(text: dict[str, str] | None = None) -> bytes:
    from PIL.PngImagePlugin import PngInfo

    info = PngInfo()
    for key, value in (text or {}).items():
        info.add_text(key, value)
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), (200, 40, 90)).save(buffer, format="PNG", pnginfo=info)
    return buffer.getvalue()


def _read(data: bytes) -> tuple[dict, bytes]:
    image = Image.open(io.BytesIO(data))
    image.load()
    return dict(image.text), image.tobytes()


# ----- the chunk -----

def test_the_text_is_added_and_the_pixels_stay():
    original = _png({"prompt": '{"1": {}}'})
    tagged = pnginfo.embed(original, "a cat\nSteps: 8, Seed: 1")
    text, pixels = _read(tagged)
    assert text == {"prompt": '{"1": {}}', "parameters": "a cat\nSteps: 8, Seed: 1"}
    assert pixels == _read(original)[1]
    # No `workflow` chunk: ComfyUI still opens the image from its graph.
    assert "workflow" not in text


def test_text_outside_latin1_is_kept():
    text, _ = _read(pnginfo.embed(_png(), "猫, 1girl\nSteps: 8"))
    assert text["parameters"] == "猫, 1girl\nSteps: 8"


def test_an_earlier_text_is_replaced():
    tagged = pnginfo.embed(pnginfo.embed(_png(), "old"), "new")
    assert _read(tagged)[0] == {"parameters": "new"}


@pytest.mark.parametrize("data", [b"", b"not a png", b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\xffIHDR"])
def test_bytes_that_are_not_a_png_come_back_untouched(data):
    assert pnginfo.embed(data, "x") is data


# ----- where a file came from -----

def test_a_civitai_download_link_names_its_version():
    assert install.civitai_version_of(
        "https://civitai.com/api/download/models/3415563", "civitai.com") == 3415563
    assert install.civitai_version_of(
        "https://huggingface.co/u/r/resolve/main/a.safetensors", "huggingface.co") is None


def test_the_source_of_a_file_is_remembered(tmp_path):
    data, models = tmp_path / "data", tmp_path / "models"
    assert sources.civitai_version(data, "loras", "neon.safetensors") is None
    sources.record(data, "loras", "neon.safetensors", civitai_version=42, size=3)
    assert sources.civitai_version(data, "loras", "neon.safetensors") == 42
    assert sources.civitai_version(data, "loras", "other.safetensors") is None
    # On a shared disk, a file of that name and another size is another file.
    (models / "loras").mkdir(parents=True)
    (models / "loras" / "neon.safetensors").write_bytes(b"abc")
    assert sources.civitai_version(data, "loras", "neon.safetensors", models_dir=models) == 42
    (models / "loras" / "neon.safetensors").write_bytes(b"abcdef")
    assert sources.civitai_version(data, "loras", "neon.safetensors", models_dir=models) is None


@pytest.mark.asyncio
async def test_install_file_records_a_civitai_download(monkeypatch, tmp_path):
    models = tmp_path / "comfy-models"
    (models / "loras").mkdir(parents=True)
    monkeypatch.setenv("ARTHOUSE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("ARTHOUSE_COMFYUI_MODELS_DIR", str(models))
    monkeypatch.setattr(server, "_settings", None)
    monkeypatch.setattr(server, "_packages", None)

    class Client:
        async def model_files(self, folder):
            return ["neon.safetensors"]

    def fake_install(url, folder, **kwargs):
        (folder / "neon.safetensors").write_bytes(b"abc")
        return install.Installed(name="neon.safetensors", path=folder / "neon.safetensors",
                                 size=3, civitai_version=install.civitai_version_of(
                                     url, "civitai.com"))

    monkeypatch.setattr(server, "_client", lambda: Client())
    monkeypatch.setattr(server.install_mod, "install", fake_install)
    report = json.loads(await server.install_file("https://civitai.com/api/download/models/42"))
    assert report["status"] == "installed", report
    lookup = server._civitai_lookup(server.package())
    assert lookup("loras", "neon.safetensors") == 42
    # The package's own default model is known without any download.
    assert lookup("diffusion_models", DEFAULT_MODEL) == DEFAULT_VERSION
    assert lookup("loras", "other.safetensors") is None


def _civitai(known: dict[str, int], seen: list[str]):
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "civitai.com" and "authorization" not in request.headers
        sha = request.url.path.rsplit("/", 1)[1]
        seen.append(sha)
        if sha in known:
            return httpx.Response(200, json={"id": known[sha], "modelId": 1})
        return httpx.Response(404, json={"error": "Model not found"})
    return httpx.MockTransport(handler)


def test_a_file_already_on_the_disk_is_identified_by_its_hash(tmp_path):
    import hashlib
    data, models = tmp_path / "data", tmp_path / "models"
    (models / "loras").mkdir(parents=True)
    (models / "loras" / "old.safetensors").write_bytes(b"old lora")
    (models / "loras" / "mine.safetensors").write_bytes(b"trained at home")
    seen: list[str] = []
    transport = _civitai({hashlib.sha256(b"old lora").hexdigest(): 77}, seen)

    assert not sources.is_known(data, "loras", "old.safetensors", models_dir=models)
    assert sources.identify(data, models, "loras", "old.safetensors", transport=transport) == 77
    assert sources.civitai_version(data, "loras", "old.safetensors", models_dir=models) == 77
    # A file Civitai does not know is an answer too: it is not asked about again.
    assert sources.identify(data, models, "loras", "mine.safetensors", transport=transport) is None
    assert sources.is_known(data, "loras", "mine.safetensors", models_dir=models)
    assert sources.civitai_version(data, "loras", "mine.safetensors", models_dir=models) is None
    assert len(seen) == 2
    # Another file under the same name is not that file.
    (models / "loras" / "old.safetensors").write_bytes(b"replaced")
    assert not sources.is_known(data, "loras", "old.safetensors", models_dir=models)
    # Nothing outside the folder is read.
    (models / "secret.safetensors").write_bytes(b"x")
    assert sources.identify(data, models, "loras", "../secret.safetensors",
                            transport=transport) is None
    assert len(seen) == 2


def test_when_civitai_cannot_be_reached_nothing_is_recorded(tmp_path):
    data, models = tmp_path / "data", tmp_path / "models"
    (models / "loras").mkdir(parents=True)
    (models / "loras" / "old.safetensors").write_bytes(b"old lora")
    for answer in (httpx.Response(503), httpx.Response(200, text="<html>")):
        transport = httpx.MockTransport(lambda request, answer=answer: answer)
        assert sources.identify(data, models, "loras", "old.safetensors",
                                transport=transport) is None
    assert not sources.is_known(data, "loras", "old.safetensors", models_dir=models)


@pytest.mark.asyncio
async def test_a_render_looks_up_only_the_files_it_knows_nothing_of(monkeypatch, tmp_path):
    models = tmp_path / "comfy-models"
    for folder in ("loras", "diffusion_models"):
        (models / folder).mkdir(parents=True)
    (models / "loras" / "old.safetensors").write_bytes(b"old lora")
    (models / "diffusion_models" / DEFAULT_MODEL).write_bytes(b"model")
    monkeypatch.setenv("ARTHOUSE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("ARTHOUSE_COMFYUI_MODELS_DIR", str(models))
    monkeypatch.setattr(server, "_settings", None)
    monkeypatch.setattr(server, "_packages", None)
    asked: list[tuple[str, str]] = []

    def fake_identify(data_dir, models_dir, folder, name, path=None):
        assert path == models / folder / name
        asked.append((folder, name))
        sources.record(data_dir, folder, name, civitai_version=77, size=8)
        return 77

    monkeypatch.setattr(server.sources, "identify", fake_identify)
    pkg = server.package()
    params = {"model": DEFAULT_MODEL, "loras": [{"name": "old.safetensors", "strength": 0.5}]}
    server._identify_files(pkg, params)
    await server._settle()
    assert asked == [("loras", "old.safetensors")]      # the package names its own model
    assert server._civitai_lookup(pkg)("loras", "old.safetensors") == 77
    server._identify_files(pkg, params)
    await server._settle()
    assert len(asked) == 1 and not server._identifying


def test_the_anima_package_names_its_models_on_civitai():
    entry = load_package(ANIMA).library["model"]
    assert entry.civitai_versions[DEFAULT_MODEL] == DEFAULT_VERSION
    assert entry.civitai_versions["anima-base-v1.0.safetensors"] == 2945208
    assert entry.civitai_versions["anima-turbo-v1.2b.safetensors"] == 3499121


# ----- a render -----

class FakeComfy:
    def __init__(self) -> None:
        self.submitted: list[dict] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/api/prompt":
            self.submitted.append(json.loads(request.content))
            return httpx.Response(200, json={"prompt_id": "pid-1", "node_errors": {}})
        if path == "/api/history/pid-1":
            return httpx.Response(200, json={"pid-1": {
                "status": {"status_str": "success", "completed": True},
                "outputs": {"9": {"images": [
                    {"filename": "arthouse_00001_.png", "subfolder": "", "type": "output"}]}}}})
        if path == "/api/view":
            return httpx.Response(200, content=_png({"prompt": "{}"}))
        return httpx.Response(404)


def _lookup(known: dict[tuple[str, str], int]):
    return lambda folder, name: known.get((folder, name))


async def _render(tmp_path, known, *, saved: bytes | None = None, tagging=None, **kwargs):
    client = ComfyClient("http://comfy.test", transport=httpx.MockTransport(FakeComfy()))
    gens, images = tmp_path / "generations", tmp_path / "images"
    pkg = load_package(ANIMA)
    gen = await gen_mod.start(client, pkg, gens, prompt="1girl, solo",
                              negative_prompt="blurry", seed=7, **kwargs)
    assert gen.parameters is None
    elsewhere, output = tmp_path / "elsewhere", tmp_path / "output"
    elsewhere.mkdir()
    output.mkdir()
    (output / "arthouse_00001_.png").write_bytes(_png({"prompt": "{}"}) if saved is None
                                                 else saved)
    tagging = tagging or {"pkg": pkg, "civitai_version": _lookup(known),
                          "output_dirs": (elsewhere, output)}
    gen = await gen_mod.finish(client, gen, gens, images, timeout=5.0, poll=0.0, **tagging)
    return gen, output / "arthouse_00001_.png"


@pytest.mark.asyncio
async def test_an_image_names_the_civitai_resources_it_used(tmp_path):
    known = {("diffusion_models", DEFAULT_MODEL): DEFAULT_VERSION,
             ("loras", "neon.safetensors"): 42}
    gen, in_output = await _render(tmp_path, known, params={
        "loras": [{"name": "neon.safetensors", "strength": 0.8},
                  {"name": "unknown.safetensors", "strength": 1.0}]})

    assert gen.parameters == (
        "1girl, solo\n"
        "Negative prompt: blurry\n"
        "Steps: 8, Sampler: euler, Schedule type: simple, CFG scale: 1.0, Seed: 7, "
        "Size: 896x1152, Model: anima-turbo-v1.2b, workflow: txt2img, Civitai resources: "
        '[{"type":"checkpoint","modelVersionId":3499121},'
        '{"type":"lora","weight":0.8,"modelVersionId":42}]')
    # arthouse's copy and the file ComfyUI saved carry the same text, next to the graph.
    for path in (gen.images[0], in_output):
        text, _ = _read(Path(path).read_bytes())
        assert text == {"prompt": "{}", "parameters": gen.parameters}


    assert gen.outputs == [{"filename": "arthouse_00001_.png", "subfolder": "",
                            "type": "output"}]


@pytest.mark.asyncio
async def test_an_image_with_no_known_resource_still_carries_its_settings(tmp_path):
    gen, in_output = await _render(tmp_path, {})
    assert gen.parameters == (
        "1girl, solo\n"
        "Negative prompt: blurry\n"
        "Steps: 8, Sampler: euler, Schedule type: simple, CFG scale: 1.0, Seed: 7, "
        "Size: 896x1152, Model: anima-turbo-v1.2b, workflow: txt2img")
    assert Path(gen.images[0]).read_bytes() == in_output.read_bytes()


@pytest.mark.asyncio
async def test_another_file_of_that_name_in_the_output_folder_is_left_alone(tmp_path):
    other = _png({"prompt": '{"another": "graph"}'})
    gen, in_output = await _render(tmp_path, {}, saved=other)
    assert gen.parameters and _read(Path(gen.images[0]).read_bytes())[0]["parameters"]
    assert in_output.read_bytes() == other


def test_the_model_name_is_the_file_name_without_folder_or_extension():
    pkg = load_package(ANIMA)
    assert pnginfo.model_name(pkg, {"model": "sub\\anima, v2.safetensors"}) == "anima v2"
    assert pnginfo.model_name(pkg, {"loras": [{"name": "a.safetensors"}]}) is None


def test_two_files_that_differ_only_in_their_text_are_the_same_image():
    plain = _png({"prompt": "{}"})
    assert pnginfo.same_image(plain, pnginfo.embed(plain, "a"))
    assert pnginfo.same_image(pnginfo.embed(plain, "b"), pnginfo.embed(plain, "a"))
    assert pnginfo.strip(pnginfo.embed(plain, "a")) == plain
    assert not pnginfo.same_image(plain, _png({"prompt": "{ }"}))
    assert not pnginfo.same_image(b"not a png", b"not a png")


@pytest.mark.asyncio
async def test_an_image_saved_before_a_lookup_ended_is_tagged_again(tmp_path):
    known: dict[tuple[str, str], int] = {}
    gen, in_output = await _render(tmp_path, known, params={
        "loras": [{"name": "neon.safetensors", "strength": 0.8}]})
    assert "Civitai resources" not in gen.parameters
    known[("loras", "neon.safetensors")] = 42
    text = pnginfo.parameters_text(
        load_package(ANIMA), gen.sampler, prompt=gen.prompt,
        negative_prompt=gen.negative_prompt, seed=gen.seed, width=gen.width,
        height=gen.height, params=gen.params, lookup=_lookup(known))
    assert gen_mod.retag(gen, text, (tmp_path / "output",))
    for path in (gen.images[0], in_output):
        assert _read(Path(path).read_bytes())[0]["parameters"] == text
    assert '"modelVersionId":42' in text


@pytest.mark.asyncio
async def test_a_file_outside_the_output_folder_is_never_written(tmp_path):
    outside = tmp_path / "secret.png"
    outside.write_bytes(b"keep")
    ref = {"filename": "../secret.png", "type": "output"}
    assert not gen_mod.rewrite_output((tmp_path / "output",), ref, b"new")
    (tmp_path / "output").mkdir()
    assert not gen_mod.rewrite_output((tmp_path / "output",), ref, b"new")
    assert outside.read_bytes() == b"keep"


def test_a_file_civitai_did_not_know_is_asked_about_again_a_week_later(tmp_path, monkeypatch):
    data, models = tmp_path / "data", tmp_path / "models"
    (models / "loras").mkdir(parents=True)
    (models / "loras" / "mine.safetensors").write_bytes(b"trained at home")
    transport = _civitai({}, [])
    assert sources.identify(data, models, "loras", "mine.safetensors", transport=transport) is None
    assert sources.is_known(data, "loras", "mine.safetensors", models_dir=models)
    later = sources.time.time() + sources.UNKNOWN_FOR + 1
    monkeypatch.setattr(sources.time, "time", lambda: later)
    assert not sources.is_known(data, "loras", "mine.safetensors", models_dir=models)


@pytest.mark.asyncio
async def test_a_lookup_that_ends_after_the_render_tags_its_image(monkeypatch, tmp_path):
    import threading

    models, output = tmp_path / "comfy-models", tmp_path / "output"
    (models / "loras").mkdir(parents=True)
    (models / "loras" / "slow.safetensors").write_bytes(b"slow lora")
    monkeypatch.setenv("ARTHOUSE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("ARTHOUSE_COMFYUI_MODELS_DIR", str(models))
    monkeypatch.setenv("ARTHOUSE_COMFYUI_OUTPUT_DIR", str(output))
    monkeypatch.setattr(server, "_settings", None)
    monkeypatch.setattr(server, "_packages", None)
    monkeypatch.setattr(server, "IDENTIFY_GRACE", 0.05)
    release = threading.Event()

    def slow_identify(data_dir, models_dir, folder, name, path=None):
        release.wait(5)
        sources.record(data_dir, folder, name, civitai_version=99, size=9)
        return 99

    monkeypatch.setattr(server.sources, "identify", slow_identify)
    pkg = server.package()
    cfg = server.settings()
    params = {"loras": [{"name": "slow.safetensors", "strength": 0.6}]}
    server._identify_files(pkg, params)
    tagging = server._tagging(pkg)
    client = ComfyClient("http://comfy.test", transport=httpx.MockTransport(FakeComfy()))
    gen = await gen_mod.start(client, pkg, cfg.generations_dir, prompt="1girl",
                              seed=7, params=params)
    output.mkdir()
    (output / "arthouse_00001_.png").write_bytes(_png({"prompt": "{}"}))
    gen = await gen_mod.finish(client, gen, cfg.generations_dir, cfg.images_dir,
                               timeout=5.0, poll=0.0, **tagging)
    assert gen.status == "done" and "Civitai resources" in gen.parameters
    assert '"modelVersionId":99' not in gen.parameters
    assert server._waiting_tags == {("loras", "slow.safetensors"): {gen.id}}

    release.set()
    await server._settle()
    await asyncio.sleep(0)
    await asyncio.gather(*server._background)
    saved = gen_mod.load_generation(cfg.generations_dir, gen.id)
    assert '"modelVersionId":99' in saved.parameters
    for path in (saved.images[0], output / "arthouse_00001_.png"):
        assert _read(Path(path).read_bytes())[0]["parameters"] == saved.parameters
    assert not server._waiting_tags


def test_a_file_asked_about_again_is_not_read_again(tmp_path, monkeypatch):
    data, models = tmp_path / "data", tmp_path / "models"
    (models / "unet").mkdir(parents=True)
    path = models / "unet" / "mine.safetensors"
    path.write_bytes(b"trained at home")
    seen: list[str] = []
    transport = _civitai({}, seen)
    assert sources.identify(data, models, "diffusion_models", "mine.safetensors", path=path,
                            transport=transport) is None
    # The record follows the file where it was read, not models/diffusion_models.
    assert sources.is_known(data, "diffusion_models", "mine.safetensors", models_dir=models)
    later = sources.time.time() + sources.UNKNOWN_FOR + 1
    monkeypatch.setattr(sources.time, "time", lambda: later)
    monkeypatch.setattr(sources.hashlib, "sha256", lambda: pytest.fail("read again"))
    sources.identify(data, models, "diffusion_models", "mine.safetensors", path=path,
                     transport=transport)
    assert len(seen) == 2 and seen[0] == seen[1]
