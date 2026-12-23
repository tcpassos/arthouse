"""install_file: the rules hold in code, and a download lands where list_library sees it."""
from __future__ import annotations

import asyncio
import json
import struct
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from arthouse import install, server

ONLY_PACKAGE = "anima"


def _safetensors(payload: int) -> bytes:
    header = json.dumps({"__metadata__": {"format": "pt"}}).encode()
    return struct.pack("<Q", len(header)) + header + bytes(range(256)) * (payload // 256)


class FakeHost:
    """Answers like huggingface.co: a redirect to storage that serves byte ranges."""

    def __init__(self, body: bytes, *, name="style.safetensors"):
        self.body = body
        self.name = name
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.url.host == "huggingface.co":
            return httpx.Response(302, headers={
                "location": f"https://cdn-lfs.hf.co/blob?file={self.name}"})
        assert request.url.host == "cdn-lfs.hf.co"
        rng = request.headers.get("range")
        if not rng:
            return httpx.Response(200, content=self.body)
        start, end = (int(x) for x in rng.removeprefix("bytes=").split("-"))
        end = min(end, len(self.body) - 1)
        return httpx.Response(206, content=self.body[start:end + 1], headers={
            "content-range": f"bytes {start}-{end}/{len(self.body)}"})


@pytest.fixture
def shared(monkeypatch, tmp_path):
    """arthouse with ComfyUI's models folder on the same disk, and a fake ComfyUI."""
    models = tmp_path / "comfy-models"
    (models / "loras").mkdir(parents=True)
    monkeypatch.setenv("ARTHOUSE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("ARTHOUSE_COMFYUI_MODELS_DIR", str(models))
    monkeypatch.setattr(server, "_settings", None)
    monkeypatch.setattr(server, "_packages", None)

    class Client:
        async def model_files(self, folder):
            return sorted(p.name for p in (models / folder).iterdir()
                          if p.suffix == ".safetensors")

    monkeypatch.setattr(server, "_client", lambda: Client())
    return models


def _use(monkeypatch, host: FakeHost):
    real = install.install
    monkeypatch.setattr(install, "install",
                        lambda *a, **kw: real(*a, transport=httpx.MockTransport(host), **kw))
    monkeypatch.setattr(server.install_mod, "install", install.install)


@pytest.mark.asyncio
async def test_a_download_lands_in_the_kind_folder_and_is_listed(shared, monkeypatch):
    monkeypatch.setattr(install, "PIECE", 1024)   # force several parallel ranges
    monkeypatch.setenv("HF_TOKEN", "hf_secret")
    body = _safetensors(64 * 1024)
    host = FakeHost(body)
    _use(monkeypatch, host)

    report = json.loads(await server.install_file(
        "https://huggingface.co/u/r/resolve/main/My%20Style.safetensors"))
    assert report["status"] == "installed", report
    assert report["file"] == "My_Style.safetensors" and report["listed"] is True
    assert (shared / "loras" / "My_Style.safetensors").read_bytes() == body
    assert not [p for p in (shared / "loras").iterdir() if p.name.endswith(".part")]

    ranged = [r for r in host.requests if r.url.host == "cdn-lfs.hf.co"]
    assert len(ranged) > 2
    assert all("authorization" not in r.headers for r in ranged)
    assert host.requests[0].headers["authorization"] == "Bearer hf_secret"

    listed = json.loads(await server.list_library("lora"))
    assert "My_Style.safetensors" in listed["files"]


@pytest.mark.asyncio
async def test_with_a_scratch_disk_the_pieces_are_written_there_and_the_file_copied(
        shared, monkeypatch, tmp_path):
    """Models on an object store (a Runpod global volume): the pieces never touch it."""
    monkeypatch.setattr(install, "PIECE", 1024)
    scratch = tmp_path / "scratch"
    monkeypatch.setenv("ARTHOUSE_SCRATCH_DIR", str(scratch))
    monkeypatch.setattr(server, "_settings", None)
    body = _safetensors(64 * 1024)
    seen: list = []
    real_fetch = install._fetch

    def watch(client, probe, part):
        seen.append(part)
        return real_fetch(client, probe, part)

    monkeypatch.setattr(install, "_fetch", watch)
    _use(monkeypatch, FakeHost(body))

    report = json.loads(await server.install_file(
        "https://huggingface.co/u/r/resolve/main/style.safetensors"))
    assert report["status"] == "installed", report
    assert seen and seen[0].parent == scratch
    assert (shared / "loras" / "style.safetensors").read_bytes() == body
    assert not list(scratch.iterdir())
    assert not [p for p in (shared / "loras").iterdir() if p.name.endswith(".part")]


def test_a_copy_that_fails_leaves_nothing_behind(tmp_path, monkeypatch):
    folder, scratch = tmp_path / "loras", tmp_path / "scratch"
    folder.mkdir()
    scratch.mkdir()
    part = scratch / ".a.safetensors.1234.part"
    part.write_bytes(b"x" * 100)

    def broken(src, dst):
        Path(dst).write_bytes(b"half")
        raise OSError("disk full")

    monkeypatch.setattr(install.shutil, "copyfile", broken)
    with pytest.raises(OSError):
        install._land(part, folder / "a.safetensors")
    assert list(folder.iterdir()) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("url", [
    "https://example.com/a.safetensors",
    "https://huggingface.co.evil.com/a.safetensors",
    "http://huggingface.co/a.safetensors",
    "https://user:pw@civitai.com/a.safetensors",
])
async def test_a_host_outside_the_list_is_refused(shared, monkeypatch, url):
    host = FakeHost(_safetensors(1024))
    _use(monkeypatch, host)
    report = json.loads(await server.install_file(url))
    assert report["status"] == "refused"
    assert host.requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize("url, name", [
    ("https://huggingface.co/u/r/resolve/main/model.ckpt", None),
    ("https://huggingface.co/u/r/resolve/main/a.safetensors", "evil.pt"),
])
async def test_an_extension_other_than_safetensors_is_refused(shared, monkeypatch, url, name):
    host = FakeHost(_safetensors(1024), name="model.ckpt")
    _use(monkeypatch, host)
    report = json.loads(await server.install_file(url, name=name))
    assert report["status"] == "refused" and ".safetensors" in report["error"]
    assert list((shared / "loras").iterdir()) == []


@pytest.mark.asyncio
async def test_an_existing_file_is_never_replaced(shared, monkeypatch):
    existing = shared / "loras" / "style.safetensors"
    existing.write_bytes(b"keep me")
    host = FakeHost(_safetensors(1024))
    _use(monkeypatch, host)
    report = json.loads(await server.install_file(
        "https://huggingface.co/u/r/resolve/main/style.safetensors"))
    assert report["status"] == "refused" and "already exists" in report["error"]
    assert existing.read_bytes() == b"keep me"
    assert host.requests == []


@pytest.mark.asyncio
async def test_a_file_that_is_not_safetensors_is_discarded(shared, monkeypatch):
    host = FakeHost(b"<html>login</html>" * 10)
    _use(monkeypatch, host)
    report = json.loads(await server.install_file(
        "https://huggingface.co/u/r/resolve/main/style.safetensors"))
    assert report["status"] == "refused" and "not a safetensors" in report["error"]
    assert list((shared / "loras").iterdir()) == []


@pytest.mark.asyncio
async def test_a_file_over_the_limit_is_refused_before_download(shared, monkeypatch):
    monkeypatch.setenv("ARTHOUSE_INSTALL_MAX_MB", "1")
    monkeypatch.setattr(server, "_settings", None)
    host = FakeHost(_safetensors(2 * 2**20))
    _use(monkeypatch, host)
    report = json.loads(await server.install_file(
        "https://huggingface.co/u/r/resolve/main/style.safetensors"))
    assert report["status"] == "refused" and "limit" in report["error"]
    assert len(host.requests) == 2      # the redirect and the one-byte probe
    assert list((shared / "loras").iterdir()) == []


@pytest.mark.asyncio
async def test_without_a_shared_disk_the_tool_says_why(monkeypatch, tmp_path):
    monkeypatch.delenv("ARTHOUSE_COMFYUI_MODELS_DIR", raising=False)
    monkeypatch.setenv("ARTHOUSE_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(server, "_settings", None)
    report = json.loads(await server.install_file(
        "https://huggingface.co/u/r/resolve/main/style.safetensors"))
    assert report["status"] == "not_applicable"
    assert "ARTHOUSE_COMFYUI_MODELS_DIR" in report["reason"]


@pytest.mark.asyncio
async def test_an_unknown_kind_is_an_error(shared):
    report = json.loads(await server.install_file(
        "https://huggingface.co/u/r/resolve/main/style.safetensors", kind="checkpoint"))
    assert report["status"] == "error" and "lora" in report["error"]


def test_names_are_sanitized():
    assert install.sanitize_name("../../etc/x y!.safetensors") == "x_y.safetensors"
    assert install.sanitize_name("a\\b\\c.SAFETENSORS") == "c.safetensors"
    with pytest.raises(install.InstallError):
        install.sanitize_name("...safetensors")


def test_civitai_name_comes_from_content_disposition(tmp_path):
    body = _safetensors(1024)

    def handler(request):
        return httpx.Response(206 if "range" in request.headers else 200,
                              content=body[:1] if request.headers.get("range") == "bytes=0-0"
                              else body, headers={
                                  "content-range": f"bytes 0-0/{len(body)}",
                                  "content-disposition": 'attachment; filename="Neon Glow.safetensors"'})

    def full(request):
        if request.headers.get("range") == "bytes=0-0":
            return handler(request)
        start, end = (int(x) for x in request.headers["range"][6:].split("-"))
        return httpx.Response(206, content=body[start:end + 1],
                              headers={"content-range": f"bytes {start}-{end}/{len(body)}"})

    done = install.install("https://civitai.com/api/download/models/123", tmp_path,
                           name=None, max_bytes=2**30, transport=httpx.MockTransport(full))
    assert done.name == "Neon_Glow.safetensors"
    assert done.civitai_version == 123
    assert (tmp_path / done.name).read_bytes() == body


# ----- model versions: same-family check, use_file, and renders that follow it -----

DEFAULT_MODEL = "anima-turbo-v1.2b.safetensors"


def _model(layout: dict[str, list[int]], payload: int = 4096) -> bytes:
    tensors, offset = {}, 0
    for name, shape in layout.items():
        tensors[name] = {"dtype": "F16", "shape": shape, "data_offsets": [offset, offset + 2]}
        offset += 2
    header = json.dumps({"__metadata__": {"format": "pt"}, **tensors}).encode()
    return struct.pack("<Q", len(header)) + header + bytes(payload)


ANIMA = {f"blocks.{i}.attn.weight": [64, 64] for i in range(20)}
OTHER = {f"down.{i}.conv.weight": [32, 3, 3, 3] for i in range(20)}


@pytest.fixture
def with_default_model(shared):
    (shared / "diffusion_models").mkdir()
    (shared / "diffusion_models" / DEFAULT_MODEL).write_bytes(_model(ANIMA))
    return shared


@pytest.mark.asyncio
async def test_a_new_version_of_the_model_is_installed(with_default_model, monkeypatch):
    body = _model({**ANIMA, "extra.bias": [64]})
    _use(monkeypatch, FakeHost(body, name="anima-v2.safetensors"))
    report = json.loads(await server.install_file(
        "https://huggingface.co/u/r/resolve/main/anima-v2.safetensors", kind="model"))
    assert report["status"] == "installed", report
    assert report["checked_against"] == DEFAULT_MODEL
    # Installing is not switching: use_file only when the person asked for it.
    assert "use_file" in report["next"] and not report["next"].startswith("Call")
    assert report["next"].startswith("Installed; nothing else to do now")


@pytest.mark.asyncio
async def test_a_model_of_another_family_is_refused(with_default_model, monkeypatch):
    _use(monkeypatch, FakeHost(_model(OTHER), name="sdxl.safetensors"))
    report = json.loads(await server.install_file(
        "https://huggingface.co/u/r/resolve/main/sdxl.safetensors", kind="model"))
    assert report["status"] == "refused" and DEFAULT_MODEL in report["error"]
    assert sorted(p.name for p in (with_default_model / "diffusion_models").iterdir()) == [DEFAULT_MODEL]


def test_same_family_tolerates_a_few_changes():
    ref = {"__metadata__": {}, **{k: {"shape": v} for k, v in ANIMA.items()}}
    near = dict(ref)
    near.pop("blocks.0.attn.weight")
    install.check_same_family(near, ref, "ref")             # 19 of 20 still match
    with pytest.raises(install.InstallError):
        install.check_same_family({k: {"shape": [1]} for k in ANIMA}, ref, "ref")


@pytest.mark.asyncio
async def test_use_file_makes_every_render_use_the_file(with_default_model, monkeypatch):
    (with_default_model / "diffusion_models" / "anima-v2.safetensors").write_bytes(_model(ANIMA))
    seen: list[dict] = []

    async def fake_start(client, pkg, gens, **kw):
        seen.append(kw["params"] or {})
        raise server.RenderInputError("stop here")

    monkeypatch.setattr(server.gen_mod, "start", fake_start)

    missing = json.loads(await server.use_file("model", "nope.safetensors"))
    assert missing["status"] == "error"
    assert json.loads(await server.use_file("lora", "x.safetensors"))["status"] == "error"

    chosen = json.loads(await server.use_file("model", "anima-v2.safetensors"))
    assert chosen["status"] == "ok" and chosen["in_use"] == "anima-v2.safetensors"
    assert "in use: `anima-v2.safetensors`" in await server.get_guide()

    await server.render("a lighthouse")
    await server.render("a lighthouse", params={"model": DEFAULT_MODEL, "steps": 12})
    assert seen[0] == {"model": "anima-v2.safetensors"}
    assert seen[1] == {"model": DEFAULT_MODEL, "steps": 12}     # explicit params win

    reset = json.loads(await server.use_file("model"))
    assert reset["in_use"] == DEFAULT_MODEL
    await server.render("a lighthouse")
    assert seen[2] == {}
    assert "in use:" not in await server.get_guide()


def test_same_family_reads_past_packed_weights():
    """A 6 bit file (w6a8) and an 8 bit one of the same model, either way round."""
    layers = [f"blocks.{i}.attn.qkv_proj" for i in range(8)]
    whole = {f"{x}.{k}": {"shape": v} for x in layers
             for k, v in (("weight", [21504, 5376]), ("weight_scale", [21504, 1]))}
    packed = {f"{x}.{k}": {"shape": v} for x in layers
              for k, v in (("weight", [21504, 4032]), ("weight_s_rel", [21504, 168]),
                           ("weight_s_channel", [21504]))}
    install.check_same_family(whole, packed, "ref")
    install.check_same_family(packed, whole, "ref")
    other = {k: {"shape": [9216, 5376]} for k in whole}
    with pytest.raises(install.InstallError):
        install.check_same_family(other, packed, "ref")


def test_same_family_ignores_the_prefix_the_weights_were_saved_under():
    ref = {f"model.diffusion_model.{k}": {"shape": v} for k, v in ANIMA.items()}
    other_prefix = {f"net.{k}": {"shape": v} for k, v in ANIMA.items()}
    install.check_same_family(other_prefix, ref, "ref")
    # A full checkpoint: the diffusion model plus a VAE that is not compared.
    full = {**ref, **{f"first_stage_model.{i}.weight": {"shape": [4]} for i in range(15)}}
    install.check_same_family(full, ref, "ref")


def test_a_larger_variant_of_the_model_is_accepted():
    """A fine-tune with more blocks of the same kind: ComfyUI counts them from the file."""
    ref = {f"model.diffusion_model.{k}": {"shape": v} for k, v in ANIMA.items()}
    deeper = {**{f"net.{k}": {"shape": v} for k, v in ANIMA.items()},
              **{f"net.blocks.{i}.attn.weight": {"shape": [64, 64]} for i in range(28, 40)}}
    install.check_same_family(deeper, ref, "ref")


@pytest.mark.asyncio
async def test_a_model_of_another_family_is_refused_before_it_is_downloaded(
        with_default_model, monkeypatch):
    monkeypatch.setattr(install, "PIECE", 1024)
    body = _model(OTHER, payload=64 * 1024)
    host = FakeHost(body, name="sdxl.safetensors")
    _use(monkeypatch, host)
    report = json.loads(await server.install_file(
        "https://huggingface.co/u/r/resolve/main/sdxl.safetensors", kind="model"))
    assert report["status"] == "refused" and DEFAULT_MODEL in report["error"]
    (header_len,) = struct.unpack("<Q", body[:8])
    ends = [int(r.headers["range"].split("-")[1]) for r in host.requests if "range" in r.headers]
    assert max(ends) < 8 + header_len          # the header was read, the weights were not


def test_a_civitai_page_link_with_a_version_becomes_its_download_link():
    page = "https://civitai.com/models/2026594/miaomiao-realskin?modelVersionId=3415563"
    assert install.resolve_page_link(page, "civitai.com") ==         "https://civitai.com/api/download/models/3415563"
    direct = "https://civitai.com/api/download/models/3415563"
    assert install.resolve_page_link(direct, "civitai.com") == direct
    # civitai.red is the same site with the mature models shown: a link stays on its host.
    red = "https://civitai.red/models/2026594/miaomiao-realskin?modelVersionId=3415563"
    assert install.resolve_page_link(red, "civitai.red") ==         "https://civitai.red/api/download/models/3415563"
    assert install.civitai_version_of(
        "https://civitai.red/api/download/models/3415563", "civitai.red") == 3415563
    assert install.ALLOWED_HOSTS["civitai.red"] == "civitai"
    hf = "https://huggingface.co/u/models/resolve/main/a.safetensors"
    assert install.resolve_page_link(hf, "huggingface.co") == hf
    with pytest.raises(install.InstallError, match="several versions"):
        install.resolve_page_link("https://civitai.com/models/2026594/miaomiao-realskin", "civitai.com")
    with pytest.raises(install.InstallError, match="several versions"):
        install.resolve_page_link("https://civitai.com/models/2026594", "civitai.com")


# ----- connections that break or turn slow -----

class _Dripping(httpx.SyncByteStream):
    """A body that arrives in small chunks with a pause between them."""

    def __init__(self, data: bytes, pause: float):
        self.data, self.pause = data, pause

    def __iter__(self):
        import time
        for i in range(0, len(self.data), 64):
            yield self.data[i:i + 64]
            time.sleep(self.pause)


def _ranged(body: bytes, answer):
    """A host that answers the probe itself and hands every other range to `answer`."""
    def handler(request):
        start, end = (int(x) for x in request.headers["range"][6:].split("-"))
        headers = {"content-range": f"bytes {start}-{end}/{len(body)}"}
        if (start, end) == (0, 0):
            return httpx.Response(206, content=body[:1], headers=headers)
        return answer(start, end, headers)
    return handler


def test_a_connection_that_closes_early_goes_on_from_where_it_stopped(tmp_path, monkeypatch):
    monkeypatch.setattr(install, "PIECE", 1024)
    body = _safetensors(16 * 1024)

    def half(start, end, headers):          # every answer stops halfway
        stop = start + max(1, (end - start + 1) // 2)
        return httpx.Response(206, content=body[start:stop], headers=headers)

    done = install.install("https://huggingface.co/u/r/resolve/main/a.safetensors", tmp_path,
                           name=None, max_bytes=2**30,
                           transport=httpx.MockTransport(_ranged(body, half)))
    assert (tmp_path / done.name).read_bytes() == body


def test_a_slow_connection_is_dropped_and_the_piece_finishes_on_another(tmp_path, monkeypatch):
    monkeypatch.setattr(install, "PIECE", 4096)
    monkeypatch.setattr(install, "SLOW_WINDOW", 0.05)
    monkeypatch.setattr(install, "SLOW_RATE", 10**9)
    body = _safetensors(16 * 1024)
    seen: set[int] = set()
    slow = []

    def answer(start, end, headers):
        piece = start // 4096
        if piece >= 1 and piece not in seen:           # first try at a piece: a trickle
            seen.add(piece)
            slow.append(piece)
            return httpx.Response(206, stream=_Dripping(body[start:end + 1], 0.03),
                                  headers=headers)
        return httpx.Response(206, content=body[start:end + 1], headers=headers)

    done = install.install("https://huggingface.co/u/r/resolve/main/a.safetensors", tmp_path,
                           name=None, max_bytes=2**30,
                           transport=httpx.MockTransport(_ranged(body, answer)))
    assert slow and (tmp_path / done.name).read_bytes() == body


def test_a_host_that_sends_nothing_fails_instead_of_waiting_forever(tmp_path, monkeypatch):
    monkeypatch.setattr(install, "PIECE", 1024)
    body = _safetensors(16 * 1024)
    (header_len,) = struct.unpack("<Q", body[:8])

    def answer(start, end, headers):
        if end < 8 + header_len:                        # the header can be read
            return httpx.Response(206, content=body[start:end + 1], headers=headers)
        return httpx.Response(206, content=b"", headers=headers)

    with pytest.raises(install.InstallError, match="download failed"):
        install.install("https://huggingface.co/u/r/resolve/main/a.safetensors", tmp_path,
                        name=None, max_bytes=2**30,
                        transport=httpx.MockTransport(_ranged(body, answer)))
    assert not list(tmp_path.glob("*.safetensors")) and not list(tmp_path.glob(".*.part"))


@pytest.mark.asyncio
async def test_a_lora_for_a_video_package_says_when_its_other_half_is_missing(shared, monkeypatch):
    from arthouse.settings import PROJECT_ROOT
    monkeypatch.setenv("ARTHOUSE_MODELS_DIR", str(PROJECT_ROOT / "models"))
    monkeypatch.setattr(server, "_settings", None)
    monkeypatch.setattr(server, "_packages", None)
    _use(monkeypatch, FakeHost(_safetensors(4096)))
    url = "https://huggingface.co/u/r/resolve/main/anime_high.safetensors"
    report = json.loads(await server.install_file(url, kind="lora", package="wan22"))
    assert report["status"] == "installed", report
    assert report["package"] == "wan22"
    assert "low-noise half is not installed" in report["pair"]
    assert '{"name": "anime_high.safetensors"}' in report["next"]
    report = json.loads(await server.install_file(
        url.replace("_high", "_low"), kind="lora", package="wan22"))
    assert report["status"] == "installed" and "pair" not in report


@pytest.mark.asyncio
async def test_a_piece_the_host_was_too_busy_for_is_asked_again(shared, monkeypatch):
    monkeypatch.setattr(install, "PIECE", 1024)
    monkeypatch.setattr(install, "BUSY_PAUSE", 0.01)
    body = _safetensors(16 * 1024)

    class Busy(FakeHost):
        refused = 0

        def __call__(self, request):
            rng = request.headers.get("range", "")
            if rng.startswith("bytes=4096-") and self.refused < 3:
                self.refused += 1
                self.requests.append(request)
                return httpx.Response(429)
            return super().__call__(request)

    host = Busy(body)
    _use(monkeypatch, host)
    report = json.loads(await server.install_file(
        "https://huggingface.co/u/r/resolve/main/style.safetensors"))
    assert report["status"] == "installed", report
    assert host.refused == 3 and (shared / "loras" / "style.safetensors").read_bytes() == body


@pytest.mark.parametrize("token, status", [("hf_secret", 403), (None, 401)])
def test_a_gated_repository_names_the_page_where_its_terms_are_accepted(monkeypatch, token, status):
    if token:
        monkeypatch.setenv("HF_TOKEN", token)
    else:
        monkeypatch.delenv("HF_TOKEN", raising=False)

    def host(request):
        return httpx.Response(status, headers={"x-error-code": "GatedRepo"})

    with pytest.raises(install.InstallError) as exc:
        install.size_of("https://huggingface.co/Owner/Model-1.0/resolve/main/vae/a.safetensors",
                        transport=httpx.MockTransport(host))
    message = str(exc.value)
    assert "https://huggingface.co/Owner/Model-1.0" in message and "accept" in message
    # Without a key, asking for one may get the file: the refusal says so by its type.
    assert isinstance(exc.value, install.KeyNeeded) is (token is None)


def test_a_refusal_that_is_not_about_terms_says_nothing_of_them(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_secret")
    with pytest.raises(install.InstallError) as exc:
        install.size_of("https://huggingface.co/o/r/resolve/main/a.safetensors",
                        transport=httpx.MockTransport(lambda request: httpx.Response(403)))
    assert "terms" not in str(exc.value)


def test_a_models_folder_that_is_a_link_keeps_its_own_place(tmp_path, monkeypatch):
    """On a pod, /workspace/models may link to a global volume: custom_nodes is beside
    the link, not beside where it points."""
    elsewhere = tmp_path / "global" / "models"
    elsewhere.mkdir(parents=True)
    workspace = tmp_path / "workspace"
    (workspace / "custom_nodes").mkdir(parents=True)
    (workspace / "models").symlink_to(elsewhere)
    monkeypatch.setenv("ARTHOUSE_COMFYUI_MODELS_DIR", str(workspace / "models"))
    monkeypatch.setattr(server, "_settings", None)
    assert server.settings().comfyui_models_dir == workspace / "models"
    assert server._custom_nodes_dir() == workspace / "custom_nodes"


class KeyedHost(FakeHost):
    """huggingface.co refusing a download that comes without a key."""

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.host == "huggingface.co" and "authorization" not in request.headers:
            self.requests.append(request)
            return httpx.Response(401)
        return super().__call__(request)


@pytest.mark.asyncio
async def test_a_download_that_needs_a_key_asks_for_it_once(shared, monkeypatch):
    from arthouse import keys
    monkeypatch.delenv("HF_TOKEN", raising=False)
    _use(monkeypatch, KeyedHost(_safetensors(4096)))
    try:
        report = json.loads(await server.install_file(
            "https://huggingface.co/u/r/resolve/main/style.safetensors"))
        assert report["status"] == "refused" and report["key"]["status"] == "key_needed"
        assert report["key"]["key_page"].startswith("http://127.0.0.1:")

        class Ctx:
            client_capabilities = SimpleNamespace(elicitation=SimpleNamespace(url={}, form=None))
            request_id = "1"
            session = SimpleNamespace(send_elicit_complete=lambda *a, **k: asyncio.sleep(0))

            async def elicit_url(self, message, url, elicitation_id):
                keys.save(server.settings().data_dir, "huggingface", "hf_saved_key")
                keys.PAGE.finished("huggingface")
                return SimpleNamespace(action="accept")

        report = json.loads(await server.install_file(
            "https://huggingface.co/u/r/resolve/main/style.safetensors", ctx=Ctx()))
        assert report["status"] == "installed", report
    finally:
        keys.PAGE.close()
