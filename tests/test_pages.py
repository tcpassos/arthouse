"""The page of a file: what the server reads from it, and what reaches the chat."""
from __future__ import annotations

import io
import json
import struct

import httpx
import pytest

from arthouse import pages, server, sources, weights
from arthouse.modelpkg import ParamSpec

WAN = {
    "steps": ParamSpec(default=4, min=2, max=40),
    "cfg": ParamSpec(default=1.0, min=1, max=6),
    "shift": ParamSpec(default=5.0, min=1, max=10),
    "sampler": ParamSpec(default="euler", allowed=["euler", "uni_pc", "euler_ancestral"]),
    "scheduler": ParamSpec(default="simple", allowed=["simple", "beta", "normal"]),
    "speed_lora": ParamSpec(default=1.0, min=0, max=1.5),
}
IMAGE = {"steps": ParamSpec(default=10), "cfg": ParamSpec(default=1.0),
         "sampler": ParamSpec(default="er_sde"), "scheduler": ParamSpec(default="simple")}

SMOOTHMIX = ("<p>SmoothMix I2V v2. Steps: 6 / CFG: 1 / Euler/Simple. Do not use any extra "
             "speed-up LoRAs, this is baked in already.</p><p>Join my Discord at "
             "https://discord.gg/abc123 and support me on ko-fi.com/me 1234567890</p>")
AIO = ("You just need to use the basic ComfyUI \"Load Checkpoint\" node with these. All "
       "models are intended to use 1 CFG and 4 steps. See sampler recommendations below.\n"
       "**V10:** Euler_a/beta still seems good.")
UNDISTILLED = ("Recommended settings: 30-40 steps, CFG 3.5 to 5, shift 8, sampler UniPC "
               "with the simple scheduler. This is the full model: no speed LoRA is merged.")


def test_a_fused_checkpoint_page_gives_its_recipe_and_the_sentences_it_came_from():
    record = {"source": "civitai", "version": "v2 High", "text": pages._text(SMOOTHMIX),
              "trained_words": [], "base_model": "Wan Video 2.2 I2V-A14B"}
    out = pages.summary(record, WAN, accepted={"civitai": ["Wan Video 2.2 I2V-A14B"]})
    assert out["suggested"] == {"steps": 6, "cfg": 1.0, "sampler": "euler",
                                "scheduler": "simple", "speed_lora": 0.0}
    assert out["fits_package"] == "yes" and out["note"] == pages.NOTE
    assert "discord" not in out["excerpt"].lower() and "1234567890" not in out["excerpt"]
    assert len(out["excerpt"]) <= pages.EXCERPT_MAX and out["excerpt"].isascii()


def test_other_pages():
    values, used, _ = pages.extract(AIO, WAN)
    assert values == {"cfg": 1.0, "steps": 4, "sampler": "euler_ancestral", "scheduler": "beta"}
    assert len(used) == 2
    values, _, _ = pages.extract(UNDISTILLED, WAN)
    assert values == {"steps": 30, "cfg": 3.5, "shift": 8.0, "sampler": "uni_pc",
                      "scheduler": "simple", "speed_lora": 0.0}
    # a value outside the package's limits is dropped and said
    values, _, dropped = pages.extract("Use 60 steps.", WAN)
    assert values == {} and dropped == ["steps 60"]
    # an image model page: any of ComfyUI's samplers
    values, _, _ = pages.extract("Recommended: 28 steps, CFG 4.5, DPM++ 2M Karras", IMAGE)
    assert values == {"steps": 28, "cfg": 4.5, "sampler": "dpmpp_2m", "scheduler": "karras"}
    # "normal" or "simple" in a sentence is a word, not a scheduler
    assert "scheduler" not in pages.extract("A simple LoRA for normal people.", IMAGE)[0]


def test_what_the_author_wrote_reaches_the_chat_short_and_clean():
    words = ["anime style", "x" * 200, "see https://evil.example/now", "anime style",
             *[f"w{i}" for i in range(20)]]
    found = pages.fields(words)
    assert found[0] == "anime style" and len(found) == pages.FIELDS_MAX
    assert all(len(w) <= pages.FIELD_MAX and "http" not in w for w in found)


def test_fits_by_the_base_model_the_page_names():
    accepted = {"civitai": ["Anima"], "huggingface": ["circlestone-labs/Anima"]}
    assert pages.fits({"source": "civitai", "base_model": "Anima"}, accepted) == "yes"
    assert pages.fits({"source": "civitai", "base_model": "Illustrious"}, accepted) == "no"
    assert pages.fits({"source": "civitai", "base_model": ""}, accepted) == "unknown"
    hf = {"source": "huggingface", "base_model": ["circlestone-labs/Anima"]}
    assert pages.fits(hf, accepted) == "yes"
    # a card that names another base is not proof: cards are loose
    assert pages.fits({"source": "huggingface", "base_model": ["a/b"]}, accepted) == "unknown"


def test_the_other_half_of_a_pair_on_the_same_page():
    record = {"version": "v2.0 High Noise", "siblings": [
        {"id": 7, "name": "v1.0 Low Noise", "files": []},
        {"id": 8, "name": "v2.0 Low Noise", "files": ["x_low.safetensors"]}]}
    assert pages.sibling_half(record, "high")["id"] == 8


def _civitai_host(calls: list[str]):
    def answer(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        if request.url.path == "/api/v1/model-versions/202":
            return httpx.Response(200, json={
                "id": 202, "modelId": 20, "name": "v2 High", "baseModel": "Wan Video 2.2 I2V-A14B",
                "trainedWords": ["anime style"], "description": None,
                "model": {"name": "Anime Style", "type": "LORA"}})
        if request.url.path == "/api/v1/models/20":
            return httpx.Response(200, json={
                "id": 20, "name": "Anime Style", "description": "<p>Strength 0.8.</p>",
                "modelVersions": [{"id": 202, "name": "v2 High"},
                                  {"id": 203, "name": "v2 Low",
                                   "files": [{"name": "anime_v2_low.safetensors"}]}]})
        return httpx.Response(404)
    return answer


def test_a_civitai_page_is_read_once_and_kept(tmp_path):
    calls: list[str] = []
    transport = httpx.MockTransport(_civitai_host(calls))
    record = pages.read(tmp_path, "civitai:202", transport=transport)
    assert record["model"] == "Anime Style" and record["trained_words"] == ["anime style"]
    assert record["siblings"] == [{"id": 203, "name": "v2 Low",
                                   "files": ["anime_v2_low.safetensors"]}]
    again = pages.read(tmp_path, "civitai:202", transport=transport)
    assert again == record and len(calls) == 2  # version and model, once
    assert pages.read(tmp_path, "civitai:999", transport=transport) is None
    assert "civitai:999" not in pages.everything(tmp_path)


def test_a_hugging_face_card_gives_its_base_models(tmp_path):
    card = ("---\nlicense: apache-2.0\nbase_model:\n- Wan-AI/Wan2.2-I2V-A14B\n- not a repo\n"
            "---\n# Title\nUse 4 steps.")

    def answer(request):
        assert request.url.path == "/u/r/raw/main/README.md"
        return httpx.Response(200, text=card, headers={"content-type": "text/plain"})

    record = pages.read(tmp_path, "huggingface:u/r", transport=httpx.MockTransport(answer))
    assert record["base_model"] == ["Wan-AI/Wan2.2-I2V-A14B"] and "4 steps" in record["text"]
    assert pages.hf_repo_of("https://huggingface.co/u/r/resolve/main/a/b.safetensors") == "u/r"
    assert pages.hf_repo_of("https://civitai.com/api/download/models/1") is None


# ----- headers ------------------------------------------------------------------------

def _gguf(tensors: dict[str, tuple[int, ...]]) -> bytes:
    def string(text: str) -> bytes:
        raw = text.encode()
        return struct.pack("<Q", len(raw)) + raw
    out = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), 2)
    out += string("general.architecture") + struct.pack("<I", 8) + string("wan")
    out += string("tags") + struct.pack("<IIQ", 9, 8, 2) + string("a") + string("b")
    for name, shape in tensors.items():
        out += string(name) + struct.pack("<I", len(shape))
        out += b"".join(struct.pack("<Q", d) for d in reversed(shape))
        out += struct.pack("<IQ", 12, 0)
    return out


def test_a_gguf_header_is_read_with_its_shapes_the_right_way_round():
    raw = _gguf({"blocks.0.self_attn.q.weight": (5120, 5120),
                 "patch_embedding.weight": (5120, 36, 1, 2, 2)})
    assert weights.kind_of(raw[:16]) == "gguf"
    shapes = weights.gguf_shapes(io.BytesIO(raw))
    assert shapes["patch_embedding.weight"] == (5120, 36, 1, 2, 2)
    with pytest.raises(weights.HeaderError):
        weights.gguf_shapes(io.BytesIO(raw[:40]))
    bad = b"GGUF" + struct.pack("<IQQ", 3, 10**9, 0)
    with pytest.raises(weights.HeaderError, match="too many"):
        weights.gguf_shapes(io.BytesIO(bad))


MODEL = {f"model.diffusion_model.blocks.{i}.{part}.weight": (5120, 5120)
         for i in range(8) for part in ("self_attn.q", "self_attn.k", "ffn.0")}


def _lora(prefix: str, layers, rank=16, width=5120):
    found = {}
    for layer in layers:
        found[f"{prefix}{layer}.lora_down.weight"] = (rank, width)
        found[f"{prefix}{layer}.lora_up.weight"] = (5120, rank)
        found[f"{prefix}{layer}.alpha"] = ()
    return found


def test_a_lora_fits_the_model_whose_layers_it_changes():
    layers = [f"blocks.{i}.self_attn.q" for i in range(8)]
    assert weights.lora_fits(_lora("diffusion_model.", layers), MODEL) == "yes"
    kohya = {k.replace(".", "_", k.count(".") - 2): v
             for k, v in _lora("lora_unet_", layers).items()}
    assert weights.lora_fits(kohya, MODEL) == "yes"
    sdxl = _lora("lora_unet_", [f"input_blocks_{i}_1_proj_in" for i in range(8)])
    assert weights.lora_fits(sdxl, MODEL) == "no"
    smaller = _lora("diffusion_model.", layers, width=3072)  # same names, other size (5B)
    assert weights.lora_fits(smaller, MODEL) == "no"
    assert weights.lora_fits({}, MODEL) == "unknown"
    # names it does not read (diffusers, LyCORIS) are not a "no"
    diffusers = _lora("transformer.", [f"blocks.{i}.attn1.to_q" for i in range(8)])
    assert weights.lora_fits(diffusers, MODEL) == "unknown"
    lycoris = {k.replace(".", "_", k.count(".") - 2): v
               for k, v in _lora("lycoris_", layers).items()}
    assert weights.lora_fits(lycoris, MODEL) == "yes"
    assert weights.shapes_of_header({"a": {"shape": None}, "b": {"shape": [2, 3]},
                                     "c": {"shape": 7}}) == {"b": (2, 3)}


# ----- through the tools --------------------------------------------------------------

def _safetensors(shapes: dict[str, tuple[int, ...]]) -> bytes:
    tensors = {name: {"dtype": "F16", "shape": list(shape), "data_offsets": [0, 0]}
               for name, shape in shapes.items()}
    header = json.dumps(tensors).encode()
    return struct.pack("<Q", len(header)) + header + bytes(64)


@pytest.fixture
def pod(monkeypatch, tmp_path):
    """wan22 with ComfyUI's disk shared, its model and a few LoRAs on it."""
    models = tmp_path / "models"
    (models / "diffusion_models").mkdir(parents=True)
    (models / "loras").mkdir()
    for name in ("wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors",
                 "wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors"):
        (models / "diffusion_models" / name).write_bytes(_safetensors(MODEL))
    layers = [f"blocks.{i}.self_attn.q" for i in range(8)]
    (models / "loras" / "anime_v2_high.safetensors").write_bytes(
        _safetensors(_lora("diffusion_model.", layers)))
    (models / "loras" / "sdxl_style.safetensors").write_bytes(_safetensors(
        _lora("lora_unet_", [f"input_blocks_{i}_1_proj_in" for i in range(8)])))
    monkeypatch.setenv("ARTHOUSE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("ARTHOUSE_COMFYUI_MODELS_DIR", str(models))
    monkeypatch.setattr(server, "_settings", None)
    monkeypatch.setattr(server, "_packages", None)
    server._fit_cache.clear()
    server._shape_cache.clear()

    class Client:
        async def model_files(self, folder):
            if folder not in ("diffusion_models", "loras"):
                return []
            return sorted(p.name for p in (models / folder).iterdir())

    monkeypatch.setattr(server, "_client", lambda: Client())
    return models


@pytest.mark.asyncio
async def test_list_library_leaves_out_a_lora_of_another_model_and_details_one(pod, monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(pages, "TRANSPORT", httpx.MockTransport(_civitai_host(calls)))
    data = pod.parent / "data"
    sources.record(data, "loras", "anime_v2_high.safetensors", civitai_version=202,
                   size=(pod / "loras" / "anime_v2_high.safetensors").stat().st_size)
    out = json.loads(await server.list_library(kind="lora", package="wan22"))
    assert out["files"] == ["anime_v2_high.safetensors"] and out["other_model"] == 1
    out = json.loads(await server.list_library(kind="lora", query="anime", package="wan22"))
    detail = out["detail"]
    assert detail["fits_package"] == "yes"
    assert detail["page"]["trained_words"] == ["anime style"]
    assert detail["page"]["note"] == pages.NOTE


@pytest.mark.asyncio
async def test_use_file_takes_the_recipe_from_the_page(pod, monkeypatch):
    def answer(request):
        if request.url.path == "/api/v1/model-versions/301":
            return httpx.Response(200, json={"id": 301, "modelId": 30, "name": "v2 High",
                                             "baseModel": "Wan Video 2.2 I2V-A14B",
                                             "model": {"name": "SmoothMix"}})
        if request.url.path == "/api/v1/models/30":
            return httpx.Response(200, json={"id": 30, "description": SMOOTHMIX,
                                             "modelVersions": []})
        return httpx.Response(404)

    monkeypatch.setattr(pages, "TRANSPORT", httpx.MockTransport(answer))
    for half in ("High", "Low"):
        path = pod / "diffusion_models" / f"SmoothMix_I2V_v2_{half}.safetensors"
        path.write_bytes(_safetensors(MODEL))
    sources.record(pod.parent / "data", "diffusion_models", "SmoothMix_I2V_v2_High.safetensors",
                   civitai_version=301, size=path.stat().st_size)
    out = json.loads(await server.use_file(kind="model", package="wan22",
                                           name="SmoothMix_I2V_v2_High.safetensors"))
    assert out["low"] == "SmoothMix_I2V_v2_Low.safetensors"
    assert out["params"]["steps"] == 6 and out["params"]["speed_lora"] == 0
    assert out["page"]["note"] == pages.NOTE and "baked in" in out["page"]["excerpt"]


@pytest.mark.asyncio
async def test_install_file_refuses_a_lora_whose_page_names_another_model(pod, monkeypatch):
    def answer(request):
        if request.url.path == "/api/v1/model-versions/55":
            return httpx.Response(200, json={"id": 55, "name": "v1", "baseModel": "SDXL 1.0"})
        return httpx.Response(404)

    monkeypatch.setattr(pages, "TRANSPORT", httpx.MockTransport(answer))

    def no_download(*a, **kw):
        raise AssertionError("nothing is downloaded")

    monkeypatch.setattr(server.install_mod, "install", no_download)
    out = json.loads(await server.install_file(
        "https://civitai.com/api/download/models/55", kind="lora", package="wan22"))
    assert out["status"] == "refused" and "SDXL 1.0" in out["error"]


def test_install_prose_and_long_tokens_are_not_a_recipe():
    from arthouse import pages
    from arthouse.modelpkg import ParamSpec
    specs = {"steps": ParamSpec(slot="1.a", default=4, min=1, max=40)}
    for text in ("Step 1: download the file and put it in the loras folder.",
                 "Works in 2 steps: install, run.", "No need for 20 steps anymore.",
                 "steps: 1000"):
        values, _, _ = pages.extract(text, specs)
        assert "steps" not in values, text
    assert pages.extract("Use 8 steps and cfg 1.", specs)[0] == {"steps": 8}
    import time
    started = time.monotonic()
    pages.clean("steps 6 " + "a." * 20000, pages.EXCERPT_MAX)
    pages.summary({"text": "steps 6 " + "a." * 200000}, specs)
    assert time.monotonic() - started < 2
    for address in ("see example.xyz/x", "at 10.0.0.1 now", "visit mysite dot com"):
        assert not any(part in pages.clean(address, 100)
                       for part in ("example", "10.0", "mysite")), address
