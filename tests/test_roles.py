"""Files a deploy config names for a package's model (`role`), applied with use_file."""
from __future__ import annotations

import json

import pytest

from arthouse import choices, roles, server, state
from test_variants import FP8, _Comfy, _write

FINE = "demo_finetune.safetensors"


def _config(path, *models):
    path.write_text(json.dumps({"schemaVersion": 1, "nodes": [], "models": list(models)}),
                    encoding="utf-8")
    return path


@pytest.fixture
def demo(monkeypatch, tmp_path):
    _write(tmp_path / "models" / "demo")
    config = tmp_path / "config.json"
    monkeypatch.setenv("ARTHOUSE_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("ARTHOUSE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("ARTHOUSE_COMFYUI_CONFIG", str(config))

    def use(files=()):
        monkeypatch.setattr(server, "_settings", None)
        monkeypatch.setattr(server, "_packages", None)
        monkeypatch.setattr(server, "_client", lambda: _Comfy(files))

    return use, config, tmp_path / "data"


def test_read_takes_only_arthouse_roles(tmp_path):
    config = _config(
        tmp_path / "c.json",
        {"category": "diffusion_models", "url": "https://x.test/a/b.safetensors?dl=1",
         "role": "arthouse:krea2.model"},
        {"category": "loras", "url": "https://civitai.test/api/download/models/1",
         "filename": "style.safetensors", "role": "arthouse:wan22.model_low"},
        {"category": "vae", "url": "https://x.test/vae.safetensors", "role": "other:thing"},
        {"category": "vae", "url": "https://x.test/v2.safetensors"})
    assert roles.read(config) == {"krea2": {"model": "b.safetensors"},
                                  "wan22": {"model_low": "style.safetensors"}}
    assert roles.read(tmp_path / "missing.json") == {}


@pytest.mark.asyncio
async def test_a_role_is_used_once_its_file_is_downloaded(demo):
    use, config, data = demo
    _config(config, {"category": "diffusion_models", "url": f"https://x.test/{FINE}",
                     "role": "arthouse:demo.model"})
    use([])                                        # still downloading
    assert await server.available() == []
    assert choices.read(data, "demo") == {}
    use([FINE])
    assert await server.available() == ["demo"]    # the package counts as installed
    assert choices.read(data, "demo") == {"model": FINE}
    assert f"`{FINE}`" in await server.get_guide()     # and is the file in use


def test_read_keeps_the_subfolder_a_path_names(tmp_path):
    def name(**place):
        entry = {"url": "https://x.test/b.safetensors", "role": "arthouse:demo.model", **place}
        return roles.read(_config(tmp_path / "c.json", entry))["demo"]["model"]
    assert name(path="models/diffusion_models/ANIMA") == "ANIMA/b.safetensors"
    assert name(path="diffusion_models/a/b/") == "a/b/b.safetensors"
    assert name(path="/workspace/ComfyUI/models/diffusion_models/a") == "a/b.safetensors"
    assert name(path="models/diffusion_models") == "b.safetensors"
    assert name(category="diffusion_models") == "b.safetensors"


@pytest.mark.asyncio
async def test_a_role_in_a_subfolder_is_used(demo):
    use, config, data = demo
    _config(config, {"path": "models/diffusion_models/ANIMA", "url": f"https://x.test/{FINE}",
                     "role": "arthouse:demo.model"})
    use([f"ANIMA\\{FINE}"])                        # as ComfyUI on Windows lists it
    assert await server.available() == ["demo"]
    assert choices.read(data, "demo") == {"model": f"ANIMA\\{FINE}"}   # and as it takes it


@pytest.mark.asyncio
async def test_a_role_does_not_undo_a_later_choice_and_a_new_one_does(demo):
    use, config, data = demo
    _config(config, {"category": "diffusion_models", "url": f"https://x.test/{FINE}",
                     "role": "arthouse:demo.model"})
    use([FINE, FP8, "other.safetensors"])
    await server.available()
    assert json.loads(await server.use_file("model", FP8))["status"] == "ok"
    await server.available()                       # the next start reads the same config
    assert choices.read(data, "demo") == {"model": FP8}
    _config(config, {"category": "diffusion_models", "url": "https://x.test/other.safetensors",
                     "role": "arthouse:demo.model"})
    await server.available()                       # a new deploy names another file
    assert choices.read(data, "demo") == {"model": "other.safetensors"}


@pytest.mark.asyncio
async def test_a_role_for_an_unknown_package_or_param_is_dropped(demo):
    use, config, data = demo
    _config(config, {"category": "diffusion_models", "url": f"https://x.test/{FINE}",
                     "role": "arthouse:nope.model"},
            {"category": "diffusion_models", "url": f"https://x.test/{FINE}",
             "role": "arthouse:demo.steps"})
    use([FINE])
    await server.available()
    assert roles.pending(config, data) == {}
    assert choices.read(data, "demo") == {}


@pytest.mark.asyncio
async def test_a_role_that_leaves_the_config_is_undone_unless_the_chat_chose_since(demo):
    use, config, data = demo
    role = {"category": "diffusion_models", "url": f"https://x.test/{FINE}",
            "role": "arthouse:demo.model"}
    _config(config, role)
    use([FINE, FP8, "other.safetensors"])
    await server.available()
    assert choices.read(data, "demo") == {"model": FINE}
    _config(config)                                  # redeployed without it
    await server.available()
    assert choices.read(data, "demo") == {}
    assert roles.pending(config, data) == {}
    _config(config, role)                            # back again: applied again
    await server.available()
    assert choices.read(data, "demo") == {"model": FINE}
    await server.use_file("model", "other.safetensors")
    _config(config)
    await server.available()                         # the chat's own choice stays
    assert choices.read(data, "demo") == {"model": "other.safetensors"}


@pytest.mark.asyncio
async def test_comfyui_errors_leave_the_role_pending(demo, monkeypatch):
    use, config, data = demo
    _config(config, {"category": "diffusion_models", "url": f"https://x.test/{FINE}",
                     "role": "arthouse:demo.model"})
    use([FINE])

    async def down(*_a, **_k):
        return json.dumps({"status": "error", "kind": "ComfyError", "error": "busy"})
    monkeypatch.setattr(server, "use_file", down)
    await server.available()
    assert roles.pending(config, data) == {"demo": {"model": FINE}}

    async def broken(*_a, **_k):
        raise RuntimeError("boom")
    monkeypatch.setattr(server, "use_file", broken)
    assert await server.available() is not None      # the call still answers
    assert roles.pending(config, data) == {}         # and the role is not retried


def _safetensors(path, *, cut: int = 0):
    """A small safetensors file; `cut` bytes short of its full size."""
    header = json.dumps({"w": {"dtype": "F16", "shape": [4, 4],
                               "data_offsets": [0, 32]}}).encode()
    data = len(header).to_bytes(8, "little") + header + bytes(32)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data[:len(data) - cut])
    return path


@pytest.mark.asyncio
async def test_a_listed_file_still_downloading_waits(demo, monkeypatch, tmp_path):
    use, config, data = demo
    comfy = tmp_path / "comfy"
    monkeypatch.setenv("ARTHOUSE_COMFYUI_MODELS_DIR", str(comfy))
    _config(config, {"category": "diffusion_models", "url": f"https://x.test/{FINE}",
                     "role": "arthouse:demo.model"})
    file = _safetensors(comfy / "diffusion_models" / FINE, cut=10)   # cut short
    use([FINE])
    await server.available()
    assert choices.read(data, "demo") == {}
    _safetensors(file)                                                # whole, but aria2
    sidecar = file.with_name(file.name + ".aria2")                    # still at it
    sidecar.write_bytes(b"x")
    use([FINE])
    await server.available()
    assert choices.read(data, "demo") == {}
    sidecar.unlink()
    use([FINE])
    await server.available()
    assert choices.read(data, "demo") == {"model": FINE}


@pytest.mark.asyncio
async def test_a_refused_file_is_tried_again_once_it_changes(demo, monkeypatch, tmp_path):
    use, config, data = demo
    comfy = tmp_path / "comfy"
    monkeypatch.setenv("ARTHOUSE_COMFYUI_MODELS_DIR", str(comfy))
    _config(config, {"category": "diffusion_models", "url": f"https://x.test/{FINE}",
                     "role": "arthouse:demo.model"})
    file = _safetensors(comfy / "diffusion_models" / FINE)
    use([FINE])
    real = server.use_file
    calls = []

    async def refuse(*a, **k):
        calls.append(a)
        return json.dumps({"status": "refused", "problems": ["no"]})
    monkeypatch.setattr(server, "use_file", refuse)
    await server.available()
    await server.available()
    assert len(calls) == 1                           # refused once, not again
    monkeypatch.setattr(server, "use_file", real)
    await server.available()
    assert choices.read(data, "demo") == {}          # the same file: still refused
    file.write_bytes(file.read_bytes() + b"\0")      # downloaded again
    import os
    os.utime(file, ns=(1, 1))
    use([FINE])
    await server.available()
    assert choices.read(data, "demo") == {"model": FINE}
    assert not (data / roles.REFUSED).exists() or state.load(data / roles.REFUSED) == {}
