"""arthouse on a person's own computer: where its data goes when the chat program does not
say, and ComfyUI's folders asked of the ComfyUI on the same computer."""
from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from arthouse import comfy_paths, server, settings

ASKS_COMFYUI_FOLDERS = True


# --- the data folder ---------------------------------------------------------------------

def test_a_placeholder_the_client_left_is_no_folder(monkeypatch, tmp_path):
    monkeypatch.setenv("ARTHOUSE_DATA_DIR", "${CLAUDE_PLUGIN_DATA}")
    monkeypatch.setenv("ARTHOUSE_COMFYUI_MODELS_DIR", "${ARTHOUSE_COMFYUI_MODELS_DIR}")
    monkeypatch.setattr(settings, "default_data_dir", lambda: tmp_path / "mine")
    cfg = settings.load_settings()
    assert cfg.data_dir == tmp_path / "mine" and "${" not in str(cfg.data_dir)
    assert cfg.comfyui_models_dir is None


def test_a_given_folder_wins(monkeypatch, tmp_path):
    monkeypatch.setenv("ARTHOUSE_DATA_DIR", str(tmp_path / "given"))
    assert settings.load_settings().data_dir == tmp_path / "given"


def test_the_clones_data_folder_is_kept_where_it_exists(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(settings, "user_data_dir", lambda: tmp_path / "user")
    assert settings.default_data_dir() == tmp_path / "user"  # a plugin's copy: no data/
    (tmp_path / "data").mkdir()
    assert settings.default_data_dir() == tmp_path / "data"


@pytest.mark.parametrize("platform, env, expected", [
    ("win32", {"LOCALAPPDATA": "/x/Local"}, "/x/Local/arthouse"),
    ("linux", {"XDG_DATA_HOME": "/x/share"}, "/x/share/arthouse"),
    ("linux", {"XDG_DATA_HOME": "relative"}, "HOME/.local/share/arthouse"),
    ("darwin", {}, "HOME/Library/Application Support/arthouse"),
])
def test_the_users_own_folder(monkeypatch, tmp_path, platform, env, expected):
    monkeypatch.setattr(settings.sys, "platform", platform)
    monkeypatch.setattr(settings.Path, "home", lambda: tmp_path)
    for name in ("LOCALAPPDATA", "XDG_DATA_HOME"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    assert settings.user_data_dir() == Path(expected.replace("HOME", str(tmp_path)))


def test_where_an_earlier_run_wrote_is_told(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ARTHOUSE_DATA_DIR", "${CLAUDE_PLUGIN_DATA}")
    assert settings.unreplaced_data_dir() is None
    (tmp_path / "${CLAUDE_PLUGIN_DATA}" / "images").mkdir(parents=True)
    assert settings.unreplaced_data_dir() == tmp_path / "${CLAUDE_PLUGIN_DATA}"
    monkeypatch.setenv("ARTHOUSE_DATA_DIR", str(tmp_path / "given"))
    assert settings.unreplaced_data_dir() is None


def test_a_token_the_client_left_as_a_placeholder_is_not_sent(monkeypatch):
    from arthouse import install

    monkeypatch.setenv("CIVITAI_TOKEN", "${CIVITAI_TOKEN}")
    assert install._auth("civitai.com") == {}
    monkeypatch.setenv("CIVITAI_TOKEN", "abc")
    assert install._auth("civitai.com") == {"Authorization": "Bearer abc"}


# --- ComfyUI's folders -------------------------------------------------------------------

def _comfyui(tmp_path: Path, *, listed: dict[str, list[str]] | None = None,
             paths: dict[str, list[str]] | None = None, status: int = 200):
    """A ComfyUI install in tmp_path and a transport that answers for it."""
    root = tmp_path / "ComfyUI"
    models = root / "models"
    for kind in ("checkpoints", "loras", "diffusion_models", "unet"):
        (models / kind).mkdir(parents=True, exist_ok=True)
    (root / "custom_nodes").mkdir(exist_ok=True)
    paths = paths if paths is not None else {
        "checkpoints": [str(models / "checkpoints")], "loras": [str(models / "loras")],
        "diffusion_models": [str(models / "unet"), str(models / "diffusion_models")],
        "custom_nodes": [str(root / "custom_nodes")]}
    listed = listed or {}
    asked: list[str] = []

    def answer(request: httpx.Request) -> httpx.Response:
        asked.append(request.url.path)
        if request.url.path == "/internal/folder_paths":
            return httpx.Response(status, json=paths)
        if request.url.path.startswith("/models/"):
            return httpx.Response(200, json=listed.get(request.url.path[len("/models/"):], []))
        return httpx.Response(404)
    return models, httpx.MockTransport(answer), asked


def test_only_a_comfyui_on_this_computer_is_asked(tmp_path):
    _, transport, asked = _comfyui(tmp_path)
    assert comfy_paths.discover("http://pod.example:8188", transport=transport) is None
    assert comfy_paths.discover("http://192.168.0.9:8188", transport=transport) is None
    assert not asked
    assert comfy_paths.is_local("http://localhost:8000") and comfy_paths.is_local("http://[::1]:8188")


def test_folders_whose_files_are_here_are_taken(tmp_path):
    models, transport, _ = _comfyui(tmp_path, listed={"checkpoints": ["a.safetensors"]})
    (models / "checkpoints" / "a.safetensors").write_bytes(b"x")
    found = comfy_paths.discover("http://127.0.0.1:8188", transport=transport)
    assert found is not None and found.models == models
    assert found.custom_nodes == models.parent / "custom_nodes"
    assert found.folders["diffusion_models"][0] == models / "unet"


def test_folders_of_another_disk_are_not_taken(tmp_path):
    # Docker or WSL behind a local port: ComfyUI lists files this disk does not have.
    _, transport, _ = _comfyui(tmp_path, listed={"checkpoints": ["a.safetensors"]})
    assert comfy_paths.discover("http://127.0.0.1:8188", transport=transport) is None
    _, transport, _ = _comfyui(tmp_path, paths={"checkpoints": ["/root/ComfyUI/models/checkpoints"]})
    assert comfy_paths.discover("http://127.0.0.1:8189", transport=transport) is None
    _, transport, _ = _comfyui(tmp_path, paths={"checkpoints": ["models/checkpoints"]})
    assert comfy_paths.discover("http://127.0.0.1:8190", transport=transport) is None


def test_an_empty_comfyui_is_taken_by_its_folders(tmp_path):
    models, transport, _ = _comfyui(tmp_path)
    found = comfy_paths.discover("http://localhost:8188", transport=transport)
    assert found is not None and found.models == models


def test_a_comfyui_without_the_route_is_asked_again_later(tmp_path, monkeypatch):
    _, transport, asked = _comfyui(tmp_path, status=404)
    assert comfy_paths.discover("http://127.0.0.1:8188", transport=transport) is None
    assert comfy_paths.discover("http://127.0.0.1:8188", transport=transport) is None
    assert asked == ["/internal/folder_paths"]  # remembered for a while
    now = comfy_paths.time.monotonic()
    monkeypatch.setattr(comfy_paths.time, "monotonic", lambda: now + comfy_paths.RETRY_AFTER + 1)
    comfy_paths.discover("http://127.0.0.1:8188", transport=transport)
    assert len(asked) == 2


@pytest.mark.asyncio
async def test_install_writes_where_the_local_comfyui_keeps_its_models(tmp_path, monkeypatch):
    models, transport, _ = _comfyui(tmp_path)
    monkeypatch.delenv("ARTHOUSE_COMFYUI_MODELS_DIR", raising=False)
    monkeypatch.setenv("ARTHOUSE_COMFYUI_URL", "http://127.0.0.1:8188")
    monkeypatch.setenv("ARTHOUSE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(server, "_settings", None)
    real = comfy_paths.discover
    monkeypatch.setattr(comfy_paths, "discover",
                        lambda url, **kw: real(url, auth=kw.get("auth", ""), transport=transport))
    assert server._install_unavailable() is None
    assert server._comfyui_models_dir() == models
    assert server._custom_nodes_dir() == models.parent / "custom_nodes"
    # A file in the older folder of a kind is there already.
    (models / "unet" / "w.safetensors").write_bytes(b"x")
    lacking = server._missing_models({"models": [
        {"url": "https://huggingface.co/a/b/resolve/main/w.safetensors", "category": "diffusion_models"},
        {"url": "https://huggingface.co/a/b/resolve/main/v.safetensors", "category": "vae"}]})
    assert [item["file"] for item in lacking] == ["v.safetensors"]
    report = json.loads(await server.check_environment())
    assert report["comfyui_models_dir"] == str(models)
    assert report["comfyui_models_dir_source"] == "asked the ComfyUI on this computer"


def test_a_network_share_is_not_taken_for_a_folder():
    assert not comfy_paths._local_absolute("\\\\host\\share\\models\\checkpoints")
    assert not comfy_paths._local_absolute("//host/share/models")
    assert not comfy_paths._local_absolute("models/checkpoints")
    assert comfy_paths._local_absolute("/home/me/ComfyUI/models/checkpoints")


def test_found_folders_are_asked_again_after_a_while(tmp_path, monkeypatch):
    _, transport, asked = _comfyui(tmp_path)
    assert comfy_paths.discover("http://127.0.0.1:8188", transport=transport) is not None
    comfy_paths.discover("http://127.0.0.1:8188", transport=transport)
    first = len(asked)
    now = comfy_paths.time.monotonic()
    monkeypatch.setattr(comfy_paths.time, "monotonic", lambda: now + comfy_paths.KEEP_FOR + 1)
    comfy_paths.discover("http://127.0.0.1:8188", transport=transport)
    assert len(asked) > first


def test_a_kind_comfyui_keeps_elsewhere_is_written_there(tmp_path, monkeypatch):
    # An extra_model_paths.yaml in the A1111 layout: LoRAs in models/Lora.
    models, transport, _ = _comfyui(tmp_path)
    (models / "Lora").mkdir()
    paths = {"checkpoints": [str(models / "checkpoints")], "loras": [str(models / "Lora")]}
    _, transport, _ = _comfyui(tmp_path, paths=paths)
    real = comfy_paths.discover
    monkeypatch.setattr(comfy_paths, "discover",
                        lambda url, **kw: real(url, transport=transport))
    monkeypatch.delenv("ARTHOUSE_COMFYUI_MODELS_DIR", raising=False)
    monkeypatch.setenv("ARTHOUSE_COMFYUI_URL", "http://127.0.0.1:8188")
    monkeypatch.setenv("ARTHOUSE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(server, "_settings", None)
    assert server._write_folder(models, "loras") == models / "Lora"
    assert server._write_folder(models, "checkpoints") == models / "checkpoints"
    assert server._write_folder(models, "vae") == models / "vae"
