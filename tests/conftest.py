"""Shared test setup."""
from __future__ import annotations

from pathlib import Path

import pytest

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"


@pytest.fixture(autouse=True)
def _only_package(request, monkeypatch, tmp_path_factory):
    """A test module that sets `ONLY_PACKAGE = "<name>"` runs with a models folder
    holding that one package, so its tools need no `package` argument and no ComfyUI
    to tell which model is meant. Modules without it see every shipped package."""
    from arthouse import server

    # The server keeps its settings and packages once loaded: start every test from
    # the models folder it sets, not from whatever an earlier module left there.
    monkeypatch.setattr(server, "_settings", None)
    monkeypatch.setattr(server, "_packages", None)
    monkeypatch.setattr(server, "_last_available", None)
    name = getattr(request.module, "ONLY_PACKAGE", None)
    if name is None:
        return
    models = tmp_path_factory.mktemp("models")
    (models / name).symlink_to(MODELS_DIR / name, target_is_directory=True)
    monkeypatch.setenv("ARTHOUSE_MODELS_DIR", str(models))


@pytest.fixture(autouse=True)
def _no_pages_from_the_internet(monkeypatch):
    """No test reads a real Civitai or Hugging Face page: every page is not found,
    unless a test gives its own transport."""
    import httpx

    from arthouse import pages

    monkeypatch.setattr(pages, "TRANSPORT",
                        httpx.MockTransport(lambda request: httpx.Response(404)))
    monkeypatch.setattr(pages, "_missing", {})


@pytest.fixture(autouse=True)
def _no_comfyui_folders(request, monkeypatch):
    """No test asks a real ComfyUI on this computer where its folders are: none is found,
    unless a test module sets `ASKS_COMFYUI_FOLDERS = True`."""
    from arthouse import comfy_paths

    comfy_paths.forget()
    if not getattr(request.module, "ASKS_COMFYUI_FOLDERS", False):
        monkeypatch.setattr(comfy_paths, "discover", lambda *a, **k: None)
