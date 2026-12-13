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
    name = getattr(request.module, "ONLY_PACKAGE", None)
    if name is None:
        return
    models = tmp_path_factory.mktemp("models")
    (models / name).symlink_to(MODELS_DIR / name, target_is_directory=True)
    monkeypatch.setenv("ARTHOUSE_MODELS_DIR", str(models))
