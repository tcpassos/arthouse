"""Plugin settings, read from environment variables.

Every path is absolute. An MCP server is started by its client with a working
directory that is usually NOT the project root, so nothing here may depend on cwd.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _path(var: str, default: Path) -> Path:
    raw = os.environ.get(var, "").strip()
    return Path(raw).expanduser().resolve() if raw else default


def _optional_path(var: str) -> Path | None:
    raw = os.environ.get(var, "").strip()
    return Path(raw).expanduser().resolve() if raw else None


@dataclass(frozen=True)
class PluginSettings:
    comfyui_url: str
    #: Value of the Authorization header sent to ComfyUI, e.g. "Bearer <token>" or
    #: "Basic <base64>". Empty for a local ComfyUI. Needed for one exposed on the
    #: internet (a cloud pod), which must sit behind a proxy that checks it.
    comfyui_auth: str
    models_dir: Path
    data_dir: Path
    #: Seconds one tool call waits for a render before handing back a "running" generation.
    #: Kept under typical MCP client tool timeouts; `get_generation` resumes the wait.
    render_wait: float
    #: "stdio" (the default: the MCP client starts arthouse itself) or "http" (streamable
    #: HTTP, for a client on another machine; see arthouse.http).
    transport: str = "stdio"
    http_host: str = "127.0.0.1"
    http_port: int = 8765
    #: Bearer token every HTTP request must carry. Required unless bound to loopback.
    http_token: str = ""
    #: Address the HTTP server is reached at from outside (e.g. the Runpod proxy URL).
    #: When set, results carry an `image_url` next to `image_path`.
    public_url: str = ""
    #: ComfyUI's `models` folder as arthouse sees it, when both share a disk (e.g.
    #: /workspace/models in the chat image). Unset, `install_file` is not available.
    comfyui_models_dir: Path | None = None
    #: ComfyUI's `output` folder as arthouse sees it, when both share a disk. When set,
    #: the image ComfyUI saved there gets the same Civitai metadata as arthouse's copy.
    comfyui_output_dir: Path | None = None
    #: Largest file `install_file` downloads, in MB.
    install_max_mb: int = 8192
    #: Command that restarts ComfyUI, for a machine that has one (the chat image does).
    #: Used after a custom node is installed. Unset, arthouse asks ComfyUI-Manager when
    #: ComfyUI has it, and otherwise tells the person to restart ComfyUI.
    comfyui_restart: str = ""
    #: The config.json ComfyUI's files were installed from, for the files it names in
    #: place of a package's own (see arthouse.roles). Unset, there are none.
    comfyui_config: Path | None = None
    #: Open WebUI's own address, from arthouse (the chat image: http://127.0.0.1:3000).
    #: When set, `import_image` can take an image attached in the chat a request comes
    #: from (see arthouse.attachments). Unset, it cannot.
    openwebui_url: str = ""
    #: Seconds of draft video one request of the person's makes without asking them
    #: first (see arthouse.asking). 0 never asks.
    draft_seconds: float = 10.0

    @property
    def images_dir(self) -> Path:
        return self.data_dir / "images"

    @property
    def generations_dir(self) -> Path:
        return self.data_dir / "generations"


def _seconds(name: str, default: float) -> float:
    """A number of seconds from the environment: the default when unset or not a
    number, never below 0."""
    try:
        value = float(os.environ.get(name, "").strip() or default)
    except ValueError:
        return default
    return max(0.0, value) if math.isfinite(value) else default


def load_settings() -> PluginSettings:
    return PluginSettings(
        comfyui_url=os.environ.get("ARTHOUSE_COMFYUI_URL", "http://127.0.0.1:8188").strip(),
        comfyui_auth=os.environ.get("ARTHOUSE_COMFYUI_AUTH", "").strip(),
        models_dir=_path("ARTHOUSE_MODELS_DIR", PROJECT_ROOT / "models"),
        data_dir=_path("ARTHOUSE_DATA_DIR", PROJECT_ROOT / "data"),
        render_wait=float(os.environ.get("ARTHOUSE_RENDER_WAIT", "100")),
        transport=os.environ.get("ARTHOUSE_TRANSPORT", "stdio").strip().lower() or "stdio",
        http_host=os.environ.get("ARTHOUSE_HTTP_HOST", "127.0.0.1").strip() or "127.0.0.1",
        http_port=int(os.environ.get("ARTHOUSE_HTTP_PORT", "8765")),
        http_token=os.environ.get("ARTHOUSE_HTTP_TOKEN", "").strip(),
        public_url=os.environ.get("ARTHOUSE_PUBLIC_URL", "").strip().rstrip("/"),
        comfyui_models_dir=_optional_path("ARTHOUSE_COMFYUI_MODELS_DIR"),
        comfyui_output_dir=_optional_path("ARTHOUSE_COMFYUI_OUTPUT_DIR"),
        install_max_mb=int(os.environ.get("ARTHOUSE_INSTALL_MAX_MB", "8192")),
        comfyui_restart=os.environ.get("ARTHOUSE_COMFYUI_RESTART", "").strip(),
        comfyui_config=_optional_path("ARTHOUSE_COMFYUI_CONFIG"),
        openwebui_url=os.environ.get("ARTHOUSE_OPENWEBUI_URL", "").strip().rstrip("/"),
        draft_seconds=_seconds("ARTHOUSE_DRAFT_SECONDS", 10.0),
    )
