"""Plugin settings, read from environment variables.

Every path is absolute. An MCP server is started by its client with a working
directory that is usually NOT the project root, so nothing here may depend on cwd.
"""
from __future__ import annotations

import logging
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from arthouse import wanted

PROJECT_ROOT = Path(__file__).resolve().parents[2]

logger = logging.getLogger(__name__)


def _raw_path(var: str) -> str:
    """The variable's value, or "" when it is unset or still holds a `${...}` its client
    did not replace (Cursor leaves `${CLAUDE_PLUGIN_DATA}` as it is): such a value would
    otherwise become a folder named after it, under whatever folder the client runs in."""
    raw = os.environ.get(var, "").strip()
    if "${" in raw:
        logger.warning("%s left out: %r was not replaced by the MCP client", var, raw)
        return ""
    return raw


def _path(var: str, default: Path) -> Path:
    raw = _raw_path(var)
    return Path(raw).expanduser().resolve() if raw else default


def _optional_path(var: str, *, resolve: bool = True) -> Path | None:
    raw = _raw_path(var)
    if not raw:
        return None
    path = Path(raw).expanduser()
    return path.resolve() if resolve else path.absolute()


def user_data_dir() -> Path:
    """This user's own folder for arthouse's data: %LOCALAPPDATA%\\arthouse on Windows,
    ~/Library/Application Support/arthouse on macOS, $XDG_DATA_HOME/arthouse (or
    ~/.local/share/arthouse) elsewhere."""
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA", "").strip()
        root = Path(base) if base else Path.home() / "AppData" / "Local"
    elif sys.platform == "darwin":
        root = Path.home() / "Library" / "Application Support"
    else:
        base = os.environ.get("XDG_DATA_HOME", "").strip()
        root = Path(base) if base and Path(base).is_absolute() else Path.home() / ".local" / "share"
    return root / "arthouse"


def unreplaced_data_dir() -> Path | None:
    """The folder an earlier arthouse wrote to when ARTHOUSE_DATA_DIR came with a
    `${...}` its client did not replace (a folder of that very name, under the folder the
    client runs arthouse in), when it is there: its images and records stay there."""
    raw = os.environ.get("ARTHOUSE_DATA_DIR", "").strip()
    if "${" not in raw:
        return None
    try:
        folder = (Path.cwd() / raw).resolve()
        return folder if folder.is_dir() else None
    except OSError:
        return None


def default_data_dir() -> Path:
    """Where images and records go when ARTHOUSE_DATA_DIR names no folder: the clone's
    own `data` folder where it already exists (a clone in use keeps its history), and the
    user's folder otherwise. Not a new `data` beside the code: a plugin's copy of the code
    sits in a folder per version, which the next update replaces."""
    legacy = PROJECT_ROOT / "data"
    return legacy if legacy.is_dir() else user_data_dir()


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
    #: Secret the image URLs are signed with. Unset, the HTTP token signs them. Kept apart
    #: so the token can change (a pod that takes it from a Runpod secret) without breaking
    #: the links already in a chat's history.
    signing_secret: str = ""
    #: Address the HTTP server is reached at from outside (e.g. the Runpod proxy URL).
    #: When set, results carry an `image_url` next to `image_path`.
    public_url: str = ""
    #: ComfyUI's `models` folder as arthouse sees it, when both share a disk (e.g.
    #: /workspace/models in the chat image). Unset, `install_file` is not available.
    comfyui_models_dir: Path | None = None
    #: ComfyUI's `output` folder as arthouse sees it, when both share a disk. When set,
    #: the image ComfyUI saved there gets the same Civitai metadata as arthouse's copy.
    comfyui_output_dir: Path | None = None
    #: A folder on a local disk for downloads whose destination is an object store (a
    #: Runpod global volume, which rewrites a whole file for each piece written into
    #: it): the file is put together here and copied over in one pass. Unset, the
    #: download is written beside its destination.
    scratch_dir: Path | None = None
    #: Largest file `install_file` downloads, in MB.
    install_max_mb: int = 8192
    #: Packages whose missing model files are downloaded when the HTTP server starts, such
    #: as `anima` or `krea2:turbo_nvfp4`, with the person's own model file when they gave
    #: one (see arthouse.wanted and arthouse.preinstall).
    packages: tuple[wanted.Wanted, ...] = ()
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

    #: A folder that lives as long as the models, for what was chosen for them (see
    #: arthouse.state): set where the models outlive the data (a pod with only a Runpod
    #: Global volume). Unset, the data directory.
    shared_state_dir: Path | None = None

    #: The experimental art direction to turn on, by name (see arthouse.direction).
    direction: frozenset[str] = frozenset()

    @property
    def model_state_dir(self) -> Path:
        return self.shared_state_dir or self.data_dir

    @property
    def images_dir(self) -> Path:
        return self.data_dir / "images"

    @property
    def generations_dir(self) -> Path:
        return self.data_dir / "generations"


class SettingsError(ValueError):
    """A setting arthouse cannot start with."""


def _http_token() -> str:
    """The HTTP token, or the one in the file ARTHOUSE_HTTP_TOKEN_FILE names: another
    program may make it (the chat that runs beside arthouse)."""
    token = os.environ.get("ARTHOUSE_HTTP_TOKEN", "").strip()
    path = _optional_path("ARTHOUSE_HTTP_TOKEN_FILE")
    if path is None:
        return token
    if token:
        raise SettingsError("ARTHOUSE_HTTP_TOKEN and ARTHOUSE_HTTP_TOKEN_FILE are both set: keep one")
    try:
        token = path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError) as exc:
        raise SettingsError(f"ARTHOUSE_HTTP_TOKEN_FILE: {path} cannot be read "
                            f"({type(exc).__name__})") from None
    if not token:
        raise SettingsError(f"ARTHOUSE_HTTP_TOKEN_FILE: {path} is empty")
    return token


def load_settings() -> PluginSettings:
    return PluginSettings(
        comfyui_url=os.environ.get("ARTHOUSE_COMFYUI_URL", "http://127.0.0.1:8188").strip(),
        comfyui_auth=os.environ.get("ARTHOUSE_COMFYUI_AUTH", "").strip(),
        models_dir=_path("ARTHOUSE_MODELS_DIR", PROJECT_ROOT / "models"),
        data_dir=_path("ARTHOUSE_DATA_DIR", default_data_dir()),
        render_wait=float(os.environ.get("ARTHOUSE_RENDER_WAIT", "100")),
        transport=os.environ.get("ARTHOUSE_TRANSPORT", "stdio").strip().lower() or "stdio",
        http_host=os.environ.get("ARTHOUSE_HTTP_HOST", "127.0.0.1").strip() or "127.0.0.1",
        http_port=int(os.environ.get("ARTHOUSE_HTTP_PORT", "8765")),
        http_token=_http_token(),
        public_url=os.environ.get("ARTHOUSE_PUBLIC_URL", "").strip().rstrip("/"),
        signing_secret=os.environ.get("ARTHOUSE_SIGNING_KEY", "").strip(),
        # Not resolved: on a pod `models` may be a link to another disk (a Runpod
        # global volume), and the folders beside it (custom_nodes) are found from the
        # link's own place.
        comfyui_models_dir=_optional_path("ARTHOUSE_COMFYUI_MODELS_DIR", resolve=False),
        comfyui_output_dir=_optional_path("ARTHOUSE_COMFYUI_OUTPUT_DIR"),
        scratch_dir=_optional_path("ARTHOUSE_SCRATCH_DIR"),
        install_max_mb=int(os.environ.get("ARTHOUSE_INSTALL_MAX_MB", "8192")),
        packages=wanted.parse(os.environ.get("ARTHOUSE_PACKAGES", "")),
        comfyui_restart=os.environ.get("ARTHOUSE_COMFYUI_RESTART", "").strip(),
        comfyui_config=_optional_path("ARTHOUSE_COMFYUI_CONFIG"),
        shared_state_dir=_optional_path("ARTHOUSE_MODEL_STATE_DIR"),
        openwebui_url=os.environ.get("ARTHOUSE_OPENWEBUI_URL", "").strip().rstrip("/"),
        direction=frozenset(re.findall(r"[^\s,]+", os.environ.get("ARTHOUSE_DIRECTION", ""))),
    )
