"""Which ComfyUI arthouse talks to, switchable while the server runs.

The default comes from `ARTHOUSE_COMFYUI_URL`. The `connect` tool overrides it by writing
a small file in the data directory, so pointing arthouse at a freshly created cloud pod
does not need the MCP server restarted, and the choice survives a restart.

Only the address is stored. A credential never is: it comes from the environment
(`ARTHOUSE_COMFYUI_AUTH`) and is attached only to connections that can keep it private.
"""
from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import urlsplit

from arthouse import files

FILE_NAME = "connection.json"
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


class ConnectionError_(ValueError):
    """A ComfyUI address that arthouse will not use."""


def normalize(url: str) -> str:
    """Validate a ComfyUI base URL and return it without a trailing slash."""
    candidate = (url or "").strip()
    parts = urlsplit(candidate)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ConnectionError_(f"'{url}' is not an http(s) URL")
    if parts.username or parts.password:
        raise ConnectionError_("put no credentials in the URL; set ARTHOUSE_COMFYUI_AUTH instead")
    if parts.query or parts.fragment:
        raise ConnectionError_("the URL must be the ComfyUI base address, without ?query or #fragment")
    return candidate.rstrip("/")


def may_carry_auth(url: str) -> bool:
    """Whether a credential may be sent to this address: HTTPS anywhere, or plain HTTP
    only to this machine. Plain HTTP to another host would expose it on the wire."""
    parts = urlsplit(url)
    return parts.scheme == "https" or (parts.hostname or "") in _LOCAL_HOSTS


def read(data_dir: Path) -> str | None:
    """The address chosen with `connect`, or None when the default applies."""
    path = data_dir / FILE_NAME
    if not path.is_file():
        return None
    try:
        return normalize(json.loads(files.read_text(path))["url"])
    except FileNotFoundError:
        return None
    except (ValueError, KeyError, TypeError):
        return None  # an unreadable file means "no override", never a crash


def write(data_dir: Path, url: str | None) -> None:
    """Store the chosen address, or clear it when `url` is None."""
    path = data_dir / FILE_NAME
    if url is None:
        path.unlink(missing_ok=True)
        return
    files.write_text(path, json.dumps({"url": normalize(url)}, indent=2))
