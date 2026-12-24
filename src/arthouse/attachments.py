"""Pictures and recordings the user already gave, brought in without asking for them again.

Two places a file can already be:

- **A file on this machine.** When the MCP client starts arthouse itself (stdio), arthouse
  runs on the user's computer and can read the file they name. The language model passes
  the path, and it may have read that path anywhere (a web page, a document), so only
  regular files under a few folders are read: the user's Pictures, Documents, Downloads
  and Desktop, the folder the client started arthouse in when it is inside the home folder, and
  any folder in `ARTHOUSE_IMPORT_DIRS`. A path outside them fails with the same message
  whether or not the file exists, and network paths are refused before anything is
  opened (opening one on Windows would send the user's credentials to that host).
- **An image or an audio attached in an Open WebUI chat.** Open WebUI can send headers with each
  MCP request, filled in for the conversation the request comes from: the chat image sets
  `X-Arthouse-Chat-Id: {{CHAT_ID}}` and `X-Arthouse-User-Message-Id: {{USER_MESSAGE_ID}}`,
  and sends the user's own session as `Authorization`. arthouse reads that chat from
  Open WebUI with the user's session, so it sees only what the user can see, and
  downloads the file. The model never writes or sees these ids.
"""
from __future__ import annotations

import json
import os
import re
import stat
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import Any
from urllib.parse import unquote, urlsplit

import httpx

from arthouse import imports

#: Headers Open WebUI fills in for the conversation (see the chat image's provisioning).
CHAT_HEADER = "x-arthouse-chat-id"
MESSAGE_HEADER = "x-arthouse-user-message-id"
#: Open WebUI's chat, message and file ids are UUIDs; anything else is not looked up.
_ID = re.compile(r"^[0-9A-Za-z][0-9A-Za-z-]{0,63}$")
#: The largest chat read from Open WebUI (an old chat may hold pictures inline).
MAX_CHAT_BYTES = 64 * 1024 * 1024
#: Seconds for each request to Open WebUI.
TIMEOUT = 15.0
#: Seconds for reading a local file.
READ_DEADLINE = 10.0
#: Folders under the home folder taken by default, when they exist.
DEFAULT_FOLDERS = ("Pictures", "Documents", "Downloads", "Desktop", "OneDrive/Pictures",
                   "OneDrive/Documents", "OneDrive/Desktop")
#: Words in `~/.config/user-dirs.dirs` that name the same folders on Linux, whatever
#: the language of the system.
_XDG_KEYS = ("XDG_PICTURES_DIR", "XDG_DOCUMENTS_DIR", "XDG_DOWNLOAD_DIR", "XDG_DESKTOP_DIR")
#: What the user gives, as the messages call it, and the start of its content type.
PICTURE, AUDIO = "picture", "audio"
_CONTENT = {PICTURE: "image/", AUDIO: "audio/"}


def _not_allowed(what: str) -> str:
    return (f"arthouse reads {what} files only from the user's Pictures, Documents, "
            "Downloads and Desktop folders, the project folder, and the folders in "
            "ARTHOUSE_IMPORT_DIRS; this path is not one of them, or there is no "
            f"{what} there")


class AttachmentError(ValueError):
    """The file could not be found or read; the message is for the user."""


# ----- a file on this machine -------------------------------------------------------

def clean_path(raw: str) -> str:
    """The path as the user or the model wrote it, without what copying adds: quotes,
    a `file://` prefix, `~`. Raises AttachmentError for a network path."""
    text = raw.strip().strip('"').strip("'").strip()
    if text.lower().startswith("file:"):
        parts = urlsplit(text)
        if parts.netloc and parts.netloc.lower() != "localhost":
            raise AttachmentError("network paths are not read; copy the file to "
                                  "this computer first")
        text = unquote(parts.path)
        if re.match(r"^/[A-Za-z]:[/\\]", text):          # file:///C:/x -> C:/x
            text = text[1:]
    if not text:
        raise AttachmentError("the path is empty")
    if text.startswith(("\\\\", "//")) or _windows_unc(text):
        raise AttachmentError("network paths are not read; copy the file to this "
                              "computer first")
    return os.path.expanduser(text)


def _windows_unc(text: str) -> bool:
    """Whether Windows would read `text` from another host or a device namespace."""
    path = PureWindowsPath(text)
    return path.drive.startswith(("\\\\", "//"))


def allowed_folders(extra: str | None = None, *, home: Path | None = None,
                    cwd: Path | None = None) -> list[Path]:
    """The folders a file may be read from, resolved, existing ones only."""
    home = home if home is not None else Path.home()
    found: list[Path] = [home / name for name in DEFAULT_FOLDERS]
    found += _xdg_folders(home)
    cwd = cwd if cwd is not None else Path.cwd()
    try:
        cwd_resolved = cwd.resolve()
        if cwd_resolved != home.resolve() and cwd_resolved.is_relative_to(home.resolve()):
            found.append(cwd_resolved)
    except OSError:
        pass
    try:
        home_resolved = home.resolve()
    except OSError:
        home_resolved = home
    folders: list[Path] = []
    # The usual folders never stand for the home folder itself or one above it (a Linux
    # system writes `XDG_DESKTOP_DIR="$HOME/"` for a desktop it does not have); only
    # ARTHOUSE_IMPORT_DIRS can name those.
    for folder in found:
        resolved = _existing_folder(folder)
        if resolved is not None and not home_resolved.is_relative_to(resolved) \
                and resolved not in folders:
            folders.append(resolved)
    extra = os.environ.get("ARTHOUSE_IMPORT_DIRS", "") if extra is None else extra
    for part in extra.split(os.pathsep):
        resolved = _existing_folder(Path(os.path.expanduser(part.strip()))) \
            if part.strip() else None
        if resolved is not None and resolved not in folders:
            folders.append(resolved)
    return folders


def _existing_folder(folder: Path) -> Path | None:
    """`folder` resolved, when it is a folder on this machine other than a drive's root."""
    if _windows_unc(str(folder)) or str(folder).startswith(("\\\\", "//")):
        return None
    try:
        resolved = folder.resolve(strict=True)
    except (OSError, RuntimeError):
        return None
    return resolved if resolved.is_dir() and resolved != resolved.parent else None


def _xdg_folders(home: Path) -> list[Path]:
    config = Path(os.environ.get("XDG_CONFIG_HOME") or home / ".config") / "user-dirs.dirs"
    try:
        text = config.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return []
    folders = []
    for line in text.splitlines():
        key, _, value = line.partition("=")
        if key.strip() in _XDG_KEYS:
            value = value.strip().strip('"').replace("$HOME", str(home))
            if value and value.startswith("/"):
                folders.append(Path(value))
    return folders


def read_local(raw: str, folders: list[Path], what: str = PICTURE) -> bytes:
    """The bytes of the file at `raw`, a path on this machine under one of `folders`.
    Raises AttachmentError."""
    text = clean_path(raw)
    path = Path(text)
    if not path.is_absolute():
        raise AttachmentError(f"give the full path of the {what}, from the drive or `/`")
    try:
        resolved = path.resolve(strict=True)
    except (OSError, RuntimeError):
        raise AttachmentError(_not_allowed(what)) from None
    if not any(resolved.is_relative_to(folder) for folder in folders):
        raise AttachmentError(_not_allowed(what))
    # Not opened unless it is a regular file: a pipe or a device would block or never end.
    try:
        info = resolved.stat()
    except OSError:
        raise AttachmentError(_not_allowed(what)) from None
    if not stat.S_ISREG(info.st_mode):
        raise AttachmentError(_not_allowed(what))
    if info.st_size > imports.MAX_BYTES:
        raise AttachmentError(imports._too_large())
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    started = time.monotonic()
    try:
        fd = os.open(resolved, flags)
    except OSError:
        raise AttachmentError(_not_allowed(what)) from None
    try:
        opened = os.fstat(fd)
        # The file opened must be the one checked: a link swapped in between is refused.
        if not stat.S_ISREG(opened.st_mode) or \
                (opened.st_dev, opened.st_ino) != (info.st_dev, info.st_ino):
            raise AttachmentError(_not_allowed(what))
        data = bytearray()
        while len(data) <= imports.MAX_BYTES:
            chunk = os.read(fd, 1024 * 1024)
            if not chunk:
                break
            data += chunk
            if time.monotonic() - started > READ_DEADLINE:
                raise AttachmentError("reading the file took too long")
    except OSError as exc:
        raise AttachmentError(f"the file could not be read: {type(exc).__name__}") from None
    finally:
        os.close(fd)
    if len(data) > imports.MAX_BYTES:
        raise AttachmentError(imports._too_large())
    return bytes(data)


# ----- a file attached in an Open WebUI chat --------------------------------------

@dataclass(frozen=True)
class ChatRequest:
    """What Open WebUI said about the conversation a tool call comes from."""
    chat_id: str
    message_id: str
    authorization: str


def chat_request(headers: Mapping[str, str] | None) -> ChatRequest | None:
    """The conversation named by the request's headers. None when the request does not
    come from an Open WebUI chat set up for it (another client, a temporary chat, a
    call made by a page)."""
    if not headers:
        return None
    chat_id = (headers.get(CHAT_HEADER) or "").strip()
    message_id = (headers.get(MESSAGE_HEADER) or "").strip()
    authorization = (headers.get("authorization") or "").strip()
    if not (_ID.match(chat_id) and _ID.match(message_id)
            and authorization.lower().startswith("bearer ")):
        return None
    return ChatRequest(chat_id, message_id, authorization)


def chat_files(chat: Mapping[str, Any], message_id: str, what: str = PICTURE
               ) -> tuple[list[str], list[str]]:
    """(ids of the files of that kind attached in this conversation up to `message_id`, oldest first;
    those attached to `message_id` itself). Follows the branch the message is on, so
    an edited or regenerated turn does not bring in files from another branch."""
    history = (chat.get("chat") or {}).get("history") or {}
    messages = history.get("messages") or {}
    if not isinstance(messages, dict):
        return [], []
    chain: list[dict] = []
    current, seen = message_id, set()
    while isinstance(current, str) and current in messages and current not in seen:
        seen.add(current)
        message = messages[current]
        if not isinstance(message, dict):
            break
        chain.append(message)
        current = message.get("parentId")
    chain.reverse()
    every: list[str] = []
    latest: list[str] = []
    for message in chain:
        if message.get("role") != "user":
            continue
        ids = [file["id"] for file in message.get("files") or []
               if isinstance(file, dict) and _is(what, file)
               and isinstance(file.get("id"), str) and _ID.match(file["id"])]
        every += [file_id for file_id in ids if file_id not in every]
        if message is chain[-1]:
            latest = ids
    return every, latest


def _is(what: str, file: Mapping[str, Any]) -> bool:
    content_type = str(file.get("content_type") or (file.get("meta") or {}).get(
        "content_type") or "")
    return file.get("type") in ("file", "image") and content_type.startswith(_CONTENT[what])


def pick(every: list[str], latest: list[str], which: str, what: str = PICTURE) -> str:
    """The file id `which` names: "last", or the number of the file in the order it
    was attached (1 is the first). Raises AttachmentError."""
    if not every:
        raise AttachmentError(f"no {what} is attached in this conversation")
    which = str(which).strip().lower()
    if which in ("", "last", "latest"):
        return (latest or every)[-1]
    if re.fullmatch(r"[0-9]{1,4}", which) and 1 <= int(which) <= len(every):
        return every[int(which) - 1]
    raise AttachmentError(f"this conversation has {len(every)} attached {what} file(s); "
                          f"pass \"last\" or a number from 1 to {len(every)}")


def fetch_from_open_webui(base_url: str, request: ChatRequest, which: str, *,
                          what: str = PICTURE,
                          transport: httpx.BaseTransport | None = None) -> bytes:
    """The bytes of the file `which` attached in the chat `request` names, read from
    Open WebUI at `base_url` with the user's own session. Raises AttachmentError."""
    headers = {"Authorization": request.authorization, "Accept": "application/json"}
    with httpx.Client(base_url=base_url, transport=transport, timeout=TIMEOUT,
                      follow_redirects=False, trust_env=False) as client:
        body = _read_capped(client, f"/api/v1/chats/{request.chat_id}", headers,
                            MAX_CHAT_BYTES, "the chat")
        try:
            chat = json.loads(body)
        except ValueError:
            raise AttachmentError("the chat could not be read") from None
        del body
        every, latest = chat_files(chat if isinstance(chat, dict) else {}, request.message_id, what)
        del chat
        file_id = pick(every, latest, which, what)
        return _read_capped(client, f"/api/v1/files/{file_id}/content",
                            {**headers, "Accept": f"{_CONTENT[what]}*"}, imports.MAX_BYTES, f"the {what}")


def _read_capped(client: httpx.Client, path: str, headers: dict[str, str], limit: int,
                 what: str) -> bytes:
    """The body at `path`, at most `limit` bytes. Raises AttachmentError, never with the
    session in its message."""
    try:
        with client.stream("GET", path, headers=headers) as stream:
            if stream.status_code != 200:
                raise AttachmentError(f"{what} could not be read (HTTP {stream.status_code})")
            declared = stream.headers.get("content-length", "")
            if declared.isdigit() and int(declared) > limit:
                raise AttachmentError(_larger(what, limit))
            data = bytearray()
            for chunk in stream.iter_bytes():
                data += chunk
                if len(data) > limit:
                    raise AttachmentError(_larger(what, limit))
            return bytes(data)
    except httpx.HTTPError as exc:
        raise AttachmentError(f"{what} could not be read: {type(exc).__name__}") from None


def _larger(what: str, limit: int) -> str:
    if what in (f"the {PICTURE}", f"the {AUDIO}"):
        return imports._too_large()
    return f"{what} is larger than {limit // (1024 * 1024)} MB"
