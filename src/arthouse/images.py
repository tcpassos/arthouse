"""Generated images and videos over HTTP, behind signed URLs.

When arthouse runs on another machine, `image_path` names a file the user cannot open.
With the HTTP transport and `ARTHOUSE_PUBLIC_URL` set, each result also carries an
`image_url` that serves the full image from `/images/<file>`.

A browser does not send an `Authorization` header when it opens a link or shows an
`<img>`, so these URLs carry their own credential: `?sig=` is an HMAC of the file name.
The signing key is derived from the HTTP token, so a URL never reveals the token and
a new token invalidates every URL handed out before. Without a token (a server bound
to loopback), the route needs no signature, the same trust as the MCP endpoint.

With `download=1` the browser saves the file instead of showing it. A chat program asked
to download a link may only open it (Open WebUI does), so the pages give it that address.

The same path takes a picture of the user's the other way: `POST /images/<file>?key=`
with the picture as the body, from the page `ask_for_image` opens. That key is not a
signature: it is made for one picture, lives a few minutes and is kept in memory (see
`Uploads`). The page runs in a frame with no origin of its own, so the route answers
its preflight and lets any origin read the answer; the key is the whole credential.
"""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import re
import secrets
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote

#: Path prefix of the route.
PREFIX = "/images/"

#: The only file names the route serves: what `generate.finish` writes. No separators,
#: no dots before the extension, so nothing outside the images folder can be named.
_TYPES = {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg",
          "webp": "image/webp", "gif": "image/gif", "mp4": "video/mp4", "webm": "video/webm",
          "flac": "audio/flac", "mp3": "audio/mpeg", "opus": "audio/ogg"}

_NAME = re.compile(rf"^[A-Za-z0-9_-]{{1,100}}\.({'|'.join(_TYPES)})$")

#: A file is read and sent in pieces of this size, so a video is never held whole.
_CHUNK = 256 * 1024
_RANGE = re.compile(r"^bytes=(\d*)-(\d*)$")


def _span(header: str, size: int) -> tuple[int, int] | None:
    """(first byte, length) for a `Range` header over a file of `size` bytes. None for
    one that cannot be met. Only a single range is taken, which is what a player sends."""
    match = _RANGE.fullmatch(header.strip())
    if not match or not (match.group(1) or match.group(2)):
        return None
    if not match.group(1):  # the last n bytes
        length = min(int(match.group(2)), size)
        return (size - length, length) if length else None
    first = int(match.group(1))
    last = min(int(match.group(2)), size - 1) if match.group(2) else size - 1
    return (first, last - first + 1) if first <= last else None


def signing_key(secret: str) -> bytes:
    """A key for image URLs, derived from a secret: ARTHOUSE_SIGNING_KEY, else the HTTP
    token. Empty without one."""
    if not secret:
        return b""
    return hmac.new(secret.encode(), b"arthouse image urls v1", hashlib.sha256).digest()


#: Letters and digits of a signature: none that reads like another (no 0/o, 1/l/i).
_ALPHABET = "abcdefghjkmnpqrstuvwxyz23456789"


def sign(name: str, key: bytes) -> str:
    """A short signature in three groups, like `k3fw-9xqp-m2ta`.

    The URL is copied into the chat by a language model, and a model drops or swaps a
    character of a long run of hex now and then (seen on a pod: 31 of 32 characters,
    and the chat showed "Image unavailable"). Twelve characters in groups survive that
    copy far better, and their ~59 bits are still far out of reach of guessing over
    HTTP."""
    number = int.from_bytes(hmac.new(key, name.encode(), hashlib.sha256).digest()[:8], "big")
    chars = []
    for _ in range(12):
        number, index = divmod(number, len(_ALPHABET))
        chars.append(_ALPHABET[index])
    return "-".join("".join(chars[i:i + 4]) for i in range(0, 12, 4))


def _sign_v1(name: str, key: bytes) -> str:
    """The signature of URLs handed out before `sign` was shortened. Still accepted,
    so the images of an older conversation keep showing."""
    return hmac.new(key, name.encode(), hashlib.sha256).hexdigest()[:32]


def url_for(image_path: str, public_url: str, key: bytes) -> str | None:
    """The URL that serves a saved image, or None for a file the route would refuse."""
    name = Path(image_path).name
    if not _NAME.fullmatch(name):
        return None
    url = f"{public_url.rstrip('/')}{PREFIX}{quote(name)}"
    return f"{url}?sig={sign(name, key)}" if key else url


def download_url(url: str) -> str:
    """The same file as `url` (one of `url_for`), for the browser to save rather than show."""
    return f"{url}{'&' if '?' in url else '?'}download=1"


class UploadRefused(ValueError):
    """A picture sent to the route was not taken; the message is for the user."""


class Uploads:
    """The pictures the route is waiting for: one key each, for a while.

    `open` is called when a page is shown; `take` when the page sends the picture.
    `store(name, data)` keeps it and returns what the page is told. A picture may be
    sent again while its key lives, and then replaces the one before."""

    #: Seconds a key lives, how many can be open at once, and the largest body taken.
    LIFETIME = 15 * 60
    OPEN_AT_ONCE = 8

    def __init__(self, store: Callable[[str, bytes], dict[str, Any]], max_bytes: int) -> None:
        self.store = store
        self.max_bytes = max_bytes
        self._open: dict[str, tuple[str, float]] = {}

    def open(self, name: str) -> str:
        """A fresh key for the picture that will be stored as `name`."""
        now = time.monotonic()
        self._open = {n: (k, until) for n, (k, until) in self._open.items() if until > now}
        while len(self._open) >= self.OPEN_AT_ONCE:
            del self._open[next(iter(self._open))]
        key = secrets.token_urlsafe(18)
        self._open[name] = (key, now + self.LIFETIME)
        return key

    def close(self, name: str) -> None:
        """Forget the key for `name`: a page that sends one file per key is done with it."""
        self._open.pop(name, None)

    def expects(self, name: str, key: str) -> bool:
        found = self._open.get(name)
        return (found is not None and found[1] > time.monotonic()
                and hmac.compare_digest(found[0].encode(), key.encode()))


#: What a page in a frame with no origin needs to be allowed to send and to read.
_CORS = [(b"access-control-allow-origin", b"*")]
_PREFLIGHT = [*_CORS, (b"access-control-allow-methods", b"POST"),
              (b"access-control-allow-headers", b"content-type"),
              (b"access-control-max-age", b"600")]


class ImageRoute:
    """ASGI app serving `GET /images/<file>` from one folder and, with `uploads`,
    taking `POST /images/<file>?key=` for the pictures it is waiting for."""

    def __init__(self, images_dir: Path, key: bytes, uploads: Uploads | None = None) -> None:
        self.images_dir = images_dir
        self.key = key
        self.uploads = uploads

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if self.uploads is not None and scope.get("method") in ("POST", "OPTIONS"):
            status, headers, body = await self._take(scope, receive)
        else:
            status, headers, body = self._respond(scope)
        if isinstance(body, bytes):
            await send({"type": "http.response.start", "status": status, "headers": [
                (b"content-length", str(len(body)).encode()), *headers]})
            await send({"type": "http.response.body",
                        "body": b"" if scope.get("method") == "HEAD" else body})
            return
        path, first, length = body
        await send({"type": "http.response.start", "status": status, "headers": [
            (b"content-length", str(length).encode()), *headers]})
        if scope.get("method") == "HEAD":
            await send({"type": "http.response.body", "body": b""})
            return
        with path.open("rb") as file:
            file.seek(first)
            while length > 0:
                piece = file.read(min(_CHUNK, length))
                if not piece:
                    break
                length -= len(piece)
                await send({"type": "http.response.body", "body": piece,
                            "more_body": length > 0})
        if length > 0:  # the file shrank under us: end the body rather than hang
            await send({"type": "http.response.body", "body": b""})

    async def _take(self, scope: dict[str, Any], receive: Any,
                    ) -> tuple[int, list[tuple[bytes, bytes]], bytes]:
        name = scope["path"][len(PREFIX):]
        query = parse_qs(scope.get("query_string", b"").decode("latin-1"))
        if not self.uploads.expects(name, (query.get("key") or [""])[0]):
            # The same answer to a preflight and to the picture: nothing to learn here.
            return self._told(403, {"error": "this page has expired: ask for it again"})
        if scope["method"] == "OPTIONS":
            return 204, _PREFLIGHT, b""
        body = bytearray()
        while True:
            message = await receive()
            if message["type"] != "http.request":
                return self._told(400, {"error": "the picture did not arrive whole"})
            body += message.get("body", b"")
            if len(body) > self.uploads.max_bytes:
                return self._told(413, {"error": "the picture is too large"})
            if not message.get("more_body"):
                break
        try:
            # Off the event loop: storing a video means decoding and encoding it.
            answer = await asyncio.to_thread(self.uploads.store, name, bytes(body))
            return self._told(200, answer)
        except UploadRefused as exc:
            return self._told(422, {"error": str(exc)})

    @staticmethod
    def _told(status: int, answer: dict[str, Any]) -> tuple[int, list[tuple[bytes, bytes]], bytes]:
        return status, [(b"content-type", b"application/json"), *_CORS], json.dumps(answer).encode()

    def _respond(self, scope: dict[str, Any],
                 ) -> tuple[int, list[tuple[bytes, bytes]], bytes | tuple[Path, int, int]]:
        """Status, headers and the body: bytes, or (file, first byte, length) to send
        from disk."""
        text = [(b"content-type", b"text/plain")]
        if scope.get("method") not in ("GET", "HEAD"):
            return 405, [*text, (b"allow", b"GET, HEAD")], b"method not allowed"
        name = scope["path"][len(PREFIX):]
        match = _NAME.fullmatch(name)
        if not match:
            return 404, text, b"not found"
        query = parse_qs(scope.get("query_string", b"").decode("latin-1"))
        if self.key:
            given = (query.get("sig") or [""])[0]
            if not any(hmac.compare_digest(given.encode(), good.encode())
                       for good in (sign(name, self.key), _sign_v1(name, self.key))):
                return 403, text, b"forbidden"
        path = self.images_dir / name
        if not path.is_file():
            return 404, text, b"not found"
        kind = _TYPES[match.group(1).lower()]
        size = path.stat().st_size
        headers = [(b"content-type", kind.encode()),
                   (b"cache-control", b"private, max-age=86400"),
                   (b"x-content-type-options", b"nosniff"),
                   (b"accept-ranges", b"bytes")]
        if query.get("download") == ["1"]:  # `_NAME` leaves nothing in it to escape
            headers.append((b"content-disposition", f'attachment; filename="{name}"'.encode()))
        asked = next((value.decode("latin-1") for name, value in scope.get("headers") or []
                      if name.lower() == b"range"), None)
        if asked is None:
            return 200, headers, (path, 0, size)
        span = _span(asked, size)
        if span is None or span[0] >= size:
            return 416, [*text, (b"content-range", f"bytes */{size}".encode())], b"range not satisfiable"
        first, length = span
        return 206, [*headers, (b"content-range",
                                f"bytes {first}-{first + length - 1}/{size}".encode())], (
            path, first, length)
