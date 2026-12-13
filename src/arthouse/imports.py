"""Bringing in an image arthouse did not make, so `edit` and `control` can work on it.

Two steps, kept apart so that every way an image arrives ends in the same one:
`fetch` gets the bytes of an image that is online, and `prepared` turns any bytes
into the picture arthouse stores.

`fetch` is given an address by the language model, which may have read it anywhere,
and arthouse often runs beside services with no login (ComfyUI, a local LLM). So it only
talks https on the standard port to an address that is public, checks every redirect
the same way, and connects to the address it checked rather than resolving again.
"""
from __future__ import annotations

import io
import ipaddress
import math
import socket
import time
from collections.abc import Callable
from urllib.parse import urlsplit

import httpx
from PIL import Image, ImageOps, UnidentifiedImageError

#: The largest file taken, and the largest picture decoded (width times height).
MAX_BYTES = 20 * 1024 * 1024
MAX_PIXELS = 50_000_000
#: The kinds of file taken, as Pillow names them.
FORMATS = ("PNG", "JPEG", "WEBP")
#: Sides of a stored picture are multiples of this, as the image models expect, and
#: no side is shorter than `MIN_SIDE`.
SIDE_STEP = 16
MIN_SIDE = 256
REDIRECTS = 3
#: Seconds for the whole download, and for any one wait inside it.
DEADLINE = 30.0
TIMEOUT = 10.0


class ImportFailed(ValueError):
    """The image could not be brought in; the message is for the user."""


def _public(address: str) -> bool:
    ip = ipaddress.ip_address(address)
    if ip.version == 6 and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return ip.is_global


def resolve(host: str) -> list[str]:
    """The addresses `host` answers at."""
    try:
        found = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise ImportFailed(f"the host '{host}' was not found") from exc
    return [info[4][0] for info in found]


def _checked(url: str, resolver: Callable[[str], list[str]]) -> tuple[str, str]:
    """(`url` with the host replaced by an address that was checked, the host)."""
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    if parts.scheme != "https" or not host:
        raise ImportFailed("the link must be an https address")
    if parts.username or parts.password:
        raise ImportFailed("the link must not carry a user name or password")
    try:
        port = parts.port
    except ValueError:
        port = -1
    if port not in (None, 443):
        raise ImportFailed("the link must use the standard https port")
    try:
        ipaddress.ip_address(host)
        addresses = [host]
    except ValueError:
        addresses = resolver(host)
    if not addresses or not all(_public(address) for address in addresses):
        raise ImportFailed("the link does not lead to a public address")
    address = addresses[0]
    netloc = f"[{address}]" if ":" in address else address
    return parts._replace(netloc=netloc, fragment="").geturl(), host


def fetch(url: str, *, transport: httpx.BaseTransport | None = None,
          resolver: Callable[[str], list[str]] = resolve) -> bytes:
    """The bytes at `url`, an image that is online. Raises ImportFailed."""
    started, current = time.monotonic(), url
    # No proxy from the environment: the address is checked here and connected to as
    # checked, which a proxy resolving the name again would undo.
    with httpx.Client(transport=transport, timeout=TIMEOUT, follow_redirects=False,
                      trust_env=False) as client:
        for _ in range(REDIRECTS + 1):
            pinned, host = _checked(current, resolver)
            try:
                with client.stream(
                        "GET", pinned, extensions={"sni_hostname": host},
                        headers={"Host": host, "Accept-Encoding": "identity",
                                 "Accept": "image/*", "User-Agent": "arthouse"}) as response:
                    if response.is_redirect:
                        target = response.headers.get("location", "")
                        current = str(httpx.URL(current).join(target))
                        continue
                    if response.status_code != 200:
                        raise ImportFailed(f"the host answered HTTP {response.status_code}")
                    declared = response.headers.get("content-length", "")
                    if declared.isdigit() and int(declared) > MAX_BYTES:
                        raise ImportFailed(_too_large())
                    data = bytearray()
                    for chunk in response.iter_bytes():
                        data += chunk
                        if len(data) > MAX_BYTES:
                            raise ImportFailed(_too_large())
                        if time.monotonic() - started > DEADLINE:
                            raise ImportFailed("the download took too long")
                    return bytes(data)
            except httpx.HTTPError as exc:
                raise ImportFailed(f"the download failed: {type(exc).__name__}") from exc
    raise ImportFailed("the link redirects too many times")


def _too_large() -> str:
    return f"the file is larger than {MAX_BYTES // (1024 * 1024)} MB"


def stored_size(size: tuple[int, int], area: int) -> tuple[int, int]:
    """The size a picture of `size` is stored at: the same proportions as near as the
    grid allows, about `area` pixels, each side a multiple of `SIDE_STEP`."""
    factor = math.sqrt(area / (size[0] * size[1]))
    return tuple(max(MIN_SIDE, round(side * factor / SIDE_STEP) * SIDE_STEP) for side in size)


def prepared(data: bytes, area: int) -> Image.Image:
    """The picture in `data` as arthouse stores it: upright, opaque, RGB, at
    `stored_size`, and with nothing of the file's own metadata. Raises ImportFailed."""
    try:
        with Image.open(io.BytesIO(data), formats=FORMATS) as img:
            if img.width * img.height > MAX_PIXELS:
                raise ImportFailed(f"the picture is {img.width}x{img.height}: too large to take")
            img.seek(0)
            upright = ImageOps.exif_transpose(img).convert("RGBA")
    except UnidentifiedImageError:
        raise ImportFailed("this is not a PNG, JPEG or WebP image") from None
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise ImportFailed(f"the image could not be read: {exc}") from exc
    opaque = Image.new("RGBA", upright.size, "white")
    opaque.alpha_composite(upright)
    return ImageOps.fit(opaque.convert("RGB"), stored_size(upright.size, area),
                        Image.Resampling.LANCZOS)
