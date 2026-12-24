"""Download one model file by link into a ComfyUI model folder on a shared disk.

Only used when arthouse and ComfyUI see the same disk (`ARTHOUSE_COMFYUI_MODELS_DIR`).
Every rule lives here, not in the skill: the chat model may ignore a skill.

- https only, and only from the hosts in `ALLOWED_HOSTS`;
- only `.safetensors`, or `.gguf` for a kind whose package loads it, and the
  downloaded bytes must parse as a header of that format (decided by the first bytes,
  not the name);
- a size cap, checked before any byte is written;
- the header is read first, so a file of the wrong kind is refused without being
  downloaded;
- a sanitized file name, written straight into the kind's folder, never a path;
- an existing file is never replaced;
- keys come from arthouse.keys (HF_TOKEN / CIVITAI_TOKEN in the environment, else the
  one the person saved on the key page), and are sent only to
  the host they belong to, never to the storage a link redirects to;
- a `.pt` or `.pth` file (a pickle, which runs code when it loads) and a `.json` (the
  settings beside the weights of a model that comes as a folder) only from a package's own
  list that pins its sha256 (`install_pinned`), never from a link given in chat; a zip only
  that way too, and only the one file the list names is taken out of it.

The file is fetched in small pieces over parallel connections into a `.part` file
next to the target, then linked into place. When the target is an object store (a
Runpod global volume), the `.part` is put together on a scratch disk and copied over in
one pass first (`scratch`). A connection that breaks or turns slow is
dropped and its piece goes on from where it stopped, so one bad connection cannot
hold the download.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import queue
import re
import shutil
import struct
import threading
import time
import uuid
import zipfile
import zlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

import httpx

from arthouse import keys, weights

#: Host → the service whose key it takes (arthouse.keys). Subdomains are not accepted as
#: the starting point; a redirect to the host's storage is followed without the key.
ALLOWED_HOSTS: dict[str, str] = keys.HOSTS
#: Civitai's two sites: the same models, files and accounts. civitai.red also shows
#: the mature ones, so a link copied from there names that host.
CIVITAI_HOSTS = frozenset({"civitai.com", "civitai.red"})
EXTENSION = ".safetensors"
GGUF = ".gguf"
#: Formats a package's list may also bring, only with their sha256 pinned (`install_pinned`):
#: a pickle runs code when ComfyUI loads it, so only the exact file listed is accepted.
#: Never `.py`: a model folder may ship code, and arthouse does not put code there.
PINNED_EXTENSIONS = (EXTENSION, ".pt", ".pth", ".json")
#: The largest file taken out of a zip: the detectors in one are tens of MB.
MAX_EXTRACTED = 1 << 30
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
THREADS = 8
#: Bytes asked for in one request. Small, so that no connection lives long: a host
#: can slow an old connection to a trickle without closing it.
PIECE = 32 << 20
#: A file is never asked for in more requests than this: the pieces grow instead.
#: Civitai answered 429 to every request after about a hundred on one download link,
#: however long the wait (measured on two 13.5 GB files).
MAX_PIECES = 64
#: A connection that brought less than SLOW_RATE bytes a second over SLOW_WINDOW
#: seconds is dropped; the piece goes on over a new one. Each time that happens the
#: window doubles for that piece, up to SLOW_WINDOW_MAX, so a link that is slow as a
#: whole is not reconnected over and over.
SLOW_WINDOW = 15.0
SLOW_WINDOW_MAX = 120.0
SLOW_RATE = 256 << 10
_SLOW = "the connection was too slow"
#: Requests in a row that may bring nothing before the download fails.
ATTEMPTS = 3
#: A host that answers "too many requests" or "unavailable" is asked again for that
#: piece after a pause that doubles up to BUSY_PAUSE_MAX seconds, BUSY_ATTEMPTS times
#: in a row. A file of many gigabytes in parallel pieces meets these answers.
BUSY_STATUS = frozenset({429, 502, 503, 504})
BUSY_ATTEMPTS = 8
BUSY_PAUSE = 2.0
BUSY_PAUSE_MAX = 30.0
_BUSY = "the host is busy"
#: A safetensors header larger than this is not a model file.
MAX_HEADER = 100 << 20
#: Largest header read ahead of the download. A larger one is checked afterwards.
PEEK_HEADER = 16 << 20
_SAFE_CHARS = re.compile(r"[^A-Za-z0-9._-]+")


class InstallError(Exception):
    """A request that was refused or a download that failed. The message is for the user."""


@dataclass(frozen=True)
class Installed:
    name: str
    path: Path
    size: int
    #: The Civitai model version this file is, when the link was a Civitai one.
    civitai_version: int | None = None
    #: The name of the package's file its weights were compared with, if any.
    checked: str | None = None


def check_url(url: str) -> tuple[str, str]:
    """(url, host) when the link may be fetched. Raises InstallError otherwise."""
    if not isinstance(url, str) or not url.strip():
        raise InstallError("give the link to the file")
    url = url.strip()
    parts = urlsplit(url)
    if parts.scheme != "https":
        raise InstallError("only https links are accepted")
    if parts.username or parts.password:
        raise InstallError("the link may not carry a user name or password")
    host = (parts.hostname or "").lower()
    host = host.removeprefix("www.")
    if host not in ALLOWED_HOSTS:
        allowed = ", ".join(sorted(ALLOWED_HOSTS))
        raise InstallError(f"host '{parts.hostname}' is not accepted; links must be from {allowed}")
    if parts.port not in (None, 443):
        raise InstallError("the link may not name a port")
    return url, host


_HF_FILE = re.compile(r"^/((?:datasets/)?[^/]+/[^/]+)/(?:resolve|blob)/")


def gated_refusal(status: int, url: str, with_token: bool) -> str:
    """What to tell the person when Hugging Face refuses a file of a gated repository:
    its terms are accepted per account, on the repository's page."""
    match = _HF_FILE.match(urlsplit(url).path)
    page = f"https://huggingface.co/{unquote(match.group(1))}" if match else "the repository's page"
    if not with_token:
        return (f"Hugging Face refused the download (HTTP {status}): the repository is gated. "
                f"It needs the person's Hugging Face key, of an account that accepted its "
                f"terms at {page}.")
    return (f"Hugging Face refused the download (HTTP {status}): the repository is gated. "
            f"Open {page} signed in with the account of the Hugging Face key and accept its "
            "terms, then "
            "try again. A fine-grained token also needs read access to public gated "
            "repositories.")


_CIVITAI_PAGE = re.compile(r"/models/\d+(/[^/]*)?/?$")


def resolve_page_link(url: str, host: str) -> str:
    """The download link behind a Civitai model page link that names its version.

    `civitai.com/models/<id>/<slug>?modelVersionId=<n>` (or the same on civitai.red) is
    the page people copy from the browser; the file is at `/api/download/models/<n>` of
    that host. A page link without the
    version is refused: a model has several versions, each a different file.
    """
    parts = urlsplit(url)
    if host not in CIVITAI_HOSTS or not _CIVITAI_PAGE.match(parts.path):
        return url
    version = (parse_qs(parts.query).get("modelVersionId") or [""])[0]
    if not version.isdigit():
        raise InstallError(
            "this is the page of a model, which can have several versions. Give the link "
            "of one version (it has modelVersionId=...) or the file's download link")
    return f"https://{host}/api/download/models/{version}"


_CIVITAI_DOWNLOAD = re.compile(r"/api/download/models/(\d+)/?$")


def civitai_version_of(url: str, host: str) -> int | None:
    """The model version id in a Civitai download link, or None for any other link."""
    match = _CIVITAI_DOWNLOAD.search(urlsplit(url).path) if host in CIVITAI_HOSTS else None
    return int(match.group(1)) if match else None


def listed_name(model: dict) -> str:
    """The file an entry of a package's (or add-on's) list gives, before `sanitize_name`."""
    return str(model.get("extract") or model.get("filename")
               or unquote(urlsplit(str(model.get("url", ""))).path).rsplit("/", 1)[-1])


def sanitize_name(raw: str, extensions: tuple[str, ...] = (EXTENSION,)) -> str:
    """A bare model file name with only safe characters, ending in one of `extensions`.
    Raises InstallError."""
    base = unquote(raw or "").replace("\\", "/").rsplit("/", 1)[-1].strip()
    ext = next((e for e in extensions if base.lower().endswith(e)), None)
    if ext is None:
        raise InstallError(f"only {' or '.join(extensions)} files can be installed "
                           f"(got '{base or raw}')")
    stem = _SAFE_CHARS.sub("_", base[: -len(ext)]).strip("._-")
    if not stem:
        raise InstallError(f"'{raw}' does not give a usable file name")
    return stem[:150] + ext


def _disposition_name(header: str | None) -> str | None:
    if not header:
        return None
    star = re.search(r"filename\*\s*=\s*[^']*'[^']*'([^;]+)", header, re.IGNORECASE)
    if star:
        return unquote(star.group(1).strip().strip('"'))
    plain = re.search(r'filename\s*=\s*"?([^";]+)"?', header, re.IGNORECASE)
    return plain.group(1).strip() if plain else None


class KeyNeeded(InstallError):
    """The host refused a download that went without the person's key: asking for the
    key (arthouse.keys.ask) and trying again may get it."""

    def __init__(self, message: str, service: str) -> None:
        super().__init__(message)
        self.service = service


def _auth(host: str) -> dict[str, str]:
    token = keys.token(ALLOWED_HOSTS[host])
    return {"Authorization": f"Bearer {token}"} if token else {}


@dataclass(frozen=True)
class _Probe:
    url: str            # final address after redirects
    headers: dict[str, str]
    size: int
    ranges: bool
    filename: str | None


def _probe(client: httpx.Client, url: str, host: str) -> _Probe:
    """Follow redirects by hand, so the token never leaves its own host."""
    current, headers = url, _auth(host)
    keyless = not headers  # decided by what is sent, not by a key saved meanwhile
    for _ in range(10):
        with client.stream("GET", current, headers={**headers, "Range": "bytes=0-0"}) as r:
            if r.is_redirect:
                nxt = str(r.url.join(r.headers.get("location", "")))
                if urlsplit(nxt).scheme != "https":
                    raise InstallError("the link redirects to a non-https address")
                if (urlsplit(nxt).hostname or "").lower() != (urlsplit(current).hostname or "").lower():
                    headers = {}
                current = nxt
                continue
            if r.status_code in (401, 403):
                service = ALLOWED_HOSTS[host]
                if r.headers.get("x-error-code") == "GatedRepo":
                    message = gated_refusal(r.status_code, current, not keyless)
                    if keyless:
                        raise KeyNeeded(message, service)
                    raise InstallError(message)
                if keyless and current == url:
                    raise KeyNeeded(f"the host refused the download (HTTP {r.status_code}): "
                                    f"it needs the person's {keys.SERVICES[service].title} key.",
                                    service)
                raise InstallError(f"the host refused the download (HTTP {r.status_code}).")
            if r.status_code == 404:
                raise InstallError("the host has no file at that link (HTTP 404)")
            name = _disposition_name(r.headers.get("content-disposition"))
            if r.status_code == 206:
                match = re.search(r"/(\d+)\s*$", r.headers.get("content-range", ""))
                if not match:
                    raise InstallError("the host did not say how large the file is")
                return _Probe(current, headers, int(match.group(1)), True, name)
            if r.status_code == 200:
                length = r.headers.get("content-length")
                if not length:
                    raise InstallError("the host did not say how large the file is")
                return _Probe(current, headers, int(length), False, name)
            raise InstallError(f"the host answered HTTP {r.status_code}")
    raise InstallError("the link redirects too many times")


def _fetch(client: httpx.Client, probe: _Probe, part: Path) -> None:
    size = probe.size
    with open(part, "wb") as f:
        f.truncate(size)
    if not probe.ranges:
        pos, why = _fetch_range(client, probe, part, None)
        if pos != size:
            raise InstallError(f"download failed: {why or f'{pos} of {size} bytes'}")
        return
    pieces: queue.SimpleQueue[tuple[int, int]] = queue.SimpleQueue()
    piece = max(PIECE, -(-size // MAX_PIECES))
    for start in range(0, size, piece):
        pieces.put((start, min(size, start + piece) - 1))
    errors: list[str] = []
    failed = threading.Event()

    def work() -> None:
        while not failed.is_set():
            try:
                start, end = pieces.get_nowait()
            except queue.Empty:
                return
            empty, busy, window = 0, 0, SLOW_WINDOW
            while start <= end and not failed.is_set():
                try:
                    pos, why = _fetch_range(client, probe, part, (start, end), window)
                except InstallError as exc:
                    pos, why, empty = start, str(exc), ATTEMPTS
                if why.startswith(_BUSY) and pos == start and busy < BUSY_ATTEMPTS:
                    failed.wait(min(BUSY_PAUSE * 2 ** busy, BUSY_PAUSE_MAX))
                    busy += 1
                    continue
                busy = 0
                if why == _SLOW:
                    window = min(window * 2, SLOW_WINDOW_MAX)
                empty = 0 if pos > start else empty + 1
                if empty >= ATTEMPTS:
                    errors.append(f"bytes {start}-{end}: {why or 'no data'}")
                    failed.set()
                    return
                start = pos

    threads = [threading.Thread(target=work) for _ in range(min(THREADS, pieces.qsize()))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise InstallError("download failed: " + "; ".join(errors))


def _fetch_range(client: httpx.Client, probe: _Probe, part: Path,
                 span: tuple[int, int] | None, window: float = SLOW_WINDOW) -> tuple[int, str]:
    """Write the host's bytes for `span` (the whole file when None) into `part`.

    Returns the position reached and, when that is short of the end, why: the
    connection broke, or it turned slow and was dropped. The caller asks again from
    that position. Raises InstallError for an answer that asking again cannot fix.
    """
    start, end = span if span else (0, probe.size - 1)
    headers = dict(probe.headers)
    if span:
        headers["Range"] = f"bytes={start}-{end}"
    pos = start
    try:
        with client.stream("GET", probe.url, headers=headers) as r, open(part, "r+b") as f:
            if span and r.status_code in BUSY_STATUS:
                return pos, f"{_BUSY} (HTTP {r.status_code})"
            if r.status_code != (206 if span else 200):
                raise InstallError(f"HTTP {r.status_code}")
            f.seek(start)
            mark, mark_pos = time.monotonic(), pos
            for chunk in r.iter_bytes():
                if pos + len(chunk) > end + 1:
                    raise InstallError("the host sent more bytes than it announced")
                f.write(chunk)
                pos += len(chunk)
                now = time.monotonic()
                if span and now - mark >= window:
                    if pos - mark_pos < SLOW_RATE * (now - mark):
                        return pos, _SLOW
                    mark, mark_pos = now, pos
    except (httpx.HTTPError, OSError) as exc:
        return pos, str(exc) or type(exc).__name__
    return pos, "" if pos == end + 1 else "the connection closed early"


def _peek_header(client: httpx.Client, probe: _Probe, fmt: str = "safetensors") -> dict | None:
    """The file's tensors, {name: {"shape": [...]}}, read from the host before anything
    is downloaded.

    None when they cannot be read this way (no byte ranges, or a very large header): the
    file is then checked after the download, as before.
    """
    if not probe.ranges:
        return None

    def read(start: int, end: int) -> bytes | None:
        r = client.get(probe.url, headers={**probe.headers, "Range": f"bytes={start}-{end}"})
        return r.content if r.status_code == 206 and len(r.content) == end - start + 1 else None

    try:
        head = read(0, 15) if probe.size >= 16 else None
        if head is None:
            return None
        found = weights.kind_of(head)
        if found != fmt:
            raise InstallError(f"the file is not a {fmt} file")
        if fmt == "gguf":
            raw = read(0, min(probe.size, PEEK_HEADER) - 1)
            if raw is None:
                return None
            try:
                return _as_header(weights.gguf_shapes(io.BytesIO(raw)))
            except weights.HeaderError as exc:
                if "ends early" in str(exc):
                    return None
                raise InstallError(f"the file is not a usable GGUF file: {exc}") from None
        (length,) = struct.unpack("<Q", head[:8])
        if length < 2 or 8 + length > probe.size:
            raise InstallError("the file is not a safetensors file")
        if length > PEEK_HEADER:
            return None
        raw = read(8, 8 + length - 1)
    except httpx.HTTPError:
        return None
    if raw is None:
        return None
    try:
        header = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise InstallError("the file is not a safetensors file") from None
    if not isinstance(header, dict):
        raise InstallError("the file is not a safetensors file")
    return header


def _as_header(shapes: dict[str, tuple[int, ...]]) -> dict:
    return {name: {"shape": list(shape)} for name, shape in shapes.items()}


def check_file(path: Path) -> dict:
    """The tensors of a downloaded file, as a safetensors header holds them. Raises
    InstallError when the file is neither format, or breaks a limit."""
    with open(path, "rb") as f:
        kind = weights.kind_of(f.read(16))
    if kind == "gguf":
        try:
            with open(path, "rb") as f:
                return _as_header(weights.gguf_shapes(f))
        except weights.HeaderError as exc:
            raise InstallError(f"the file is not a usable GGUF file: {exc}") from None
    return check_safetensors(path)


def reference_header(path: Path) -> dict:
    """The tensors of an installed reference file, of either format."""
    if path.suffix.lower() == GGUF:
        return check_file(path)
    return check_safetensors(path)


def check_safetensors(path: Path) -> dict:
    """The file's safetensors header. Raises InstallError if it has none."""
    with open(path, "rb") as f:
        head = f.read(8)
        if len(head) != 8:
            raise InstallError("the file is too small to be a safetensors file")
        (length,) = struct.unpack("<Q", head)
        if length < 2 or length > MAX_HEADER or 8 + length > path.stat().st_size:
            raise InstallError("the file is not a safetensors file")
        try:
            header = json.loads(f.read(length).decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            raise InstallError("the file is not a safetensors file") from None
    if not isinstance(header, dict):
        raise InstallError("the file is not a safetensors file")
    return header


#: Share of the reference model's tensors that a file must have, with the same shape,
#: to count as the same model family. Fine-tunes and new versions keep the layout;
#: another family (SDXL next to Anima, say) shares almost nothing.
SAME_FAMILY = 0.9


#: Prefixes a diffusion model's tensors are saved under. The same weights come as
#: `model.diffusion_model.blocks...` in one file and `net.blocks...` in another, and
#: ComfyUI loads both. A full checkpoint also carries a VAE and a text encoder under
#: other prefixes; only the diffusion model is compared.
_PREFIXES = ("model.diffusion_model.", "diffusion_model.", "net.")


#: Tensors a quantised file (scaled fp8, say) adds beside each weight: not layers.
_QUANT_EXTRAS = (".scale_weight", ".weight_scale", ".scale_input", ".input_scale",
                 ".comfy_quant", "scaled_fp8", ".weight_s_rel", ".weight_s_channel",
                 ".weight_codebook")


def _shapes(header: dict) -> dict[str, tuple]:
    shapes = {k: v for k, v in weights.layer_shapes(weights.shapes_of_header(header)).items()
              if not k.endswith(_QUANT_EXTRAS)}
    for prefix in _PREFIXES:
        inside = {k[len(prefix):]: v for k, v in shapes.items() if k.startswith(prefix)}
        if len(inside) * 2 >= len(shapes) and inside:
            return inside
    return shapes


def _same_shape(a: tuple | None, b: tuple) -> bool:
    """Equal, but for a width one of the files does not give (a packed weight)."""
    return a is not None and len(a) == len(b) and all(
        x == y or x is None or y is None for x, y in zip(a, b))


def check_same_family(candidate: dict, reference: dict, reference_name: str) -> None:
    """Raise InstallError unless `candidate` has the reference model's tensor layout:
    nearly all of its weights, with the same shapes.

    Weights the reference does not have are fine: a fine-tune can carry more blocks of
    the same kind, and ComfyUI counts the blocks from the file.
    """
    ref = _shapes(reference)
    if not ref:
        return
    new = _shapes(candidate)
    matching = sum(1 for k, shape in ref.items() if _same_shape(new.get(k), shape))
    if matching / len(ref) < SAME_FAMILY:
        raise InstallError(
            f"this file is not the same kind of model as '{reference_name}': only "
            f"{matching} of its {len(ref)} weights match. The workflow and the prompt "
            "guide are made for that model, so this file would not work with them.")


def check_lora_fits(candidate: dict, model: dict, model_name: str) -> None:
    """Raise InstallError when a LoRA's layers are not the model's: it was made for
    another model, and would load without changing anything."""
    if weights.lora_fits(weights.shapes_of_header(candidate),
                         weights.shapes_of_header(model)) == "no":
        raise InstallError(
            f"this LoRA was not made for the model of this package: the layers it changes "
            f"are not in '{model_name}', or have another size there. If its page has a "
            "version for this one (a \"pruned\" file, say), use that.")


def size_of(url: str, *, transport: httpx.BaseTransport | None = None) -> int:
    """How many bytes the file behind `url` has, asked of its host. Blocking."""
    url, host = check_url(url)
    url = resolve_page_link(url, host)
    with httpx.Client(transport=transport, follow_redirects=False,
                      timeout=httpx.Timeout(30.0, connect=20.0)) as client:
        return _probe(client, url, host).size


def _place(part: Path, dest: Path) -> None:
    """Move `part` to `dest` without ever replacing an existing file."""
    try:
        os.link(part, dest)          # fails if dest exists, atomically
    except FileExistsError:
        raise InstallError(f"'{dest.name}' already exists; nothing was replaced") from None
    except OSError:
        if dest.exists():
            raise InstallError(f"'{dest.name}' already exists; nothing was replaced") from None
        os.rename(part, dest)
        return
    part.unlink()


def _land(part: Path, dest: Path) -> None:
    """`_place`, for a part that may have been put together on a scratch disk: copied
    beside `dest` in one pass first (under a hidden name ComfyUI does not list)."""
    if part.parent == dest.parent:
        _place(part, dest)
        return
    staged = dest.parent / part.name
    try:
        shutil.copyfile(part, staged)
        _place(staged, dest)
    finally:
        staged.unlink(missing_ok=True)


def install(url: str, folder: Path, *, name: str | None, max_bytes: int,
            reference: Path | None = None, lora_of: Path | None = None,
            extensions: tuple[str, ...] = (EXTENSION,),
            scratch: Path | None = None,
            reference_url: str | None = None,
            ready: Callable[[str, int, str], None] | None = None,
            transport: httpx.BaseTransport | None = None) -> Installed:
    """Download `url` into `folder`. Blocking; run it in a thread.

    With `reference` (an installed file of the same kind, such as the package's default
    model), the download must have that file's tensor layout, or it is discarded. With
    `lora_of` (the package's model file), the download is a LoRA that must change that
    model's layers. `extensions` are the formats the kind takes. With `scratch` (see
    PluginSettings.scratch_dir), the pieces are written there and the whole file is
    copied into `folder` at the end.

    When `reference` is not on the disk (a package's own model that was deleted), its
    header is read from `reference_url`, where the package gets it. `ready(name, size,
    source)`, with the name the host gives the file as `source`, is called once every check
    before the download has passed; what it raises stops it."""
    url, host = check_url(url)
    url = resolve_page_link(url, host)
    if name is not None:
        name = sanitize_name(name, extensions)
    else:
        path_name = unquote(urlsplit(url).path).rsplit("/", 1)[-1]
        if "." in path_name:     # a named file must have its extension; civitai ids have no dot
            name = sanitize_name(path_name, extensions)
    if name is not None and (folder / name).exists():
        raise InstallError(f"'{name}' already exists in {folder.name}; nothing was replaced")

    with httpx.Client(transport=transport, follow_redirects=False,
                      timeout=httpx.Timeout(30.0, connect=20.0)) as client:
        probe = _probe(client, url, host)
        if name is None:
            if not probe.filename:
                raise InstallError("the link does not name its file; pass `name`")
            name = sanitize_name(probe.filename, extensions)
        if probe.size > max_bytes:
            raise InstallError(f"the file is {probe.size / 2**20:.0f} MB; the limit is "
                               f"{max_bytes / 2**20:.0f} MB for this kind of file")
        if probe.size <= 16:
            raise InstallError("the file is too small to be a model file")
        fmt = "gguf" if name.lower().endswith(GGUF) else "safetensors"
        dest = folder / name
        if dest.exists():
            raise InstallError(f"'{name}' already exists in {folder.name}; nothing was replaced")
        family = (reference_header(reference)
                  if reference is not None and reference.is_file() else None)
        if family is None and reference is not None and reference_url:
            family = _header_at(client, reference_url)
        model = (reference_header(lora_of)
                 if lora_of is not None and lora_of.is_file() else None)
        # Read the header first: a file of the wrong kind costs a second, not a download.
        ahead = _peek_header(client, probe, fmt)
        if ahead is not None and family is not None:
            check_same_family(ahead, family, reference.name)
        if ahead is not None and model is not None:
            check_lora_fits(ahead, model, lora_of.name)
        if ready is not None:
            ready(name, probe.size, probe.filename or urlsplit(url).path.rsplit("/", 1)[-1])
        folder.mkdir(parents=True, exist_ok=True)
        work = scratch if scratch is not None else folder
        work.mkdir(parents=True, exist_ok=True)
        part = work / f".{name}.{uuid.uuid4().hex[:8]}.part"
        try:
            _fetch(client, probe, part)
            header = check_file(part)
            with open(part, "rb") as f:
                said = weights.kind_of(f.read(16))
            if (fmt == "gguf") != (said == "gguf"):
                raise InstallError(f"the file is not a {fmt} file")
            if family is not None:
                check_same_family(header, family, reference.name)
            if model is not None:
                check_lora_fits(header, model, lora_of.name)
            _land(part, dest)
        finally:
            part.unlink(missing_ok=True)
    return Installed(name=name, path=dest, size=probe.size,
                     civitai_version=civitai_version_of(url, host),
                     checked=reference.name if family is not None and reference else None)


def _header_at(client: httpx.Client, url: str) -> dict | None:
    """The header of a file at one of the hosts, or None when it cannot be read there."""
    try:
        url, host = check_url(url)
        return _peek_header(client, _probe(client, url, host))
    except (InstallError, httpx.HTTPError):
        return None


def _sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check_sha256(value: object) -> str:
    """A sha256 as 64 lower-case hex digits. Raises InstallError otherwise."""
    if not isinstance(value, str) or not _SHA256.match(value.strip().lower()):
        raise InstallError("the package's list gives no valid sha256 for this file")
    return value.strip().lower()


def _extract(archive: Path, member: str, out: Path, sha256: str) -> None:
    """Write the zip's file `member` (a bare name at its top) to `out`, and check it."""
    try:
        with zipfile.ZipFile(archive) as zf:
            try:
                info = zf.getinfo(member)
            except KeyError:
                raise InstallError(f"the zip has no file '{member}'") from None
            if info.is_dir() or info.file_size > MAX_EXTRACTED:
                raise InstallError(f"'{member}' in the zip is not a file arthouse takes")
            digest = hashlib.sha256()
            with zf.open(info) as src, open(out, "wb") as dst:
                written = 0
                for block in iter(lambda: src.read(1 << 20), b""):
                    written += len(block)
                    if written > MAX_EXTRACTED:
                        raise InstallError(f"'{member}' in the zip is too large")
                    digest.update(block)
                    dst.write(block)
    except zipfile.BadZipFile:
        raise InstallError("the download is not a zip file") from None
    except (RuntimeError, NotImplementedError, zlib.error, EOFError) as exc:
        # An encrypted file, a compression zipfile cannot read, a damaged stream.
        raise InstallError(f"'{member}' could not be taken out of the zip "
                           f"({type(exc).__name__})") from None
    if digest.hexdigest() != sha256:
        raise InstallError(f"'{member}' in the zip is not the file the package lists (its "
                           "sha256 differs); it was not installed")


#: The largest file `install_pinned` downloads unless told otherwise: SAM 3.1 is 1.75 GB.
#: A package's own list passes no limit, since its sha256 decides.
MAX_PINNED = 4 << 30


def install_pinned(url: str, folder: Path, *, name: str, sha256: str,
                   extract: str | None = None, extract_sha256: str | None = None,
                   max_bytes: int = MAX_PINNED, scratch: Path | None = None,
                   transport: httpx.BaseTransport | None = None) -> Installed:
    """Download a file a package's own list names, and keep it only if its sha256 is the
    one listed. Blocking; run it in a thread.

    With `extract`, the download is a zip (checked against `sha256`) and only its file
    `extract` is kept, as `name`, checked against `extract_sha256`. Only for a package's
    list: this is the one way a `.pt`, `.pth` or `.json` file is installed. `scratch` as in `install`."""
    sha256 = check_sha256(sha256)
    if extract is not None:
        extract_sha256 = check_sha256(extract_sha256)
        if not extract or "/" in extract or "\\" in extract or extract.startswith("."):
            raise InstallError(f"'{extract}' is not a file at the top of the zip")
    url, host = check_url(url)
    url = resolve_page_link(url, host)
    name = sanitize_name(name, PINNED_EXTENSIONS)
    dest = folder / name
    if dest.exists():
        raise InstallError(f"'{name}' already exists in {folder.name}; nothing was replaced")
    with httpx.Client(transport=transport, follow_redirects=False,
                      timeout=httpx.Timeout(30.0, connect=20.0)) as client:
        probe = _probe(client, url, host)
        if probe.size <= 16:
            raise InstallError("the file is too small to be a model file")
        if probe.size > max_bytes:
            raise InstallError(f"the file is {probe.size / 2**20:.0f} MB, more than the "
                               f"{max_bytes / 2**20:.0f} MB a listed file may have")
        folder.mkdir(parents=True, exist_ok=True)
        tag = uuid.uuid4().hex[:8]
        work = scratch if scratch is not None else folder
        work.mkdir(parents=True, exist_ok=True)
        part = work / f".{name}.{tag}.part"
        unzipped = work / f".{name}.{tag}.out.part"
        try:
            _fetch(client, probe, part)
            if _sha256_of(part) != sha256:
                raise InstallError("the download is not the file the package lists (its "
                                   "sha256 differs); it was not installed")
            final = part
            if extract is not None:
                _extract(part, extract, unzipped, extract_sha256)
                final = unzipped
            if name.lower().endswith(EXTENSION):
                check_safetensors(final)
            _land(final, dest)
        finally:
            part.unlink(missing_ok=True)
            unzipped.unlink(missing_ok=True)
    return Installed(name=name, path=dest, size=dest.stat().st_size,
                     civitai_version=civitai_version_of(url, host))
