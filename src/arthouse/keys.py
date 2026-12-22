"""The person's Civitai and Hugging Face keys.

A key comes from arthouse's environment (CIVITAI_TOKEN, HF_TOKEN: the Cursor plugin's
variables, a pod's secrets, a Windows variable), or else from the one the person saved
on arthouse's key page, kept in `<data dir>/keys/<service>.key`. The environment wins.

When a download needs a key that is not there, arthouse asks for it once: the key page
is a small form on this computer (127.0.0.1, a path that only this process knows, open
for a few minutes). A client that can open a link for the person (MCP URL-mode
elicitation) is asked to; any other gets the link to show. The key never goes through
the chat, and no tool takes one as an argument.

The civitai MCP server reads the same file (CIVITAI_API_KEY_FILE in .mcp.json) on each
request, so a key saved here reaches its searches too.
"""
from __future__ import annotations

import asyncio
import hmac
import html
import logging
import os
import re
import secrets
import threading
import time
import uuid
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs

import httpx

from arthouse import i18n

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Service:
    name: str
    title: str
    env: str
    create_url: str
    check_url: str
    hint_key: str  # the page's text that says what kind of key to make


SERVICES: dict[str, Service] = {
    "civitai": Service("civitai", "Civitai", "CIVITAI_TOKEN",
                       "https://civitai.com/user/account",
                       "https://civitai.com/api/v1/me", "keys.hint_civitai"),
    "huggingface": Service("huggingface", "Hugging Face", "HF_TOKEN",
                           "https://huggingface.co/settings/tokens",
                           "https://huggingface.co/api/whoami-v2", "keys.hint_huggingface"),
}

#: Download host → its service.
HOSTS = {"civitai.com": "civitai", "civitai.red": "civitai", "huggingface.co": "huggingface"}

#: How long the key page stays open, and how long a tool waits for it after the client
#: opened the link for the person.
PAGE_LIFETIME = 600.0
WAIT_FOR_KEY = 150.0
_KEY = re.compile(r"^[\x21-\x7e]{8,512}$")


def _usable(raw: str | None) -> str | None:
    """A key, or None for nothing, blanks, or a `${...}` its client did not replace."""
    value = (raw or "").strip()
    return value if value and "${" not in value else None


def key_file(data_dir: Path, service: str) -> Path:
    return data_dir / "keys" / f"{SERVICES[service].name}.key"


def from_environment(service: str) -> str | None:
    return _usable(os.environ.get(SERVICES[service].env))


def saved(data_dir: Path, service: str) -> str | None:
    """The key on the key page's file: read again on every call, since more than one
    arthouse process (a chat and the Code tab) may share it."""
    try:
        first = key_file(data_dir, service).read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError):
        return None
    return _usable(first[0]) if first else None


def token_for(data_dir: Path, service: str) -> str | None:
    return from_environment(service) or saved(data_dir, service)


#: arthouse's data folder, once the server read its settings (see `use`).
_data_dir: Path | None = None


def use(data_dir: Path) -> None:
    """Where the saved keys are: arthouse's data folder (the server sets it)."""
    global _data_dir
    _data_dir = data_dir


def token(service: str) -> str | None:
    """The key to send for `service`: the environment's, else the saved one."""
    return token_for(_data_dir, service) if _data_dir else from_environment(service)


def source(data_dir: Path, service: str) -> str | None:
    """Where the key in use comes from: "environment", "saved" or None."""
    if from_environment(service):
        return "environment"
    return "saved" if saved(data_dir, service) else None


def valid(key: str) -> bool:
    """Printable ASCII with no space, the shape of every Civitai and Hugging Face key."""
    return bool(_KEY.match(key))


def save(data_dir: Path, service: str, key: str) -> None:
    key = key.strip()
    if not valid(key):
        raise ValueError("not a key")
    path = key_file(data_dir, service)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}")
    # Created readable by its owner only where the system has such modes; on Windows
    # the per-user folder's own permissions are what keeps it.
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as out:
            out.write(key + "\n")
        for attempt in range(5):  # Windows refuses a replace while another reads it
            try:
                os.replace(tmp, path)
                break
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.1)
    finally:
        tmp.unlink(missing_ok=True)


def clear(data_dir: Path, service: str) -> None:
    key_file(data_dir, service).unlink(missing_ok=True)


def check(service: str, key: str, *, transport: httpx.BaseTransport | None = None
          ) -> tuple[str, str | None]:
    """("accepted", account name), ("refused", None), or ("unverified", None) when the
    site could not be asked: only a 401 or 403 is a refusal."""
    try:
        with httpx.Client(transport=transport, timeout=httpx.Timeout(10.0, connect=5.0),
                          follow_redirects=False) as client:
            r = client.get(SERVICES[service].check_url,
                           headers={"Authorization": f"Bearer {key}", "user-agent": "arthouse"})
    except httpx.HTTPError:
        return "unverified", None
    if r.status_code in (401, 403):
        return "refused", None
    if r.status_code != 200:
        return "unverified", None
    try:
        body = r.json()
    except ValueError:
        return "accepted", None
    name = (body.get("username") or body.get("name")) if isinstance(body, dict) else None
    return "accepted", str(name)[:80] if name else None


# --- the key page -----------------------------------------------------------------


def _language(accept: str | None) -> str:
    tables = i18n.tables()
    for part in (accept or "").split(","):
        tag = part.split(";")[0].strip()
        if tag in tables:
            return tag
        base = tag.split("-")[0].lower()
        for known in tables:
            if known.split("-")[0].lower() == base and base:
                return known
    return "en"


def _texts(tag: str) -> dict[str, str]:
    tables = i18n.tables()
    out = {k: v for k, v in tables["en"].items() if k.startswith("keys.")}
    out.update({k: v for k, v in tables.get(tag, {}).items() if k.startswith("keys.")})
    return out


_STYLE = """
:root{color-scheme:light dark;--bg:#f6f5f2;--card:#fff;--fg:#1d1c1a;--muted:#5f5b55;
--line:color-mix(in srgb,#1d1c1a 10%,transparent);--field:#8a857c;--accent:#3b5bdb;
--accent-press:color-mix(in srgb,#3b5bdb 88%,#000);--ok:#2b7a3d;--warn:#8a5a00;--err:#b42318}
@media (prefers-color-scheme:dark){:root{--bg:#161514;--card:#201f1d;--fg:#ecebe8;
--muted:#a8a39b;--line:color-mix(in srgb,#ecebe8 12%,transparent);--field:#77726a;
--accent:#91a7ff;--accent-press:color-mix(in srgb,#91a7ff 88%,#fff);--ok:#6cc183;
--warn:#e0b25c;--err:#ff8a7a}}
*{box-sizing:border-box}
body{margin:0;min-height:100vh;display:grid;place-items:center;background:var(--bg);
color:var(--fg);font:16px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif;padding:24px}
main{width:100%;max-width:440px;background:var(--card);border:1px solid var(--line);
border-radius:12px;padding:28px}
main>:last-child{margin-bottom:0}
h1{font-size:1.25rem;font-weight:600;line-height:1.3;margin:0 0 8px}
p{margin:0 0 16px;color:var(--muted)}
form{margin-top:24px}
label{display:block;font-weight:600;margin-bottom:8px}
input{width:100%;font:inherit;padding:10px 12px;border:1px solid var(--field);
border-radius:8px;background:var(--bg);color:var(--fg)}
input[aria-invalid=true]{border-color:var(--err)}
input:focus{border-color:var(--accent)}
input:focus-visible,button:focus-visible,a:focus-visible{outline:2px solid var(--accent);
outline-offset:2px}
.row{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin-top:20px}
button{font:inherit;font-weight:600;padding:10px 18px;border-radius:8px;cursor:pointer;
border:1px solid var(--accent);background:var(--accent);color:#fff}
@media (prefers-color-scheme:dark){button{color:#10131f}}
button:hover{background:var(--accent-press)}
button:active{transform:scale(.98)}
button.quiet{background:transparent;border-color:var(--field);color:var(--fg)}
button.quiet:hover{background:var(--bg)}
@media (prefers-reduced-motion:no-preference){button,input{transition:background-color .15s,
border-color .15s,transform .15s cubic-bezier(.22,1,.36,1)}}
a{color:var(--accent)}
.note{font-size:.875rem;line-height:1.43;margin:16px 0 0}
.note+.note{margin-top:8px}
.hint{font-size:.875rem;line-height:1.43;margin:0 0 8px}
.err{font-size:.875rem;margin:8px 0 0;color:var(--err)}
.ok{color:var(--ok)}.warn{color:var(--warn)}
@media (max-width:480px){body{padding:16px}main{padding:24px}}
"""


def _page(t: dict[str, str], service: Service, *, state: str = "form", csrf: str = "",
          message: str = "", account: str | None = None, env_active: bool = False,
          has_saved: bool = False) -> str:
    def T(key: str, **values: str) -> str:
        text = t.get(key, key)
        for name, value in values.items():
            text = text.replace("{" + name + "}", value)
        return html.escape(text)

    title = T("keys.title", service=service.title)
    head = title
    back = f"<p>{T('keys.back_to_chat')}</p>"
    hidden = f'<input type="hidden" name="csrf" value="{html.escape(csrf)}">'
    if state == "done":
        body = (f'<h1>{title}</h1><p class="ok" role="status">'
                + (T("keys.saved_as", account=account) if account else T("keys.saved"))
                + f"</p>{back}")
    elif state == "unverified":
        body = f'<h1>{title}</h1><p class="warn" role="status">{T("keys.saved_unverified")}</p>{back}'
    elif state == "cleared":
        body = f'<h1>{title}</h1><p role="status">{T("keys.cleared")}</p>{back}'
    elif state == "confirm_clear":
        body = (f"<h1>{title}</h1><p>{T('keys.confirm_clear', service=service.title)}</p>"
                f'<form method="post">{hidden}<div class="row">'
                f'<button type="submit" name="action" value="clear">{T("keys.clear")}</button>'
                f'<button class="quiet" type="submit" name="action" value="keep">'
                f'{T("keys.keep")}</button></div></form>')
    elif state == "closed":
        head = T("keys.closed_title")
        body = f"<h1>{head}</h1><p>{T('keys.closed')}</p>"
    else:
        if message:
            head = f"{T('keys.error_prefix')} {title}"
        notes = []
        if env_active:
            notes.append(f'<p class="note" role="note">{T("keys.env_active", env=service.env)}</p>')
        if has_saved:
            notes.append(f'<p class="note">{T("keys.has_saved")}</p>')
        error = f'<p class="err" role="alert" id="err">{html.escape(message)}</p>' if message else ""
        described = "hint err" if message else "hint"
        invalid = ' aria-invalid="true"' if message else ""
        clear_button = (f'<button class="quiet" type="submit" name="action" '
                        f'value="confirm_clear">{T("keys.clear")}</button>' if has_saved else "")
        body = (
            f"<h1>{title}</h1><p>{T('keys.lead', service=service.title)}</p>{''.join(notes)}"
            f'<form method="post" autocomplete="off">{hidden}'
            f'<label for="key">{T("keys.field", service=service.title)}</label>'
            f'<p class="hint" id="hint">{T(service.hint_key)} '
            f'<a href="{html.escape(service.create_url)}" target="_blank" '
            f'rel="noreferrer noopener">{T("keys.create", service=service.title)}</a></p>'
            f'<input id="key" name="key" type="password" autocomplete="off" spellcheck="false"'
            f' autofocus aria-describedby="{described}"{invalid}>{error}'
            f'<div class="row"><button type="submit" name="action" value="save">'
            f'{T("keys.save")}</button>{clear_button}</div></form>')
    return (f'<!doctype html><html lang="{html.escape(t.get("keys.lang", "en"))}"><head>'
            '<meta charset="utf-8"><meta name="viewport" content="width=device-width,'
            f'initial-scale=1"><title>{head}</title><style>{_STYLE}</style></head>'
            f"<body><main>{body}</main></body></html>")


class KeyPage:
    """The key page of this process: one listener on 127.0.0.1, opened when a key is
    asked for, closed once every service asked for is answered, or after PAGE_LIFETIME."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._server: ThreadingHTTPServer | None = None
        self._token = ""
        self.csrf = ""
        self._deadline = 0.0
        self._done: dict[str, threading.Event] = {}
        self._outcome: dict[str, str] = {}
        self._waiting: set[str] = set()
        self.data_dir: Path | None = None

    def open(self, data_dir: Path, service: str) -> str:
        """The page's address for `service`, starting the listener when it is closed."""
        with self._lock:
            self.data_dir = data_dir
            if self._server is None:
                self._token = secrets.token_urlsafe(32)
                self.csrf = secrets.token_urlsafe(32)
                self._server = ThreadingHTTPServer(("127.0.0.1", 0), _handler(self))
                self._server.daemon_threads = True
                threading.Thread(target=self._server.serve_forever, name="arthouse-keys",
                                 daemon=True).start()
                threading.Thread(target=self._expire, args=(self._server,), daemon=True).start()
            self._deadline = time.monotonic() + PAGE_LIFETIME
            self._waiting.add(service)
            self._outcome.pop(service, None)
            self._done.setdefault(service, threading.Event()).clear()
            port = self._server.server_address[1]
            return f"http://127.0.0.1:{port}/{self._token}/{service}"

    def wait(self, service: str, timeout: float) -> str | None:
        """"saved" or "cleared" once the person answered on the page, None if not in time."""
        event = self._done.get(service)
        if event is None or not event.wait(timeout):
            return None
        return self._outcome.get(service)

    def port(self) -> int | None:
        server = self._server
        return server.server_address[1] if server else None

    def matches(self, token: str) -> bool:
        return bool(self._token) and hmac.compare_digest(token.encode(), self._token.encode())

    def csrf_ok(self, value: str) -> bool:
        return bool(self.csrf) and hmac.compare_digest(value.encode(), self.csrf.encode())

    def finished(self, service: str, outcome: str = "saved") -> None:
        with self._lock:
            self._outcome[service] = outcome
            self._waiting.discard(service)
            last = not self._waiting
            event = self._done.get(service)
        if event:
            event.set()
        if last:
            self.close()

    def close(self) -> None:
        with self._lock:
            server, self._server, self._token, self.csrf = self._server, None, "", ""
            self._waiting.clear()
        if server is not None:
            threading.Thread(target=lambda: (server.shutdown(), server.server_close()),
                             daemon=True).start()

    def _expire(self, server: ThreadingHTTPServer) -> None:
        while True:
            time.sleep(5)
            with self._lock:
                if self._server is not server:
                    return
                late = time.monotonic() > self._deadline
            if late:
                self.close()
                return


def _handler(page: KeyPage) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "arthouse"
        sys_version = ""

        def log_message(self, format: str, *args: Any) -> None:  # the path holds a secret
            return

        def _send(self, status: int, body: str = "") -> None:
            data = body.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            # same-origin, not no-referrer: with no-referrer a browser posts the form
            # with `Origin: null`. The one outside link carries rel="noreferrer".
            self.send_header("Referrer-Policy", "same-origin")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy",
                             "default-src 'none'; style-src 'unsafe-inline'; "
                             "form-action 'self'; frame-ancestors 'none'; base-uri 'none'")
            self.end_headers()
            self.wfile.write(data)

        def _service(self) -> Service | None:
            """The service the path names, when the request is for this page at all:
            the right Host (no other site's page reaches it by a DNS trick) and the
            path's secret."""
            port = page.port()
            if port is None or self.headers.get("Host") != f"127.0.0.1:{port}":
                return None
            parts = self.path.split("?", 1)[0].strip("/").split("/")
            if len(parts) != 2 or not page.matches(parts[0]):
                return None
            return SERVICES.get(parts[1])

        def _texts(self) -> dict[str, str]:
            return _texts(_language(self.headers.get("Accept-Language")))

        def _closed(self) -> None:
            self._send(404, _page(self._texts(), SERVICES["civitai"], state="closed"))

        def _form(self, service: Service, message: str = "") -> None:
            data_dir = page.data_dir
            self._send(200, _page(self._texts(), service, csrf=page.csrf, message=message,
                                  env_active=bool(from_environment(service.name)),
                                  has_saved=bool(data_dir and saved(data_dir, service.name))))

        def do_GET(self) -> None:
            service = self._service()
            if service is None:
                self._closed()
                return
            self._form(service)

        def do_POST(self) -> None:
            service = self._service()
            port = page.port()
            if service is None or self.headers.get("Origin") != f"http://127.0.0.1:{port}":
                self._closed()
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = -1
            if not 0 < length <= 4096:
                self._send(413)
                return
            form = parse_qs(self.rfile.read(length).decode("utf-8", "replace"))
            if not page.csrf_ok((form.get("csrf") or [""])[0]):
                self._closed()
                return
            action = (form.get("action") or ["save"])[0]
            key = (form.get("key") or [""])[0].strip()
            t, data_dir = self._texts(), page.data_dir
            if data_dir is None:
                self._closed()
                return
            if action == "confirm_clear":
                self._send(200, _page(t, service, state="confirm_clear", csrf=page.csrf))
                return
            if action == "keep":
                self._form(service)
                return
            if action == "clear":
                try:
                    clear(data_dir, service.name)
                except OSError:
                    self._form(service, t["keys.not_saved"])
                    return
                self._send(200, _page(t, service, state="cleared"))
                page.finished(service.name, "cleared")
                return
            if not valid(key):
                self._form(service, t["keys.not_a_key"])
                return
            verdict, account = check(service.name, key)
            if verdict == "refused":
                self._form(service, t["keys.refused"].replace("{service}", service.title))
                return
            try:
                save(data_dir, service.name, key)
            except (OSError, ValueError):
                logger.exception("saving the %s key failed", service.name)
                self._form(service, t["keys.not_saved"])
                return
            self._send(200, _page(t, service, state="done" if verdict == "accepted"
                                  else "unverified", account=account))
            page.finished(service.name)

        def do_PUT(self) -> None:
            self._send(405)

        do_DELETE = do_PATCH = do_OPTIONS = do_HEAD = do_PUT

    return Handler


PAGE = KeyPage()


# --- asking for a key in a tool call ----------------------------------------------


def _opens_links(ctx: Any) -> bool:
    """Whether the client can open a link for the person (MCP URL-mode elicitation)."""
    try:
        caps = ctx.client_capabilities if ctx is not None else None
    except Exception:  # outside a request: tests calling the tool directly
        return False
    found = caps.elicitation if caps is not None else None
    return found is not None and found.url is not None


async def ask(ctx: Any, data_dir: Path, service: str, why: str, *, local: bool) -> dict[str, Any]:
    """Ask the person for `service`'s key, once.

    `local` is False where the person's browser cannot reach this process (arthouse on a
    pod): then the answer only says which secret to set. Otherwise the key page opens:
    through the client when it can open links, waiting for the key (status "saved"), or
    as a link the answer carries (status "key_needed")."""
    svc = SERVICES[service]
    if not local:
        return {"status": "key_needed", "service": svc.title, "tell": (
            f"{why} arthouse runs on another machine and has no key page: no page opened. "
            f"The person sets, changes or removes the {svc.title} key there, as {svc.env} "
            "(on a Runpod pod, a secret of that name in its environment), then restarts "
            "the pod or arthouse. Tell them that and stop."), "never": (
            "Never ask for the key in the chat, and never accept one there.")}
    never = ("Never ask for the key in the chat, and never accept one there: it is "
             "typed only on the key page or set in arthouse's environment.")
    url = PAGE.open(data_dir, service)
    if _opens_links(ctx):
        elicitation = uuid.uuid4().hex
        try:
            result = await ctx.elicit_url(
                f"{why} arthouse opens a page on this computer where you paste your "
                f"{svc.title} key. It stays on this computer.", url, elicitation)
        except Exception:
            logger.exception("the client could not open the key page")
            result = None
        action = getattr(result, "action", None)
        if action == "accept":
            outcome = await asyncio.to_thread(PAGE.wait, service, WAIT_FOR_KEY)
            if outcome == "cleared":
                return {"status": "cleared", "service": svc.title, "tell": (
                    f"The person removed the saved {svc.title} key.")}
            if outcome == "saved":
                try:
                    await ctx.session.send_elicit_complete(
                        elicitation, related_request_id=ctx.request_id)
                except Exception:
                    logger.debug("elicitation complete not sent", exc_info=True)
                return {"status": "saved", "service": svc.title}
            return {"status": "key_needed", "service": svc.title, "key_page": url, "tell": (
                f"The {svc.title} key page is open but nothing was saved yet. Tell the "
                "person to paste the key there, then ask again."), "never": never}
        if action in ("decline", "cancel"):
            return {"status": "declined", "service": svc.title, "tell": (
                f"The person did not open the {svc.title} key page. Say that this needs "
                "their key and stop."), "never": never}
    return {"status": "key_needed", "service": svc.title, "key_page": url, "tell": (
        f"{why} Show the person this link, to open in the browser on this computer, "
        f"where they paste their {svc.title} key once: {url} . Then wait for them to say "
        "it is done and try again. The link works for 10 minutes."), "never": never}
