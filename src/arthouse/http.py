"""Serving arthouse over streamable HTTP, for an MCP client on another machine.

stdio stays the default: a client that starts arthouse itself needs nothing here. HTTP
is for the cloud layout, where arthouse runs next to ComfyUI on a pod and the agent
(a hosted chat UI, a self-hosted LLM) reaches it over the network.

Anyone who reaches this endpoint can queue renders on the GPU behind it, so a server
bound to anything other than loopback refuses to start without a bearer token. The
token comes from the environment only and is compared in constant time.
"""
from __future__ import annotations

import asyncio
import contextlib
import hmac
import json
import logging
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from mcp.server.transport_security import TransportSecuritySettings

from arthouse import images

logger = logging.getLogger(__name__)

#: Addresses only this machine can reach. A server bound to one of them may run
#: without a token (the same trust as a local ComfyUI); any other bind needs one.
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}

#: Shortest token accepted: about 96 bits as hex or base64, out of reach of guessing.
MIN_TOKEN_LENGTH = 24

Scope = dict[str, Any]
Receive = Callable[[], Awaitable[dict[str, Any]]]
Send = Callable[[dict[str, Any]], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]


class HttpConfigError(ValueError):
    """An HTTP setup arthouse will not start with."""


def check_config(host: str, token: str) -> None:
    """Refuse an exposed server without a credential, or with a weak one."""
    if token and len(token) < MIN_TOKEN_LENGTH:
        raise HttpConfigError(
            f"ARTHOUSE_HTTP_TOKEN is shorter than {MIN_TOKEN_LENGTH} characters; "
            "generate one with: python -c \"import secrets; print(secrets.token_urlsafe(32))\"")
    if not token and host not in LOOPBACK_HOSTS:
        raise HttpConfigError(
            f"ARTHOUSE_HTTP_HOST is {host}, which other machines can reach, and "
            "ARTHOUSE_HTTP_TOKEN is not set. Set a token, or bind to 127.0.0.1 and reach "
            "the server through an SSH tunnel.")


#: Where a client that sends its own `Authorization` (Open WebUI forwarding the user's
#: session, for arthouse.attachments) puts arthouse's token instead.
TOKEN_HEADER = b"x-arthouse-token"


class BearerTokenMiddleware:
    """Reject every HTTP request that carries neither `Authorization: Bearer <token>`
    nor `X-Arthouse-Token: <token>`.

    Pure ASGI, so the lifespan events the MCP session manager depends on pass through
    untouched. The response never says whether a token was sent or which part was wrong.
    """

    def __init__(self, app: ASGIApp, token: str) -> None:
        self.app = app
        self._expected = f"Bearer {token}".encode()
        self._token = token.encode()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or self._authorized(scope):
            await self.app(scope, receive, send)
            return
        body = json.dumps({"error": "unauthorized"}).encode()
        await send({"type": "http.response.start", "status": 401, "headers": [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode()),
            (b"www-authenticate", b'Bearer realm="arthouse"'),
        ]})
        await send({"type": "http.response.body", "body": body})

    def _authorized(self, scope: Scope) -> bool:
        bearer = token = None
        for name, value in scope.get("headers") or []:
            name = name.lower()
            if name == b"authorization" and bearer is None:
                bearer = value
            elif name == TOKEN_HEADER and token is None:
                token = value
        # Both compared every time, so the time taken does not say which one was sent.
        by_bearer = hmac.compare_digest(bearer or b"", self._expected)
        by_header = hmac.compare_digest(token or b"", self._token)
        return (bearer is not None and by_bearer) or (token is not None and by_header)


class _Routes:
    """Send `/images/...` to the image route (signed URLs, no bearer header, since a
    browser cannot send one) and every other request to the MCP app."""

    def __init__(self, mcp_app: ASGIApp, image_app: ASGIApp) -> None:
        self.mcp_app = mcp_app
        self.image_app = image_app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and scope["path"].startswith(images.PREFIX):
            await self.image_app(scope, receive, send)
        else:
            await self.mcp_app(scope, receive, send)


def transport_security(host: str, public_url: str) -> TransportSecuritySettings | None:
    """The MCP SDK's DNS rebinding protection for a loopback bind that is also reached
    through `public_url` (a reverse proxy in front of it, such as the pod's nginx): the
    loopback addresses the SDK allows on its own, plus that address. None leaves the
    SDK's own choice, which is the same without a public address."""
    if host not in LOOPBACK_HOSTS or not public_url:
        return None
    parts = urlsplit(public_url)
    hosts = ["127.0.0.1:*", "localhost:*", "[::1]:*"]
    origins = ["http://127.0.0.1:*", "http://localhost:*", "http://[::1]:*"]
    if parts.netloc and parts.netloc not in hosts:
        hosts.append(parts.netloc)
        origins.append(f"{parts.scheme}://{parts.netloc}")
    return TransportSecuritySettings(allowed_hosts=hosts, allowed_origins=origins)


def _run_beside(app: Any, work: Callable[[], Coroutine[Any, Any, None]]) -> None:
    """Have the Starlette `app` run `work` as a task of its own while it serves."""
    inner = app.router.lifespan_context

    @contextlib.asynccontextmanager
    async def lifespan(scope: Any) -> AsyncIterator[Any]:
        async with inner(scope) as state:
            task = asyncio.create_task(work())
            try:
                yield state
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    app.router.lifespan_context = lifespan


def build_app(server: Any, *, host: str, token: str, images_dir: Path | None = None,
              uploads: images.Uploads | None = None, path: str = "/mcp",
              public_url: str = "", signing_secret: str = "",
              on_start: Callable[[], Coroutine[Any, Any, None]] | None = None) -> ASGIApp:
    """The MCP server's streamable HTTP app, behind the token when one is set.

    With `images_dir`, `/images/<file>` serves generated images to signed URLs
    (see arthouse.images; signed with `signing_secret`, else the token), and with
    `uploads` takes the pictures it is waiting for. `public_url` is the address a proxy
    in front of a loopback bind is reached at: requests that name it are let through.
    `on_start` runs beside the server, from its start until it ends."""
    check_config(host, token)
    app: ASGIApp = server.streamable_http_app(
        streamable_http_path=path, host=host,
        transport_security=transport_security(host, public_url))
    if on_start is not None:
        _run_beside(app, on_start)
    if token:
        app = BearerTokenMiddleware(app, token)
    else:
        logger.warning("serving MCP over HTTP on %s without a token; only this machine "
                       "can reach it", host)
    if images_dir is not None:
        app = _Routes(app, images.ImageRoute(images_dir, images.signing_key(signing_secret or token), uploads))
    return app
