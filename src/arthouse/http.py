"""Serving arthouse over streamable HTTP, for an MCP client on another machine.

stdio stays the default: a client that starts arthouse itself needs nothing here. HTTP
is for the cloud layout, where arthouse runs next to ComfyUI on a pod and the agent
(a hosted chat UI, a self-hosted LLM) reaches it over the network.

Anyone who reaches this endpoint can queue renders on the GPU behind it, so a server
bound to anything other than loopback refuses to start without a bearer token. The
token comes from the environment only and is compared in constant time.
"""
from __future__ import annotations

import hmac
import json
import logging
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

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


class BearerTokenMiddleware:
    """Reject every HTTP request whose `Authorization` is not `Bearer <token>`.

    Pure ASGI, so the lifespan events the MCP session manager depends on pass through
    untouched. The response never says whether a token was sent or which part was wrong.
    """

    def __init__(self, app: ASGIApp, token: str) -> None:
        self.app = app
        self._expected = f"Bearer {token}".encode()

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
        for name, value in scope.get("headers") or []:
            if name.lower() == b"authorization":
                return hmac.compare_digest(value, self._expected)
        return False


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


def build_app(server: Any, *, host: str, token: str, images_dir: Path | None = None,
              uploads: images.Uploads | None = None, path: str = "/mcp") -> ASGIApp:
    """The MCP server's streamable HTTP app, behind the token when one is set.

    With `images_dir`, `/images/<file>` serves generated images to signed URLs
    (see arthouse.images), and with `uploads` takes the pictures it is waiting for."""
    check_config(host, token)
    app: ASGIApp = server.streamable_http_app(streamable_http_path=path, host=host)
    if token:
        app = BearerTokenMiddleware(app, token)
    else:
        logger.warning("serving MCP over HTTP on %s without a token; only this machine "
                       "can reach it", host)
    if images_dir is not None:
        app = _Routes(app, images.ImageRoute(images_dir, images.signing_key(token), uploads))
    return app
