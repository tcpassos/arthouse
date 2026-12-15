"""The streamable HTTP transport: the token gate, and the real server driven over HTTP."""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time

import httpx
import pytest
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.shared._httpx_utils import create_mcp_http_client

# The fake ComfyUI from the stdio test, as a fixture here too.
from test_server_stdio import comfy  # noqa: F401

from arthouse import http

TOKEN = "test-token-0123456789abcdef"


async def _ok_app(scope, receive, send):
    await send({"type": "http.response.start", "status": 200, "headers": []})
    await send({"type": "http.response.body", "body": b"ok"})


def test_exposed_bind_needs_a_token():
    with pytest.raises(http.HttpConfigError, match="ARTHOUSE_HTTP_TOKEN is not set"):
        http.check_config("0.0.0.0", "")
    http.check_config("127.0.0.1", "")  # loopback alone is allowed
    http.check_config("0.0.0.0", TOKEN)


def test_short_token_is_refused():
    with pytest.raises(http.HttpConfigError, match="shorter than"):
        http.check_config("127.0.0.1", "short")


@pytest.mark.asyncio
@pytest.mark.parametrize("header, status", [
    (None, 401),
    ("Bearer wrong-token-0123456789abcdef", 401),
    (TOKEN, 401),                       # the scheme is part of the match
    (f"Bearer {TOKEN}", 200),
])
async def test_middleware_checks_the_bearer_token(header, status):
    app = http.BearerTokenMiddleware(_ok_app, TOKEN)
    headers = {"Authorization": header} if header else {}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                 base_url="http://test") as client:
        response = await client.get("/mcp", headers=headers)
    assert response.status_code == status
    if status == 401:
        assert TOKEN not in response.text
        assert response.headers["www-authenticate"].startswith("Bearer")


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _env(tmp_path, **extra) -> dict[str, str]:
    env = dict(os.environ, ARTHOUSE_DATA_DIR=str(tmp_path / "data"),
               ARTHOUSE_COMFYUI_URL="http://127.0.0.1:9", ARTHOUSE_TRANSPORT="http")
    env.pop("ARTHOUSE_PUBLIC_URL", None)
    return {**env, **extra}


def test_exposed_server_without_token_does_not_start(tmp_path):
    env = _env(tmp_path, ARTHOUSE_HTTP_HOST="0.0.0.0", ARTHOUSE_HTTP_PORT=str(_free_port()))
    env.pop("ARTHOUSE_HTTP_TOKEN", None)
    done = subprocess.run([sys.executable, "-m", "arthouse.server"], env=env, cwd=str(tmp_path),
                          capture_output=True, text=True, timeout=60, check=False)
    assert done.returncode != 0 and "ARTHOUSE_HTTP_TOKEN" in done.stderr


@pytest.fixture
def http_server(tmp_path, comfy):  # noqa: F811  (the imported fixture)
    port = _free_port()
    env = _env(tmp_path, ARTHOUSE_HTTP_HOST="127.0.0.1", ARTHOUSE_HTTP_PORT=str(port),
               ARTHOUSE_HTTP_TOKEN=TOKEN, ARTHOUSE_COMFYUI_URL=comfy,
               ARTHOUSE_PUBLIC_URL=f"http://127.0.0.1:{port}/")
    proc = subprocess.Popen([sys.executable, "-m", "arthouse.server"], env=env, cwd=str(tmp_path),
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.5).close()
            break
        except OSError:
            if proc.poll() is not None:
                pytest.fail(proc.stderr.read().decode())
            time.sleep(0.2)
    else:
        proc.kill()
        pytest.fail("the HTTP server did not start listening")
    yield f"http://127.0.0.1:{port}/mcp"
    proc.terminate()
    proc.wait(timeout=10)


@pytest.mark.asyncio
async def test_tools_over_http_with_token(http_server):
    client = create_mcp_http_client(headers={"Authorization": f"Bearer {TOKEN}"})
    async with client, streamable_http_client(http_server, http_client=client) as streams, \
            ClientSession(streams[0], streams[1]) as session:
        await session.initialize()
        tools = {tool.name for tool in (await session.list_tools()).tools}
        assert {"get_guide", "render", "connect"} <= tools
        guide = (await session.call_tool("get_guide", {})).content[0].text
        assert "# Model: anima" in guide


@pytest.mark.asyncio
async def test_http_without_token_is_refused(http_server):
    async with httpx.AsyncClient() as client:
        response = await client.post(http_server, json={
            "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert response.status_code == 401


@pytest.mark.asyncio
async def test_render_result_links_a_signed_image_url(http_server):
    client = create_mcp_http_client(headers={"Authorization": f"Bearer {TOKEN}"})
    async with client, streamable_http_client(http_server, http_client=client) as streams,             ClientSession(streams[0], streams[1]) as session:
        await session.initialize()
        result = await session.call_tool("render", {"prompt": "1girl", "seed": 5})
        summary = json.loads(result.content[0].text)
        listed = json.loads((await session.call_tool("list_generations", {})).content[0].text)
    assert summary["status"] == "done"
    url = summary["image_url"]
    base = http_server.removesuffix("/mcp")
    assert url.startswith(f"{base}/images/{summary['generation_id']}.png?sig=")
    assert TOKEN not in url
    assert listed["generations"][0]["image_url"] == url

    async with httpx.AsyncClient() as plain:  # no bearer header, like a browser
        image = await plain.get(url)
        unsigned = await plain.get(url.split("?")[0])
        forged = await plain.get(url[:-4] + "0000")
    assert image.status_code == 200 and image.headers["content-type"] == "image/png"
    assert image.content.startswith(b"\x89PNG")
    assert unsigned.status_code == 403 and forged.status_code == 403


@pytest.fixture
def open_webui():
    """A stand-in Open WebUI with one chat holding one attached picture."""
    import io
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (900, 600), (30, 90, 160)).save(buffer, format="PNG")
    picture, seen = buffer.getvalue(), []
    chat = {"chat": {"history": {"messages": {"u1": {
        "id": "u1", "role": "user", "parentId": None,
        "files": [{"type": "file", "id": "f0000000-0000-4000-8000-000000000001",
                   "content_type": "image/png"}]}}}}}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            seen.append((self.path, self.headers.get("Authorization")))
            if self.headers.get("Authorization") != "Bearer user-jwt":
                body, status = b"{}", 401
            elif self.path == "/api/v1/chats/c0000000-0000-4000-8000-000000000001":
                body, status = json.dumps(chat).encode(), 200
            elif self.path == "/api/v1/files/f0000000-0000-4000-8000-000000000001/content":
                body, status = picture, 200
            else:
                body, status = b"{}", 404
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", seen
    server.shutdown()


@pytest.mark.asyncio
async def test_import_image_takes_the_chats_attachment_over_http(tmp_path, comfy, open_webui):  # noqa: F811
    url, seen = open_webui
    port = _free_port()
    env = _env(tmp_path, ARTHOUSE_HTTP_HOST="127.0.0.1", ARTHOUSE_HTTP_PORT=str(port),
               ARTHOUSE_HTTP_TOKEN=TOKEN, ARTHOUSE_COMFYUI_URL=comfy,
               ARTHOUSE_OPENWEBUI_URL=url)
    proc = subprocess.Popen([sys.executable, "-m", "arthouse.server"], env=env, cwd=str(tmp_path),
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        deadline = time.monotonic() + 30
        while True:
            try:
                socket.create_connection(("127.0.0.1", port), timeout=0.5).close()
                break
            except OSError:
                if proc.poll() is not None or time.monotonic() > deadline:
                    pytest.fail(proc.stderr.read().decode() if proc.poll() is not None
                                else "the HTTP server did not start listening")
                time.sleep(0.2)
        # As Open WebUI sends it: the user's session, arthouse's token beside it, the chat.
        client = create_mcp_http_client(headers={
            "Authorization": "Bearer user-jwt", "X-Arthouse-Token": TOKEN,
            "X-Arthouse-Chat-Id": "c0000000-0000-4000-8000-000000000001",
            "X-Arthouse-User-Message-Id": "u1"})
        async with client, streamable_http_client(f"http://127.0.0.1:{port}/mcp",
                                                  http_client=client) as streams, \
                ClientSession(streams[0], streams[1]) as session:
            await session.initialize()
            result = await session.call_tool("import_image", {"attachment": "last",
                                                              "package": "anima"})
        told = json.loads(result.content[0].text)
        assert told["status"] == "done" and told["width"] > told["height"], told
        assert {auth for _, auth in seen} == {"Bearer user-jwt"}
    finally:
        proc.terminate()
        proc.wait(timeout=10)
