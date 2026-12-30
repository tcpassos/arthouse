"""Drive the real server over stdio, as an MCP client would, against a fake ComfyUI.

The unit tests never import `arthouse.server`, so only this test notices a break in the
MCP SDK surface, the tool wiring, or a path that depends on the working directory.
"""
from __future__ import annotations

import io
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import ClassVar
from urllib.parse import urlparse

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from PIL import Image


def _png() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (1536, 2560), (30, 120, 200)).save(buffer, "PNG")
    return buffer.getvalue()


class _Comfy(BaseHTTPRequestHandler):
    png = _png()
    submitted: ClassVar[list[dict]] = []
    auth_seen: ClassVar[set[str | None]] = set()

    def log_message(self, *args):  # keep the test output quiet
        pass

    def _json(self, payload, code=200):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        type(self).auth_seen.add(self.headers.get("Authorization"))
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).submitted.append(body["prompt"])
        self._json({"prompt_id": "p1", "node_errors": {}})

    def do_GET(self):
        type(self).auth_seen.add(self.headers.get("Authorization"))
        path = urlparse(self.path).path
        if path == "/api/history/p1":
            self._json({"p1": {"status": {"status_str": "success", "completed": True},
                               "outputs": {"9": {"images": [
                                   {"filename": "out.png", "subfolder": "", "type": "output"}]}}}})
        elif path == "/api/view":
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(self.png)))
            self.end_headers()
            self.wfile.write(self.png)
        elif path == "/api/system_stats":
            self._json({"system": {"comfyui_version": "9.9.9"},
                        "devices": [{"name": "cuda:0 Test GPU", "vram_total": 16 * 2**30}]})
        elif path == "/api/object_info":
            self._json({"UNETLoader": {}})
        elif path == "/api/models/diffusion_models":
            # Anima's file is the only image model here, so arthouse picks Anima itself.
            self._json(["anima-turbo-v1.2b.safetensors"])
        elif path.startswith("/api/models/"):
            self._json([])
        else:
            self._json({}, 404)


@pytest.fixture
def comfy():
    _Comfy.submitted, _Comfy.auth_seen = [], set()
    server = HTTPServer(("127.0.0.1", 0), _Comfy)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


@pytest.mark.asyncio
async def test_render_round_trip_over_stdio(comfy, tmp_path):
    # The configured default points at nothing: the server only works once `connect`
    # has switched it to the fake ComfyUI, with no restart in between.
    env = dict(os.environ, ARTHOUSE_COMFYUI_URL="http://127.0.0.1:9", ARTHOUSE_COMFYUI_AUTH="Bearer t0ken",
               ARTHOUSE_DATA_DIR=str(tmp_path / "data"))
    # Start the server from a directory that is NOT the project root, as MCP clients do.
    params = StdioServerParameters(command=sys.executable, args=["-m", "arthouse.server"],
                                   env=env, cwd=str(tmp_path))
    async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
        await session.initialize()

        tools = {tool.name for tool in (await session.list_tools()).tools}
        # The tag tools moved to the mcp-danbooru server.
        assert tools == {"get_guide", "render", "get_generation", "check_environment",
                         "connect", "list_library", "list_generations", "install_file",
                         "use_file", "mark_area", "canvas_image", "generation_details", "save_mask", "edit",
                         "sketch", "save_sketch", "import_image", "import_audio", "ask_for_image", "run_workflow",
                         "save_picture", "install_package", "install_node", "play_video",
                         "compare_images", "show_images", "make_board", "plan_scene", "get_scene",
                         "scene_update", "scene_edit", "render_scene", "improve_video",
                         "elements", "scene_keyframe", "show_scene", "elements_studio",
                         "elements_page", "manage_keys", "remove_file",
                         "edit_pose", "pose_image", "save_pose"}

        # The page reads a sheet's saved strokes over MCP: nothing saved is empty text.
        nothing = await session.read_resource("arthouse://strokes/never-saved")
        assert nothing.contents[0].text == ""

        # No ComfyUI answers yet, so nothing says which model is installed: the report
        # lists every package, and naming one gives what a machine needs to run it.
        blind = json.loads((await session.call_tool("check_environment", {})).content[0].text)
        assert blind["ready"] is False and "requirements" not in blind
        assert [item["name"] for item in blind["packages"]] == ["anima", "krea2"]
        assert all(item["requirements"]["min_vram_gb"] > 0 for item in blind["packages"])
        before = json.loads((await session.call_tool(
            "check_environment", {"package": "anima"})).content[0].text)
        assert before["comfyui_url_source"] == "default" and before["comfyui"].startswith("error")
        assert before["ready"] is False  # always present, even when nothing answers
        assert before["requirements"]["min_vram_gb"] > 0
        assert os.path.isfile(before["requirements"]["comfyforge_config"])

        bad = json.loads((await session.call_tool(
            "connect", {"url": "https://user:pw@example.test"})).content[0].text)
        assert bad["status"] == "error" and "credentials" in bad["error"]

        linked = json.loads((await session.call_tool("connect", {"url": comfy + "/"})).content[0].text)
        assert linked["reachable"] is True and linked["comfyui_url"] == comfy
        assert linked["comfyui_version"] == "9.9.9" and linked["vram_total_gb"] == 16.0

        guide = (await session.call_tool("get_guide", {})).content[0].text
        assert "# Model: anima" in guide and "## Sizes for `render`" in guide
        assert "check_tags" in guide and "mcp-danbooru" in guide

        result = await session.call_tool("render", {
            "prompt": "masterpiece, 1girl", "negative_prompt": "blurry", "seed": 99,
            "size": "landscape", "scene": "Summary: a test"})
        summary = json.loads(result.content[0].text)
        assert summary["status"] == "done" and summary["seed"] == 99
        assert (summary["width"], summary["height"]) == (1152, 896)
        assert os.path.isfile(summary["image_path"])
        # The preview is an image block, downscaled well below the 1536x2560 original.
        preview = result.content[1]
        assert preview.type == "image" and len(preview.data) < 200_000

        again = await session.call_tool("get_generation",
                                        {"generation_id": summary["generation_id"]})
        reopened = json.loads(again.content[0].text)
        assert reopened["prompt"] == "masterpiece, 1girl" and reopened["scene"] == "Summary: a test"

        report = json.loads((await session.call_tool("check_environment", {})).content[0].text)
        assert report["comfyui"] == "ok" and report["comfyui_auth"] == "set"
        assert report["comfyui_url_source"] == "connect" and report["ready"] is False
        assert "t0ken" not in json.dumps(report)

        reset = json.loads((await session.call_tool("connect", {})).content[0].text)
        assert reset["comfyui_url_source"] == "default" and reset["reachable"] is False

    graph = _Comfy.submitted[0]
    assert graph["4"]["inputs"]["text"] == "masterpiece, 1girl"
    assert graph["7"]["inputs"]["seed"] == 99
    assert _Comfy.auth_seen == {"Bearer t0ken"}
