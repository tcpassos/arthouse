"""Which model a call uses, through the real server over stdio with every shipped
package, against a fake ComfyUI that lists model files as ComfyUI does
(`GET /models/<folder>`). Nothing names the model in the environment."""
from __future__ import annotations

import io
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import ClassVar
from urllib.parse import urlparse

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from PIL import Image

FP8, NVFP4 = "krea2_turbo_fp8_scaled.safetensors", "krea2_turbo_nvfp4.safetensors"
ANIMA = "anima-turbo-v1.2b.safetensors"
MODELS = Path(__file__).resolve().parents[1] / "models"


def _png() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (64, 64), (30, 120, 200)).save(buffer, "PNG")
    return buffer.getvalue()


class _Comfy(BaseHTTPRequestHandler):
    png = _png()
    files: ClassVar[list[str]] = []
    submitted: ClassVar[list[dict]] = []

    def log_message(self, *args):
        pass

    def _json(self, payload, code=200):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).submitted.append(body["prompt"])
        self._json({"prompt_id": "p1", "node_errors": {}})

    def do_GET(self):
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
        elif path == "/api/object_info":
            types = {"LoraLoaderModelOnly": {}, "LoraLoader": {}}
            for name in ("anima", "krea2"):
                graph = json.loads((MODELS / name / "generate.json").read_text(encoding="utf-8"))
                types |= {node["class_type"]: {} for node in graph.values()}
            self._json(types)
        elif path == "/api/models/diffusion_models":
            self._json(type(self).files)
        elif path.startswith("/api/models/"):
            self._json([])
        else:
            self._json({}, 404)


@pytest.fixture
def comfy():
    _Comfy.submitted, _Comfy.files = [], []
    server = HTTPServer(("127.0.0.1", 0), _Comfy)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


def _session(comfy: str, tmp_path: Path):
    env = dict(os.environ, ARTHOUSE_COMFYUI_URL=comfy, ARTHOUSE_DATA_DIR=str(tmp_path / "data"))
    env.pop("ARTHOUSE_MODEL", None)
    return stdio_client(StdioServerParameters(command=sys.executable, args=["-m", "arthouse.server"],
                                              env=env, cwd=str(tmp_path)))


async def _call(session, tool: str, **args) -> str:
    return (await session.call_tool(tool, args)).content[0].text


async def _render(session, package: str | None = None, **params) -> tuple[str, str]:
    """Render once; return the package and the model file of the submitted graph."""
    args: dict = {"prompt": "a lighthouse on a cliff", "seed": 1}
    if package:
        args["package"] = package
    if params:
        args["params"] = params
    summary = json.loads(await _call(session, "render", **args))
    assert summary["status"] == "done", summary
    loaders = [node["inputs"]["unet_name"] for node in _Comfy.submitted[-1].values()
               if "unet_name" in node.get("inputs", {})]
    assert loaders == [summary["params"]["model"]]
    return summary["model"], summary["params"]["model"]


@pytest.mark.asyncio
async def test_the_one_installed_model_is_used_without_naming_it(comfy, tmp_path):
    async with _session(comfy, tmp_path) as (read, write), ClientSession(read, write) as session:
        await session.initialize()

        # Nothing installed: no model is assumed, and each package says what it needs.
        report = json.loads(await _call(session, "check_environment"))
        assert report["ready"] is False and "model" not in report
        by_name = {item["name"]: item for item in report["packages"]}
        assert set(by_name) == {"anima", "krea2"}
        assert not any(item["installed"] for item in report["packages"])
        assert by_name["krea2"]["weights"][0]["url"].endswith("/diffusion_models/" + FP8)
        guide = await _call(session, "get_guide")
        assert guide.startswith("# Image models") and "`krea2`: Krea 2." in guide
        refused = json.loads(await _call(session, "render", prompt="a lighthouse"))
        assert refused["status"] == "error" and "none of the image models" in refused["error"]

        # Only Krea 2's nvfp4 file: Krea 2, with that file, and nothing to set.
        _Comfy.files = [NVFP4]
        report = json.loads(await _call(session, "check_environment"))
        assert report["ready"] is True and report["model"] == "krea2"
        assert (report["variant"], report["variant_source"]) == ("turbo_nvfp4", "installed")
        assert report["requirements"]["min_vram_gb"] == 8
        assert report["weights"][0] == {"kind": "model", "param": "model", "file": NVFP4,
                                        "installed": True}
        guide = await _call(session, "get_guide")
        assert guide.startswith("# Model: krea2") and f"`model` `{NVFP4}` (in use)" in guide
        assert await _render(session) == ("krea2", NVFP4)

        # Both Krea 2 files: the first declared one, until a file is named or chosen.
        _Comfy.files = [NVFP4, FP8]
        assert await _render(session) == ("krea2", FP8)
        assert await _render(session, model=NVFP4) == ("krea2", NVFP4)
        chosen = json.loads(await _call(session, "use_file", kind="model", name=NVFP4))
        assert chosen["in_use"] == NVFP4
        report = json.loads(await _call(session, "check_environment"))
        assert (report["variant"], report["variant_source"]) == ("turbo_nvfp4", "file")
        assert await _render(session) == ("krea2", NVFP4)
        assert json.loads(await _call(session, "use_file", kind="model"))["in_use"] == FP8
        assert await _render(session) == ("krea2", FP8)


@pytest.mark.asyncio
async def test_with_two_models_installed_the_caller_chooses(comfy, tmp_path):
    _Comfy.files = [ANIMA, NVFP4]
    async with _session(comfy, tmp_path) as (read, write), ClientSession(read, write) as session:
        await session.initialize()

        guide = await _call(session, "get_guide")
        assert guide.startswith("# Image models")
        assert "`anima`: Anima." in guide and "`krea2`: Krea 2." in guide
        assert guide.count(" Installed.") == 2
        assert "Knows by name: anime, manga and game characters" in guide
        assert "`krea2`: Krea 2. Good at:" in guide and "Knows nobody by name." in guide
        assert "1. The model the user named, even when another suits the request better." in guide
        refused = json.loads(await _call(session, "render", prompt="a lighthouse"))
        assert refused["status"] == "error"
        assert "more than one image model: anima, krea2" in refused["error"]
        report = json.loads(await _call(session, "check_environment"))
        assert report["ready"] is True and "model" not in report
        assert [(item["name"], item["installed"]) for item in report["packages"]] == [
            ("anima", True), ("krea2", True)]

        for name, file in (("krea2", NVFP4), ("anima", ANIMA)):
            guide = await _call(session, "get_guide", package=name)
            assert guide.startswith(f"# Model: {name}") and f'`package: "{name}"`' in guide
            assert await _render(session, name) == (name, file)
        assert ("check_tags" in await _call(session, "get_guide", package="anima"))
        assert ("check_tags" not in await _call(session, "get_guide", package="krea2"))

        # A choice made with use_file belongs to the package it was made for.
        _Comfy.files = [ANIMA, NVFP4, FP8]
        await _call(session, "use_file", kind="model", name=NVFP4, package="krea2")
        assert await _render(session, "krea2") == ("krea2", NVFP4)
        assert await _render(session, "anima") == ("anima", ANIMA)
        listed = json.loads(await _call(session, "list_generations"))
        assert {gen["model"] for gen in listed["generations"]} == {"anima", "krea2"}

        unknown = json.loads(await _call(session, "render", prompt="x", package="flux"))
        assert "no model package 'flux'" in unknown["error"] and "anima" in unknown["error"] and "krea2" in unknown["error"]
