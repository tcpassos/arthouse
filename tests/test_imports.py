"""Bringing in an image arthouse did not make."""
from __future__ import annotations

import base64
import io
import json

import httpx
import pytest
from PIL import Image

from arthouse import images, imports, server
from arthouse.render import generate as gen_mod

PUBLIC = "93.184.216.34"


def _bytes(size=(640, 480), mode="RGB", fmt="PNG", colour=(10, 120, 200), **save) -> bytes:
    buffer = io.BytesIO()
    Image.new(mode, size, colour).save(buffer, format=fmt, **save)
    return buffer.getvalue()


def _host(answers: dict[str, dict], seen: list | None = None) -> httpx.MockTransport:
    """A host that answers each `name/path` with `httpx.Response(**answer)`."""
    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(request)
        return httpx.Response(**answers[request.headers["host"] + request.url.path])
    return httpx.MockTransport(handler)


def test_fetch_connects_to_the_address_it_checked():
    seen: list[httpx.Request] = []
    data = imports.fetch("https://pics.example/a.png#frag", resolver=lambda host: [PUBLIC],
                         transport=_host({"pics.example/a.png": {"status_code": 200, "content": b"img"}},
                                         seen))
    assert data == b"img"
    assert seen[0].url.host == PUBLIC and seen[0].headers["host"] == "pics.example"
    assert seen[0].extensions["sni_hostname"] == "pics.example"
    assert seen[0].headers["accept-encoding"] == "identity"


@pytest.mark.parametrize("url", [
    "http://pics.example/a.png",             # not https
    "https://pics.example:8188/a.png",       # another port
    "https://user:pw@pics.example/a.png",    # credentials
    "https://127.0.0.1/a.png", "https://[::1]/a.png", "https://169.254.169.254/latest",
    "https://10.0.0.5/a.png", "https://[::ffff:127.0.0.1]/a.png", "file:///etc/passwd",
])
def test_fetch_refuses_what_is_not_a_public_https_address(url):
    def never(request):
        raise AssertionError("no request may be made")
    with pytest.raises(imports.ImportFailed):
        imports.fetch(url, resolver=lambda host: [PUBLIC], transport=httpx.MockTransport(never))


@pytest.mark.parametrize("addresses", [["127.0.0.1"], [PUBLIC, "10.1.2.3"], ["::1"], []])
def test_fetch_refuses_a_name_that_answers_at_a_private_address(addresses):
    def never(request):
        raise AssertionError("no request may be made")
    with pytest.raises(imports.ImportFailed, match="public address"):
        imports.fetch("https://inside.example/a.png", resolver=lambda host: addresses,
                      transport=httpx.MockTransport(never))


def test_fetch_checks_every_redirect():
    answers = {
        "pics.example/a": {"status_code": 302, "headers": {"location": "https://cdn.example/b"}},
        "cdn.example/b": {"status_code": 200, "content": b"img"},
        "pics.example/in": {"status_code": 302, "headers": {"location": "https://inside.example/x"}},
        "pics.example/http": {"status_code": 302, "headers": {"location": "http://cdn.example/b"}},
        "pics.example/loop": {"status_code": 302, "headers": {"location": "/loop"}},
    }
    resolver = lambda host: ["127.0.0.1"] if host == "inside.example" else [PUBLIC]
    assert imports.fetch("https://pics.example/a", resolver=resolver,
                         transport=_host(answers)) == b"img"
    for path, said in (("in", "public address"), ("http", "https"), ("loop", "too many")):
        with pytest.raises(imports.ImportFailed, match=said):
            imports.fetch(f"https://pics.example/{path}", resolver=resolver,
                          transport=_host(answers))


def test_fetch_stops_at_the_size_limit_and_on_an_error(monkeypatch):
    monkeypatch.setattr(imports, "MAX_BYTES", 100)
    answers = {
        "pics.example/said": {"status_code": 200, "headers": {"content-length": "5000"}, "content": b"x"},
        "pics.example/unsaid": {"status_code": 200, "content": b"x" * 500},
        "pics.example/gone": {"status_code": 404},
    }
    for path, said in (("said", "larger than"), ("unsaid", "larger than"), ("gone", "HTTP 404")):
        with pytest.raises(imports.ImportFailed, match=said):
            imports.fetch(f"https://pics.example/{path}", resolver=lambda host: [PUBLIC],
                          transport=_host(answers))


def test_the_stored_size_keeps_the_proportions_on_the_grid():
    assert imports.stored_size((4000, 3000), 1024 * 1024) == (1184, 880)
    assert imports.stored_size((300, 300), 1024 * 1024) == (1024, 1024)
    assert imports.stored_size((4000, 400), 1024 * 1024) == (3232, 320)
    assert imports.stored_size((10000, 100), 1024 * 1024)[1] == imports.MIN_SIDE


def test_prepared_is_upright_opaque_and_without_metadata():
    exif = Image.Exif()
    exif[0x0112] = 6                       # rotated: the picture is really 480x640
    exif[0x010F] = "a camera"
    upright = imports.prepared(_bytes(fmt="JPEG", exif=exif), 640 * 480)
    assert upright.size == (480, 640) and upright.mode == "RGB" and not upright.getexif()
    clear = imports.prepared(_bytes(mode="RGBA", colour=(0, 0, 0, 0)), 640 * 480)
    assert clear.getpixel((5, 5)) == (255, 255, 255)        # transparent goes onto white
    assert imports.prepared(_bytes(fmt="WEBP"), 640 * 480).size == (640, 480)


def test_prepared_refuses_what_is_not_a_picture_it_takes(monkeypatch):
    for data in (b"<html>not an image</html>", _bytes(fmt="GIF"), _bytes(fmt="BMP"), b""):
        with pytest.raises(imports.ImportFailed):
            imports.prepared(data, 640 * 480)
    monkeypatch.setattr(imports, "MAX_PIXELS", 1000)
    with pytest.raises(imports.ImportFailed, match="too large"):
        imports.prepared(_bytes(), 640 * 480)


# ----- the tool -------------------------------------------------------------------

@pytest.fixture
def world(monkeypatch, tmp_path):
    monkeypatch.setenv("ARTHOUSE_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(server, "_settings", None)
    monkeypatch.setattr(server, "_packages", None)
    monkeypatch.setattr(imports, "fetch", lambda url: _bytes((1600, 1200), fmt="JPEG"))
    return server.settings()


def _summary(result) -> dict:
    return json.loads(result[0] if isinstance(result, list) else result.content[0].text)


@pytest.mark.asyncio
async def test_import_image_stores_a_finished_generation(world):
    result = await server.import_image("https://pics.example/a.jpg", package="anima")
    told = _summary(result)
    assert told["status"] == "done" and told["operation"] == "import" and told["model"] == "anima"
    assert (told["width"], told["height"], told["size"]) == (1168, 880, "1168x880")
    assert "has no prompt" in told["next"]
    assert [block.type for block in result.content] == ["text", "image"]   # with a preview
    gen = gen_mod.load_generation(world.generations_dir, told["generation_id"])
    assert gen.prompt == "" and Image.open(gen.images[0]).size == (1168, 880)
    page, _ = gen_mod.list_generations(world.generations_dir)
    assert page[0]["operation"] == "import"
    # No page: a chat shows one for every call of a tool that declares it.
    assert result.meta is None
    assert "ui" not in (server.mcp._tool_manager._tools["import_image"].meta or {})


@pytest.mark.asyncio
async def test_import_image_says_why_it_could_not(world, monkeypatch):
    def refuse(url):
        raise imports.ImportFailed("the link does not lead to a public address")
    monkeypatch.setattr(imports, "fetch", refuse)
    result = await server.import_image("https://127.0.0.1/a.png", package="anima")
    assert result.is_error and "public address" in _summary(result)["error"]


@pytest.mark.asyncio
async def test_an_edit_of_an_imported_image_needs_a_prompt(world):
    source = _summary(await server.import_image("https://pics.example/a.jpg", package="anima"))
    for operation in ("redraw", "instruct", "expand"):
        told = _summary(await server.edit(source["generation_id"], operation))
        assert told["status"] == "error" and "has no prompt" in told["error"], operation
    # An upscale by the upscale model alone reads no prompt; with a strength it redraws.
    told = _summary(await server.edit(source["generation_id"], "upscale"))
    assert "has no prompt" not in told["error"]
    told = _summary(await server.edit(source["generation_id"], "upscale", strength=0.2))
    assert told["status"] == "error" and "has no prompt" in told["error"]


@pytest.mark.asyncio
async def test_without_a_link_the_user_gives_the_picture_on_a_page(world):
    assert (await server.import_image(package="anima")).is_error   # nothing to reach
    result = await server.ask_for_image(package="anima")
    told = _summary(result)
    import_id = told["generation_id"]
    assert told["status"] == "waiting" and len(result.content) == 1
    config = result.meta["mcp-canvas"]
    assert config["mode"] == "picture" and "image" not in config
    assert "imageTool" not in config  # nothing to fetch: the page must not ask
    assert "saveUrl" not in config    # over stdio there is nowhere to post
    assert config["saveTool"] == {"name": "save_picture", "arguments": {"import_id": import_id}}
    # Until the picture is there, the id says so instead of "no generation".
    waiting = _summary(await server.edit(import_id, "redraw", prompt="a cat"))
    assert "has not arrived yet" in waiting["error"]
    # The page hands the picture to its tool (over stdio there is no route to post to).
    picture = {"mimeType": "image/jpeg",
               "data": base64.b64encode(_bytes((800, 600), fmt="JPEG")).decode()}
    saved = json.loads(server.save_picture(import_id, picture))
    assert saved["generation_id"] == import_id and "Picture saved" in saved["message"]
    gen = gen_mod.load_generation(world.generations_dir, import_id)
    assert gen.operation == "import" and (gen.width, gen.height) == (1168, 880)
    # A second picture replaces the first; what is not a picture is refused.
    again = {"mimeType": "image/png",
             "data": base64.b64encode(_bytes((600, 800), fmt="PNG")).decode()}
    assert json.loads(server.save_picture(import_id, again))["width"] == 880
    assert "error" in json.loads(server.save_picture(import_id, {"mimeType": "image/png", "data": "bm90IGFuIGltYWdl"}))
    assert "error" in json.loads(server.save_picture("20200101-000000-dead", picture))


@pytest.mark.asyncio
async def test_over_http_the_page_posts_the_picture_to_the_image_route(world, monkeypatch):
    monkeypatch.setenv("ARTHOUSE_TRANSPORT", "http")
    monkeypatch.setenv("ARTHOUSE_PUBLIC_URL", "https://pod.example")
    monkeypatch.setattr(server, "_settings", None)
    cfg = server.settings()
    result = await server.ask_for_image(package="anima")
    import_id = _summary(result)["generation_id"]
    save_url = result.meta["mcp-canvas"]["saveUrl"]
    assert save_url.startswith(f"https://pod.example/images/{import_id}.png?key=")
    route = images.ImageRoute(cfg.images_dir, images.signing_key(""), server.uploads)
    path = save_url.removeprefix("https://pod.example")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=route),
                                 base_url="http://arthouse") as client:
        preflight = await client.options(path)
        assert preflight.status_code == 204
        assert preflight.headers["access-control-allow-origin"] == "*"
        assert "content-type" in preflight.headers["access-control-allow-headers"]
        taken = await client.post(path, content=_bytes((800, 600), fmt="JPEG"),
                                  headers={"content-type": "image/jpeg"})
        assert taken.status_code == 200 and taken.headers["access-control-allow-origin"] == "*"
        assert taken.json()["generation_id"] == import_id
        assert (await client.post(path, content=b"not a picture")).status_code == 422
        for wrong in (path.split("?")[0], path + "x", path.replace(import_id, "20200101-000000-dead")):
            refused = await client.post(wrong, content=_bytes())
            assert refused.status_code == 403 and "expired" in refused.json()["error"]
        monkeypatch.setattr(server.uploads, "max_bytes", 10)
        assert (await client.post(path, content=_bytes())).status_code == 413
    assert gen_mod.load_generation(cfg.generations_dir, import_id).width == 1168


def test_the_page_may_connect_to_the_public_address_only(monkeypatch):
    resource = server.mcp._resource_manager._resources[server.canvas.RESOURCE_URI]
    monkeypatch.setattr(resource, "meta", None)
    server._let_the_page_send("")
    assert resource.meta is None
    server._let_the_page_send("https://pod.example/base")
    assert resource.meta == {"ui": {"csp": {"connectDomains": ["https://pod.example"]}}}


@pytest.mark.asyncio
async def test_import_image_on_a_video_only_comfyui_needs_no_package(world, monkeypatch):
    async def none_installed():
        return []
    monkeypatch.setattr(server, "available", none_installed)
    told = _summary(await server.import_image("https://pics.example/a.jpg"))
    assert told["status"] == "done" and told["model"] == ""
    assert "video workflow" in told["next"]
    # Once an image model is there, edit works on it with that model.
    async def anima_installed():
        return ["anima"]
    monkeypatch.setattr(server, "available", anima_installed)
    edited = _summary(await server.edit(told["generation_id"], "redraw"))
    assert "prompt" in edited["error"] and "no model package" not in edited["error"]


@pytest.mark.asyncio
async def test_import_image_still_asks_which_model_when_comfyui_cannot_tell(world, monkeypatch):
    async def unknown():
        return None
    monkeypatch.setattr(server, "available", unknown)
    result = await server.import_image("https://pics.example/a.jpg")
    assert result.is_error and "package" in _summary(result)["error"]


@pytest.mark.asyncio
async def test_an_upscaled_import_still_needs_a_prompt_to_be_redrawn(world, monkeypatch):
    from arthouse.render import edit as edit_mod
    from arthouse.render.client import ComfyClient
    from tests.test_edit import UPSCALER, FakeComfy
    fake = FakeComfy()
    fake.files, fake.types = [*fake.files, UPSCALER], list(edit_mod.UPSCALER_NODES)
    monkeypatch.setattr(server, "_client", lambda: ComfyClient(
        "http://comfy.test", transport=httpx.MockTransport(fake)))
    source = _summary(await server.import_image("https://pics.example/a.jpg", package="anima"))
    up = _summary(await server.edit(source["generation_id"], "upscale"))
    assert up["status"] == "done", up
    told = _summary(await server.edit(up["generation_id"], "redraw"))
    assert told["status"] == "error" and "has no prompt" in told["error"]
    # A description given with the upscale is kept for the next edit.
    up = _summary(await server.edit(source["generation_id"], "upscale", prompt="1girl, red coat"))
    assert gen_mod.load_generation(world.generations_dir, up["generation_id"]).prompt == "1girl, red coat"
