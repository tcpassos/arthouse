"""The image route: signed URLs, and nothing outside the images folder."""
from __future__ import annotations

import httpx
import pytest

from arthouse import images

KEY = images.signing_key("test-token-0123456789abcdef")


def _client(tmp_path, key=KEY) -> httpx.AsyncClient:
    app = images.ImageRoute(tmp_path / "images", key)
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


@pytest.fixture
def saved(tmp_path):
    folder = tmp_path / "images"
    folder.mkdir()
    (folder / "20261201-120000-ab12.png").write_bytes(b"\x89PNG fake")
    (tmp_path / "secret.png").write_bytes(b"outside")
    return folder / "20261201-120000-ab12.png"


def test_url_for_signs_the_file_name(saved):
    url = images.url_for(str(saved), "https://pod-8765.proxy.runpod.net/", KEY)
    assert url == ("https://pod-8765.proxy.runpod.net/images/20261201-120000-ab12.png"
                   f"?sig={images.sign(saved.name, KEY)}")
    assert images.url_for(str(saved), "http://127.0.0.1:8765", b"").endswith(".png")
    assert images.url_for("/data/notes.txt", "http://x", KEY) is None


def test_key_depends_on_the_token():
    assert images.signing_key("") == b""
    assert images.signing_key("a" * 24) != images.signing_key("b" * 24)


@pytest.mark.asyncio
async def test_signed_url_serves_the_image(tmp_path, saved):
    async with _client(tmp_path) as client:
        ok = await client.get(f"/images/{saved.name}", params={"sig": images.sign(saved.name, KEY)})
        head = await client.head(f"/images/{saved.name}", params={"sig": images.sign(saved.name, KEY)})
    assert ok.status_code == 200 and ok.content == b"\x89PNG fake"
    assert ok.headers["content-type"] == "image/png"
    assert head.status_code == 200 and head.content == b""


@pytest.mark.asyncio
async def test_a_download_url_is_saved_not_shown(tmp_path, saved):
    url = images.url_for(str(saved), "http://test", KEY)
    async with _client(tmp_path) as client:
        shown = await client.get(url)
        kept = await client.get(images.download_url(url))
        part = await client.get(images.download_url(url), headers={"range": "bytes=0-3"})
        unsigned = await client.get(f"/images/{saved.name}?download=1")
    assert "content-disposition" not in shown.headers
    assert kept.status_code == 200 and kept.content == shown.content
    assert kept.headers["content-disposition"] == f'attachment; filename="{saved.name}"'
    assert part.status_code == 206 and "attachment" in part.headers["content-disposition"]
    assert unsigned.status_code == 403
    assert images.download_url("http://test/images/a.png") == "http://test/images/a.png?download=1"


@pytest.mark.asyncio
@pytest.mark.parametrize("path, params, status", [
    ("/images/20261201-120000-ab12.png", {}, 403),
    ("/images/20261201-120000-ab12.png", {"sig": "0" * 32}, 403),
    ("/images/missing.png", {"sig": images.sign("missing.png", KEY)}, 404),
    ("/images/..%2Fsecret.png", {"sig": images.sign("../secret.png", KEY)}, 404),
    ("/images/sub/secret.png", {"sig": images.sign("sub/secret.png", KEY)}, 404),
    ("/images/generation.json", {"sig": images.sign("generation.json", KEY)}, 404),
])
async def test_route_refuses(tmp_path, saved, path, params, status):
    async with _client(tmp_path) as client:
        response = await client.get(path, params=params)
    assert response.status_code == status
    assert b"outside" not in response.content


@pytest.mark.asyncio
async def test_without_a_key_no_signature_is_needed(tmp_path, saved):
    async with _client(tmp_path, key=b"") as client:
        response = await client.get(f"/images/{saved.name}")
        posted = await client.post(f"/images/{saved.name}")
    assert response.status_code == 200
    assert posted.status_code == 405


def test_a_signature_is_short_enough_to_be_copied_whole():
    import re
    sig = images.sign("20261201-120000-ab12.png", KEY)
    assert re.fullmatch(r"[a-hj-km-np-z2-9]{4}-[a-hj-km-np-z2-9]{4}-[a-hj-km-np-z2-9]{4}", sig)
    assert sig != images.sign("20261201-120000-ab13.png", KEY)
    assert sig != images.sign("20261201-120000-ab12.png", b"another key")


@pytest.mark.asyncio
async def test_a_url_from_before_the_short_signature_still_opens(tmp_path):
    saved = tmp_path / "20261201-120000-ab12.png"
    saved.write_bytes(b"png")
    old = images._sign_v1(saved.name, KEY)
    assert len(old) == 32
    transport = httpx.ASGITransport(app=images.ImageRoute(tmp_path, KEY))
    async with httpx.AsyncClient(transport=transport, base_url="http://arthouse.test") as client:
        assert (await client.get(f"/images/{saved.name}", params={"sig": old})).status_code == 200
        assert (await client.get(f"/images/{saved.name}", params={"sig": old[:-1]})).status_code == 403
