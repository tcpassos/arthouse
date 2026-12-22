"""The person's Civitai and Hugging Face keys: where they come from, the key page, and
asking for a key in a tool call (arthouse.keys)."""
from __future__ import annotations

import asyncio
import http.client
import json
import threading
import time
from types import SimpleNamespace
from urllib.parse import urlencode, urlsplit

import httpx
import pytest

from arthouse import keys, server


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv("CIVITAI_TOKEN", raising=False)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    yield
    keys.PAGE.close()


def test_the_environment_wins_and_the_saved_key_is_read_each_time(tmp_path, monkeypatch):
    assert keys.token_for(tmp_path, "civitai") is None
    keys.save(tmp_path, "civitai", " saved-key-1 ")
    assert keys.token_for(tmp_path, "civitai") == "saved-key-1"
    assert keys.source(tmp_path, "civitai") == "saved"
    keys.key_file(tmp_path, "civitai").write_text("saved-key-2\n", encoding="utf-8")
    assert keys.token_for(tmp_path, "civitai") == "saved-key-2"
    monkeypatch.setenv("CIVITAI_TOKEN", "env-key-12")
    assert keys.token_for(tmp_path, "civitai") == "env-key-12"
    assert keys.source(tmp_path, "civitai") == "environment"
    # What a client passes when the variable is unset is no key.
    monkeypatch.setenv("CIVITAI_TOKEN", "${CIVITAI_TOKEN}")
    assert keys.token_for(tmp_path, "civitai") == "saved-key-2"
    keys.clear(tmp_path, "civitai")
    assert keys.source(tmp_path, "civitai") is None


def test_only_a_key_shaped_value_is_saved(tmp_path):
    for bad in ("", "short", "has space inside", "line\nbreak-key", "x" * 600):
        with pytest.raises(ValueError):
            keys.save(tmp_path, "huggingface", bad)
    assert not keys.key_file(tmp_path, "huggingface").exists()
    assert not list((tmp_path / "keys").glob(".*"))  # no scratch file left behind


@pytest.mark.parametrize("status, body, verdict", [
    (200, {"username": "tiago"}, ("accepted", "tiago")),
    (200, {"name": "tiago-hf"}, ("accepted", "tiago-hf")),
    (401, {}, ("refused", None)),
    (403, {}, ("refused", None)),
    (500, {}, ("unverified", None)),
])
def test_a_key_is_checked_with_the_site(status, body, verdict):
    seen = {}

    def site(request):
        seen["auth"] = request.headers.get("authorization")
        return httpx.Response(status, json=body)

    assert keys.check("civitai", "abcdefgh12", transport=httpx.MockTransport(site)) == verdict
    assert seen["auth"] == "Bearer abcdefgh12"


def test_a_site_that_cannot_be_reached_leaves_the_key_unverified():
    def down(request):
        raise httpx.ConnectError("down")

    assert keys.check("huggingface", "hf_abcdefgh", transport=httpx.MockTransport(down)) == (
        "unverified", None)


def _request(url: str, method: str = "GET", body: str | None = None,
             headers: dict[str, str] | None = None) -> tuple[int, str]:
    parts = urlsplit(url)
    conn = http.client.HTTPConnection(parts.hostname, parts.port, timeout=10)
    conn.request(method, parts.path, body=body, headers=headers or {})
    response = conn.getresponse()
    return response.status, response.read().decode("utf-8")


def _until(true, seconds: float = 5) -> None:
    """The page answers the browser first and closes right after."""
    end = time.monotonic() + seconds
    while not true():
        assert time.monotonic() < end
        time.sleep(0.01)


def _post(url: str, form: dict[str, str], **extra: str) -> tuple[int, str]:
    port = urlsplit(url).port
    form = {"csrf": keys.PAGE.csrf, **form}
    headers = {"Content-Type": "application/x-www-form-urlencoded",
               "Origin": f"http://127.0.0.1:{port}", **extra}
    return _request(url, "POST", urlencode(form), headers)


def test_the_page_saves_a_key_and_then_closes(tmp_path, monkeypatch):
    monkeypatch.setattr(keys, "check", lambda service, key: ("accepted", "tiago"))
    url = keys.PAGE.open(tmp_path, "civitai")
    status, page = _request(url, headers={"Accept-Language": "pt-BR,pt;q=0.9"})
    assert status == 200 and "Chave do Civitai" in page and 'type="password"' in page
    assert "\u00b7" not in page
    status, page = _post(url, {"action": "save", "key": "civitai-key-1"})
    assert status == 200 and "tiago" in page
    assert keys.saved(tmp_path, "civitai") == "civitai-key-1"
    assert keys.PAGE.wait("civitai", 1) == "saved"
    # Closed once saved: the same link no longer answers.
    with pytest.raises(OSError):
        for _ in range(50):
            _request(url)
            threading.Event().wait(0.05)


def test_a_refused_key_is_not_saved(tmp_path, monkeypatch):
    monkeypatch.setattr(keys, "check", lambda service, key: ("refused", None))
    url = keys.PAGE.open(tmp_path, "civitai")
    status, page = _post(url, {"action": "save", "key": "civitai-bad-1"},
                         **{"Accept-Language": "en"})
    assert status == 200 and "did not accept" in page and 'role="alert"' in page
    assert keys.saved(tmp_path, "civitai") is None


@pytest.mark.parametrize("change", ["token", "host", "origin", "service", "size", "csrf"])
def test_the_page_answers_only_its_own_requests(tmp_path, change):
    url = keys.PAGE.open(tmp_path, "huggingface")
    port = urlsplit(url).port
    form = {"action": "save", "key": "hf_abcdefgh", "csrf": keys.PAGE.csrf}
    headers = {"Content-Type": "application/x-www-form-urlencoded",
               "Origin": f"http://127.0.0.1:{port}"}
    if change == "token":
        url = url.replace(urlsplit(url).path.split("/")[1], "wrong")
    elif change == "host":
        headers["Host"] = f"evil.example:{port}"
    elif change == "origin":
        headers["Origin"] = "http://evil.example"
    elif change == "csrf":
        form["csrf"] = "wrong"
    elif change == "service":
        url = url.rsplit("/", 1)[0] + "/other"
    body = urlencode(form) if change != "size" else "key=" + "a" * 5000
    status, _ = _request(url, "POST", body, headers)
    assert status in (404, 413)
    assert keys.saved(tmp_path, "huggingface") is None


def test_other_methods_are_refused(tmp_path):
    url = keys.PAGE.open(tmp_path, "civitai")
    assert _request(url, "PUT", "x")[0] == 405


def test_removing_the_saved_key_asks_first(tmp_path):
    keys.save(tmp_path, "civitai", "civitai-key-1")
    url = keys.PAGE.open(tmp_path, "civitai")
    assert 'value="confirm_clear"' in _request(url)[1]
    status, page = _post(url, {"action": "confirm_clear"})
    assert status == 200 and 'value="clear"' in page and 'value="keep"' in page
    assert keys.saved(tmp_path, "civitai") == "civitai-key-1"
    status, _ = _post(url, {"action": "clear"})
    assert status == 200 and keys.saved(tmp_path, "civitai") is None
    assert keys.PAGE.wait("civitai", 1) == "cleared"


def test_answering_one_service_keeps_the_page_open_for_the_other(tmp_path, monkeypatch):
    monkeypatch.setattr(keys, "check", lambda service, key: ("accepted", None))
    civitai = keys.PAGE.open(tmp_path, "civitai")
    hf = keys.PAGE.open(tmp_path, "huggingface")
    assert _post(civitai, {"key": "civitai-key-1"})[0] == 200
    assert _request(hf)[0] == 200
    assert _post(hf, {"key": "hf_abcdefgh"})[0] == 200
    _until(lambda: keys.PAGE.port() is None)


def _ctx(url_mode: bool, answer: str, then=None):
    elicitation = SimpleNamespace(url=object() if url_mode else None, form=object())
    caps = SimpleNamespace(elicitation=elicitation)
    sent = []

    async def elicit_url(message, url, elicitation_id):
        sent.append(url)
        if then:
            then(url)
        return SimpleNamespace(action=answer)

    async def complete(elicitation_id, related_request_id=None):
        sent.append("complete")

    return SimpleNamespace(client_capabilities=caps, elicit_url=elicit_url, request_id="1",
                           session=SimpleNamespace(send_elicit_complete=complete)), sent


def test_a_client_without_url_mode_gets_the_link_to_show(tmp_path):
    ctx, sent = _ctx(False, "accept")
    asked = asyncio.run(keys.ask(ctx, tmp_path, "civitai", "Downloading needs it.", local=True))
    assert asked["status"] == "key_needed" and asked["key_page"].startswith("http://127.0.0.1:")
    assert asked["key_page"] in asked["tell"] and "Never ask for the key" in asked["never"]
    assert not sent


def test_a_client_with_url_mode_opens_the_page_and_the_tool_waits_for_the_key(tmp_path):
    def person_saves(url):
        threading.Timer(0.2, lambda: (keys.save(tmp_path, "civitai", "civitai-key-1"),
                                      keys.PAGE.finished("civitai"))).start()

    ctx, sent = _ctx(True, "accept", person_saves)
    asked = asyncio.run(keys.ask(ctx, tmp_path, "civitai", "Downloading needs it.", local=True))
    assert asked == {"status": "saved", "service": "Civitai"}
    assert sent[0].startswith("http://127.0.0.1:") and sent[-1] == "complete"


def test_a_declined_page_is_said_and_nothing_waits(tmp_path):
    ctx, _ = _ctx(True, "decline")
    asked = asyncio.run(keys.ask(ctx, tmp_path, "huggingface", "Needs it.", local=True))
    assert asked["status"] == "declined"


def test_on_a_server_the_answer_names_the_secret_and_opens_no_page(tmp_path):
    ctx, sent = _ctx(True, "accept")
    asked = asyncio.run(keys.ask(ctx, tmp_path, "huggingface", "Needs it.", local=False))
    assert asked["status"] == "key_needed" and "HF_TOKEN" in asked["tell"]
    assert "key_page" not in asked and not sent and keys.PAGE.port() is None
    # Seen on a pod: the chat told the person to paste the key in a page that is not there.
    assert "no page opened" in asked["tell"] and "page" not in asked["never"]


def test_manage_keys_on_a_server_never_speaks_of_a_page_it_has(tmp_path, monkeypatch):
    monkeypatch.setenv("ARTHOUSE_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("ARTHOUSE_TRANSPORT", "http")
    monkeypatch.setenv("HF_TOKEN", "hf_" + "a" * 34)
    told = json.loads(asyncio.run(server.manage_keys("huggingface")))["tell"]
    assert "is set in arthouse's environment. arthouse runs on another machine" in told
    assert "the page can" not in told
