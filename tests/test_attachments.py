"""Pictures the user already gave: a file on this machine, an image attached in the chat."""
from __future__ import annotations

import io
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from PIL import Image

from arthouse import attachments, http, imports, server
from arthouse.render import generate as gen_mod

CHAT = "0b6f3c1e-1111-4a2b-9c3d-0123456789ab"
USER_MSG = "5d0e9a7b-2222-4c3d-8e4f-0123456789ab"
FILE_A = "aaaaaaaa-0000-4000-8000-000000000001"
FILE_B = "bbbbbbbb-0000-4000-8000-000000000002"
FILE_C = "cccccccc-0000-4000-8000-000000000003"


def _png(size=(640, 480)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, (200, 40, 40)).save(buffer, format="PNG")
    return buffer.getvalue()


# ----- a file on this machine -------------------------------------------------------

@pytest.fixture
def home(tmp_path):
    home = tmp_path / "home"
    (home / "Pictures").mkdir(parents=True)
    (home / "Downloads").mkdir()
    (home / "secret").mkdir()
    (home / "Pictures" / "cat.png").write_bytes(_png())
    (home / "secret" / "id.png").write_bytes(_png())
    return home


def _folders(home, extra=""):
    return attachments.allowed_folders(extra, home=home, cwd=home)


def test_a_picture_in_an_allowed_folder_is_read(home):
    data = attachments.read_local(str(home / "Pictures" / "cat.png"), _folders(home))
    assert data == (home / "Pictures" / "cat.png").read_bytes()


@pytest.mark.parametrize("wrap", ['"{}"', "'{}'", "  {}  ", "file://{}"])
def test_a_path_is_taken_as_copied(home, wrap):
    path = str(home / "Pictures" / "cat.png")
    assert attachments.read_local(wrap.format(path), _folders(home))


def test_a_file_url_with_spaces(home):
    (home / "Pictures" / "my cat.png").write_bytes(_png())
    url = "file://" + str(home / "Pictures" / "my%20cat.png")
    assert attachments.read_local(url, _folders(home))


def test_outside_the_folders_says_the_same_whether_or_not_the_file_exists(home):
    folders = _folders(home)
    with pytest.raises(attachments.AttachmentError) as there:
        attachments.read_local(str(home / "secret" / "id.png"), folders)
    with pytest.raises(attachments.AttachmentError) as missing:
        attachments.read_local(str(home / "secret" / "nothing.png"), folders)
    assert str(there.value) == str(missing.value)
    with pytest.raises(attachments.AttachmentError) as absent_inside:
        attachments.read_local(str(home / "Pictures" / "nothing.png"), folders)
    assert str(absent_inside.value) == str(there.value)


def test_more_folders_can_be_allowed(home):
    folders = _folders(home, extra=str(home / "secret"))
    assert attachments.read_local(str(home / "secret" / "id.png"), folders)


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks need privileges on Windows")
def test_a_link_out_of_the_folders_is_followed_before_the_check(home):
    (home / "Pictures" / "link.png").symlink_to(home / "secret" / "id.png")
    (home / "Pictures" / "up").symlink_to(home / "secret")
    folders = _folders(home)
    for path in (home / "Pictures" / "link.png", home / "Pictures" / "up" / "id.png",
                 home / "Pictures" / ".." / "secret" / "id.png"):
        with pytest.raises(attachments.AttachmentError):
            attachments.read_local(str(path), folders)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no named pipes here")
def test_a_pipe_is_not_opened(home):
    os.mkfifo(home / "Pictures" / "pipe.png")
    with pytest.raises(attachments.AttachmentError):
        attachments.read_local(str(home / "Pictures" / "pipe.png"), _folders(home))


def test_a_folder_and_a_relative_path_are_refused(home):
    folders = _folders(home)
    with pytest.raises(attachments.AttachmentError):
        attachments.read_local(str(home / "Pictures"), folders)
    with pytest.raises(attachments.AttachmentError, match="full path"):
        attachments.read_local("Pictures/cat.png", folders)


def test_a_big_file_is_refused_before_it_is_read(home, monkeypatch):
    monkeypatch.setattr(imports, "MAX_BYTES", 100)
    with pytest.raises(attachments.AttachmentError, match="larger than"):
        attachments.read_local(str(home / "Pictures" / "cat.png"), _folders(home))


@pytest.mark.parametrize("path", [
    r"\\attacker\share\a.png", "//attacker/share/a.png", r"\\?\C:\Users\a.png",
    r"\\.\pipe\x", "file://attacker/share/a.png",
])
def test_network_and_device_paths_are_refused_before_anything_is_opened(path, monkeypatch):
    def never(*args, **kwargs):
        raise AssertionError("nothing may be opened")
    monkeypatch.setattr(os, "open", never)
    monkeypatch.setattr(Path, "resolve", never)
    with pytest.raises(attachments.AttachmentError, match="network paths"):
        attachments.read_local(path, [])


def test_the_folders_are_the_usual_ones_and_the_project(home, tmp_path):
    project = home / "code" / "shop"
    project.mkdir(parents=True)
    folders = attachments.allowed_folders("", home=home, cwd=project)
    assert set(folders) == {(home / "Pictures").resolve(), (home / "Downloads").resolve(),
                            project.resolve()}
    # Started in the home folder itself, or outside it: not a project folder.
    assert project.resolve() not in attachments.allowed_folders("", home=home, cwd=home)
    assert tmp_path.resolve() not in attachments.allowed_folders("", home=home, cwd=tmp_path)


def test_linux_names_its_folders_in_the_users_language(home, monkeypatch):
    (home / "Imagens").mkdir()
    config = home / ".config"
    config.mkdir()
    (config / "user-dirs.dirs").write_text('XDG_PICTURES_DIR="$HOME/Imagens"\n')
    monkeypatch.setenv("XDG_CONFIG_HOME", str(config))
    assert (home / "Imagens").resolve() in _folders(home)


# ----- an image attached in the chat ------------------------------------------------

def _chat(messages: dict) -> dict:
    return {"id": CHAT, "chat": {"history": {"messages": messages, "currentId": "x"}}}


def _file(file_id, content_type="image/png"):
    return {"type": "file", "id": file_id, "url": file_id, "name": "a.png",
            "content_type": content_type}


MESSAGES = {
    "m1": {"id": "m1", "role": "user", "parentId": None, "files": [_file(FILE_A)]},
    "m2": {"id": "m2", "role": "assistant", "parentId": "m1"},
    # Another branch: an edit of the next question, with a picture of its own.
    "m3x": {"id": "m3x", "role": "user", "parentId": "m2", "files": [_file(FILE_C)]},
    USER_MSG: {"id": USER_MSG, "role": "user", "parentId": "m2",
               "files": [_file(FILE_B), _file("dddddddd-0000-4000-8000-000000000004",
                                              "application/pdf")]},
}


def test_the_pictures_of_the_branch_in_the_order_they_were_attached():
    every, latest = attachments.chat_files(_chat(MESSAGES), USER_MSG)
    assert every == [FILE_A, FILE_B] and latest == [FILE_B]
    assert attachments.pick(every, latest, "last") == FILE_B
    assert attachments.pick(every, latest, "1") == FILE_A
    with pytest.raises(attachments.AttachmentError, match="from 1 to 2"):
        attachments.pick(every, latest, "3")


def test_last_is_the_latest_in_the_conversation_when_this_message_has_none():
    messages = {**MESSAGES, "m5": {"id": "m5", "role": "user", "parentId": USER_MSG}}
    every, latest = attachments.chat_files(_chat(messages), "m5")
    assert latest == [] and attachments.pick(every, latest, "last") == FILE_B


def test_no_picture_and_odd_histories():
    with pytest.raises(attachments.AttachmentError, match="no picture"):
        attachments.pick(*attachments.chat_files(_chat({}), USER_MSG), "last")
    loop = {"a": {"role": "user", "parentId": "b", "files": [_file(FILE_A)]},
            "b": {"role": "user", "parentId": "a"}}
    assert attachments.chat_files(_chat(loop), "a")[0] == [FILE_A]
    bad = {"a": {"role": "user", "parentId": None, "files": [_file("../../etc/passwd")]}}
    assert attachments.chat_files(_chat(bad), "a") == ([], [])


@pytest.mark.parametrize("headers", [
    None, {},
    {"x-arthouse-chat-id": CHAT, "x-arthouse-user-message-id": USER_MSG},   # no session
    {"x-arthouse-chat-id": "", "x-arthouse-user-message-id": "",            # a page's call
     "authorization": "Bearer jwt"},
    {"x-arthouse-chat-id": "../x", "x-arthouse-user-message-id": USER_MSG,
     "authorization": "Bearer jwt"},
])
def test_only_a_request_from_a_chat_names_one(headers):
    assert attachments.chat_request(headers) is None


def _open_webui(chat: dict, files: dict[str, bytes], seen: list):
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.headers.get("authorization") != "Bearer user-jwt":
            return httpx.Response(401)
        if request.url.path == f"/api/v1/chats/{CHAT}":
            return httpx.Response(200, json=chat)
        for file_id, data in files.items():
            if request.url.path == f"/api/v1/files/{file_id}/content":
                return httpx.Response(200, content=data)
        return httpx.Response(404)
    return httpx.MockTransport(handler)


def test_the_picture_is_read_from_open_webui_with_the_users_session():
    seen: list = []
    request = attachments.ChatRequest(CHAT, USER_MSG, "Bearer user-jwt")
    data = attachments.fetch_from_open_webui(
        "http://127.0.0.1:3000", request, "last",
        transport=_open_webui(_chat(MESSAGES), {FILE_B: b"picture-b"}, seen))
    assert data == b"picture-b"
    assert [r.url.path for r in seen] == [f"/api/v1/chats/{CHAT}",
                                          f"/api/v1/files/{FILE_B}/content"]
    with pytest.raises(attachments.AttachmentError, match="HTTP 401"):
        attachments.fetch_from_open_webui(
            "http://127.0.0.1:3000", attachments.ChatRequest(CHAT, USER_MSG, "Bearer other"),
            "last", transport=_open_webui(_chat(MESSAGES), {}, []))


def test_a_big_attachment_is_refused(monkeypatch):
    monkeypatch.setattr(imports, "MAX_BYTES", 4)
    request = attachments.ChatRequest(CHAT, USER_MSG, "Bearer user-jwt")
    with pytest.raises(attachments.AttachmentError, match="larger than"):
        attachments.fetch_from_open_webui(
            "http://127.0.0.1:3000", request, "1",
            transport=_open_webui(_chat(MESSAGES), {FILE_A: b"0123456789"}, []))


# ----- the tool -----------------------------------------------------------------------

@pytest.fixture
def world(monkeypatch, tmp_path):
    monkeypatch.setenv("ARTHOUSE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.delenv("ARTHOUSE_OPENWEBUI_URL", raising=False)
    monkeypatch.setattr(server, "_settings", None)
    monkeypatch.setattr(server, "_packages", None)
    return tmp_path


def _summary(result) -> dict:
    return json.loads(result.content[0].text)


def _ctx(headers: dict[str, str]):
    return SimpleNamespace(request_context=SimpleNamespace(
        request=SimpleNamespace(headers=headers)))


@pytest.mark.asyncio
async def test_import_image_takes_a_local_file_over_stdio(world, home, monkeypatch):
    folders = _folders(home)
    monkeypatch.setattr(attachments, "allowed_folders", lambda: folders)
    result = await server.import_image(path=str(home / "Pictures" / "cat.png"), package="anima")
    told = _summary(result)
    assert told["status"] == "done" and told["operation"] == "import"
    assert [block.type for block in result.content] == ["text", "image"]
    # Outside the folders: an error that says why and points to the page.
    result = await server.import_image(path=str(home / "secret" / "id.png"), package="anima")
    told = _summary(result)
    assert result.is_error and "could not be taken from the path" in told["error"]
    assert "ask_for_image" in told["next"] and result.meta is None


@pytest.mark.asyncio
async def test_import_image_reads_no_path_when_arthouse_is_not_on_the_users_machine(
        world, home, monkeypatch):
    monkeypatch.setenv("ARTHOUSE_TRANSPORT", "http")
    monkeypatch.setattr(attachments, "read_local", lambda *a: pytest.fail("read a file"))
    told = _summary(await server.import_image(path=str(home / "Pictures" / "cat.png"),
                                              package="anima"))
    assert told["status"] == "error" and "another machine" in told["error"]


@pytest.mark.asyncio
async def test_import_image_takes_the_picture_attached_in_the_chat(world, monkeypatch):
    monkeypatch.setenv("ARTHOUSE_TRANSPORT", "http")
    monkeypatch.setenv("ARTHOUSE_OPENWEBUI_URL", "http://127.0.0.1:3000")
    seen: list = []
    transport = _open_webui(_chat(MESSAGES), {FILE_B: _png((900, 600))}, seen)
    real = attachments.fetch_from_open_webui
    monkeypatch.setattr(attachments, "fetch_from_open_webui",
                        lambda url, req, which, **kw: real(url, req, which,
                                                                       transport=transport, **kw))
    headers = {"x-arthouse-chat-id": CHAT, "x-arthouse-user-message-id": USER_MSG,
               "authorization": "Bearer user-jwt"}
    told = _summary(await server.import_image(attachment="last", package="anima",
                                              ctx=_ctx(headers)))
    assert told["status"] == "done"
    gen = gen_mod.load_generation(server.settings().generations_dir, told["generation_id"])
    assert gen.width > gen.height
    # A request with no chat behind it (another client): the page, saying why.
    told = _summary(await server.import_image(attachment="last", package="anima",
                                              ctx=_ctx({})))
    assert told["status"] == "error" and "does not share its attachments" in told["error"]


@pytest.mark.asyncio
async def test_import_image_takes_one_source_at_a_time(world):
    result = await server.import_image(url="https://a.example/a.png", path="/x.png")
    assert result.is_error and "only one of path, url" in _summary(result)["error"]


# ----- the token beside the user's session ---------------------------------------------

TOKEN = "test-token-0123456789abcdef"


async def _ok_app(scope, receive, send):
    await send({"type": "http.response.start", "status": 200, "headers": []})
    await send({"type": "http.response.body", "body": b"ok"})


@pytest.mark.asyncio
@pytest.mark.parametrize("headers, status", [
    ({"Authorization": "Bearer user-jwt", "X-Arthouse-Token": TOKEN}, 200),
    ({"X-Arthouse-Token": TOKEN}, 200),
    ({"Authorization": "Bearer user-jwt"}, 401),
    ({"Authorization": "Bearer user-jwt", "X-Arthouse-Token": "wrong"}, 401),
    ({"X-Arthouse-Token": f"Bearer {TOKEN}"}, 401),
])
async def test_the_token_may_come_in_its_own_header(headers, status):
    app = http.BearerTokenMiddleware(_ok_app, TOKEN)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                 base_url="http://test") as client:
        assert (await client.get("/mcp", headers=headers)).status_code == status


def test_a_linux_folder_that_is_the_home_itself_is_not_taken(home, monkeypatch):
    config = home / ".config"
    config.mkdir()
    (config / "user-dirs.dirs").write_text('XDG_DESKTOP_DIR="$HOME/"\n')
    monkeypatch.setenv("XDG_CONFIG_HOME", str(config))
    folders = _folders(home)
    assert home.resolve() not in folders
    with pytest.raises(attachments.AttachmentError):
        attachments.read_local(str(home / "secret" / "id.png"), folders)
    # Named on purpose, it is.
    assert home.resolve() in _folders(home, extra=str(home))


def test_an_odd_number_is_refused_with_the_usual_message():
    with pytest.raises(attachments.AttachmentError):
        attachments.pick([FILE_A], [], "²")


@pytest.mark.asyncio
async def test_a_given_file_that_is_not_a_picture_points_to_the_page(world, home, monkeypatch):
    (home / "Pictures" / "notes.png").write_bytes(b"not a picture at all")
    folders = _folders(home)
    monkeypatch.setattr(attachments, "allowed_folders", lambda: folders)
    result = await server.import_image(path=str(home / "Pictures" / "notes.png"), package="anima")
    told = _summary(result)
    assert result.is_error and "ask_for_image" in told["next"]


@pytest.mark.asyncio
async def test_a_bad_link_asks_for_the_image_file_before_the_page(world, monkeypatch):
    def refuse(url):
        raise imports.ImportFailed("the link must be an https address")
    monkeypatch.setattr(imports, "fetch", refuse)
    told = _summary(await server.import_image(url="http://a.example/a.png", package="anima"))
    assert told["next"].startswith("Pass the address of the image file")


@pytest.mark.asyncio
async def test_a_chat_without_pages_is_not_given_one(world):
    result = await server.ask_for_image(package="anima", ctx=_ctx({}))
    told = _summary(result)
    assert result.is_error and result.meta is None and "import_image" in told["next"]
    assert not server._open_imports or told.get("generation_id") is None
