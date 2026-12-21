"""What the model reads of the tools with every message: lean schemas, and no text that
another place it reads before already says."""
import asyncio
import time

import pytest
from mcp import Client

from arthouse import scene_server
from arthouse import server as srv

#: The tool list looks at what is ready in the background here (see conftest).
CHECKS_READY = True


@pytest.fixture(autouse=True)
def _no_check_left_running():
    yield
    if srv._ready_check is not None and not srv._ready_check.done():
        srv._ready_check.cancel()


def test_a_lean_schema_has_no_titles_and_no_null_choices():
    schema = {
        "title": "renderArguments", "type": "object", "required": ["prompt"],
        "properties": {
            "prompt": {"title": "Prompt", "type": "string"},
            "title": {"default": "", "title": "Title", "type": "string"},
            "seed": {"anyOf": [{"type": "integer"}, {"type": "null"}], "default": None,
                     "title": "Seed"},
            "control": {"anyOf": [{"type": "object"}, {"type": "array"}, {"type": "null"}],
                        "default": None, "title": "Control"},
            "count": {"default": 1, "title": "Count", "type": "integer"},
        },
    }
    assert srv.lean_schema(schema) == {
        "type": "object", "required": ["prompt"],
        "properties": {
            "prompt": {"type": "string"},
            "title": {"default": "", "type": "string"},  # a parameter named title stays
            "seed": {"type": "integer"},
            "control": {"anyOf": [{"type": "object"}, {"type": "array"}]},
            "count": {"default": 1, "type": "integer"},
        },
    }


@pytest.mark.asyncio
async def test_the_published_tools_are_lean_and_still_take_null():
    for tool in await srv.mcp.list_tools():
        text = str(tool.input_schema)
        assert "'title'" not in text.replace("'title': {", ""), tool.name
        assert "'null'" not in text, tool.name

    server = srv.ArthouseServer("lean")

    @server.tool()
    def echo(word: str, extra: str | None = None) -> str:
        return f"{word}:{extra}"

    async with Client(server) as client:
        listed = (await client.list_tools()).tools[0].input_schema
        assert listed["properties"]["extra"] == {"type": "string"}
        result = await client.call_tool("echo", {"word": "a", "extra": None})
        assert result.content[0].text == "a:None"


@pytest.mark.asyncio
async def test_what_edit_and_render_leave_to_the_guide_is_in_the_guide():
    # The tool descriptions name these and send the model to get_guide for the rest.
    area = srv._area_line({"sam3": "x"})
    assert "Every match is repainted" in area and "`mark_area`" in area
    tools = {tool.name: tool.description for tool in await srv.mcp.list_tools()}
    assert '"Changing an earlier image"' in tools["edit"]
    assert '"Following an earlier image"' in tools["render"]
    for pkg in srv.image_packages().values():
        if pkg.controls:
            control = "\n".join(srv._control_lines(pkg))
            assert "Following an earlier image" in control, pkg.name
        if pkg.edits() or pkg.instruct():
            assert "## Changing an earlier image (`edit`)" in srv._edit_lines(pkg), pkg.name
            imports = "\n".join(srv._import_lines(pkg))
            assert all(f"`{way}" in imports for way in ("attachment", "path", "url")), pkg.name


@pytest.mark.asyncio
async def test_the_blocks_are_described_once():
    tools = {tool.name: tool.description for tool in await srv.mcp.list_tools()}
    assert scene_server._BLOCKS_HELP in tools["scene_update"]
    assert scene_server._BLOCKS_HELP not in tools["plan_scene"]
    assert "as scene_update describes it" in " ".join(tools["plan_scene"].split())


@pytest.mark.asyncio
async def test_a_folder_of_ones_own_packages_still_gets_the_video_guide(monkeypatch, tmp_path):
    (tmp_path / "wan22").symlink_to(srv.settings().models_dir / "wan22")
    monkeypatch.setenv("ARTHOUSE_MODELS_DIR", str(tmp_path))
    monkeypatch.setattr(srv, "_settings", None)
    monkeypatch.setattr(srv, "_packages", None)

    async def unknown():
        return None

    monkeypatch.setattr(srv, "_workflow_states", unknown)
    assert list(srv.packages()) == ["wan22"]
    assert "### The loop" in await srv._video_guide(srv.packages()["wan22"])


@pytest.mark.asyncio
async def test_a_video_package_guide_says_how_to_make_a_video(monkeypatch):
    async def unknown():
        return None

    monkeypatch.setattr(srv, "_workflow_states", unknown)
    packages = srv.packages()
    makers = [p for p in packages.values() if p.workflows() and not p.works_on]
    extras = [p for p in packages.values() if p.workflows() and p.works_on]
    assert makers and extras
    for pkg in makers:
        guide = await srv._video_guide(pkg)
        assert "### The loop" in guide, pkg.name
        if pkg.timeline:  # what "A scene of several clips" points back to
            assert guide.index("Scenes:") < guide.index("## Making a video"), pkg.name
    for pkg in extras:
        assert "### The loop" not in await srv._video_guide(pkg), pkg.name


SCENE_TOOLS = {"plan_scene", "scene_update", "scene_keyframe", "render_scene"}


def _states(ready: set[str]) -> dict[str, dict]:
    """Every workflow of every package, ready only for the packages in `ready`."""
    return {f"{name}.{w}": ({} if name in ready else {"nodes": ["Missing"]})
            for name, pkg in srv.packages().items() for w in pkg.workflows()}


@pytest.fixture
def changes():
    """The list changes told to listening clients during the test."""
    seen: list = []
    unsubscribe = srv.tool_events.subscribe(seen.append)
    yield seen
    unsubscribe()


@pytest.mark.asyncio
async def test_every_tool_shows_while_what_is_ready_is_not_known(monkeypatch):
    async def slow():
        await asyncio.sleep(30)

    monkeypatch.setattr(srv, "_workflow_states", slow)
    started = time.monotonic()
    names = {tool.name for tool in await srv.mcp.list_tools()}
    # The list never waits for ComfyUI: it looks in the background.
    assert time.monotonic() - started < 5
    assert SCENE_TOOLS | {"improve_video"} <= names
    assert not srv._ready_check.done()


@pytest.mark.asyncio
async def test_the_list_changes_once_the_background_look_is_done(monkeypatch):
    async def none_ready():
        states = _states(set())
        await srv._note_ready(states)
        return states

    monkeypatch.setattr(srv, "_workflow_states", none_ready)
    assert "plan_scene" in {tool.name for tool in await srv.mcp.list_tools()}
    await srv._ready_check
    assert "plan_scene" not in {tool.name for tool in await srv.mcp.list_tools()}
    assert srv._ready_check.done()  # fresh: the next list does not look again


@pytest.mark.asyncio
async def test_an_install_during_a_look_makes_the_next_list_look_again():
    era = srv._ready_era
    srv.forget_available()  # an install ended while ComfyUI was being asked
    await srv._note_ready(_states(set()), era)
    assert SCENE_TOOLS <= srv.hidden_tools()
    assert srv._ready_at == 0.0
    await srv._note_ready(_states(set()), srv._ready_era)
    assert srv._ready_at > 0.0


@pytest.mark.asyncio
async def test_the_scene_tools_show_only_with_a_package_that_makes_scenes(changes):
    seen = changes
    await srv._note_ready(_states(set()))
    names = {tool.name for tool in await srv.mcp.list_tools()}
    assert not (SCENE_TOOLS | {"improve_video"}) & names
    # What reads or shows what exists stays: an earlier video, a scene made before.
    assert {"get_scene", "show_scene", "play_video", "run_workflow", "elements"} <= names
    assert len(seen) == 1

    makers = {name for name, pkg in srv.packages().items() if pkg.timeline}
    await srv._note_ready(_states(makers))
    names = {tool.name for tool in await srv.mcp.list_tools()}
    assert SCENE_TOOLS <= names and "improve_video" not in names
    assert len(seen) == 2

    await srv._note_ready(_states(makers | {"video"}))
    assert "improve_video" in {tool.name for tool in await srv.mcp.list_tools()}
    await srv._note_ready(_states(makers | {"video"}))  # nothing changed: nothing told
    assert len(seen) == 3


@pytest.mark.asyncio
async def test_a_video_extra_with_one_way_ready_keeps_improve_video():
    states = _states(set())
    states["video.interpolate"] = {}  # smoother works, sharper does not
    await srv._note_ready(states)
    assert "improve_video" not in srv.hidden_tools()


@pytest.mark.asyncio
async def test_no_package_with_workflows_leaves_the_scene_tools_out(monkeypatch):
    monkeypatch.setattr(srv, "_workflows", dict)
    assert await srv._workflow_states() == {}
    assert SCENE_TOOLS <= srv.hidden_tools()


@pytest.mark.asyncio
async def test_an_element_hint_names_plan_scene_only_when_it_is_listed():
    from arthouse import elements as elements_mod
    from arthouse import elements_server

    entry = elements_mod.Entry(id="mira", name="Mira", kind="place")
    assert "plan_scene" in elements_server._cast_next(entry, None)
    await srv._note_ready(_states(set()))
    hint = elements_server._cast_next(entry, None)
    assert "plan_scene" not in hint and "@Mira" in hint


@pytest.mark.asyncio
async def test_comfyui_not_answering_keeps_what_was_known():
    await srv._note_ready(_states(set()))
    await srv._note_ready(None)
    assert SCENE_TOOLS <= srv.hidden_tools()


@pytest.mark.asyncio
async def test_a_tool_left_out_of_the_list_still_answers():
    await srv._note_ready(_states(set()))
    async with Client(srv.mcp) as client:
        result = await client.call_tool("get_scene", {"scene_id": "none"})
        hidden = await client.call_tool("render_scene", {"scene_id": "none"})
    assert "Unknown tool" not in result.content[0].text
    assert "Unknown tool" not in hidden.content[0].text


@pytest.mark.asyncio
async def test_a_listening_client_is_told_when_the_list_changes():
    async with Client(srv.mcp) as client, client.listen(tools_list_changed=True) as sub:
        assert sub.honored.tools_list_changed
        await srv._note_ready(_states(set()))
        event = await asyncio.wait_for(anext(aiter(sub)), 5)
        assert type(event).__name__ == "ToolsListChanged"
        assert "plan_scene" not in {tool.name for tool in (await client.list_tools()).tools}
