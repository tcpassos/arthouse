"""What the model reads of the tools with every message: lean schemas, and no text that
another place it reads before already says."""
import pytest
from mcp import Client

from arthouse import scene_server
from arthouse import server as srv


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
