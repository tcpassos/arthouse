"""arthouse's skills published as MCP resources (`skill://<name>/SKILL.md`)."""
from __future__ import annotations

import importlib.metadata

import pytest
from mcp.server.mcpserver import MCPServer

from arthouse import server, skill_resources
from arthouse.settings import PROJECT_ROOT


@pytest.mark.asyncio
async def test_every_skill_is_published_whole():
    listed = {str(r.uri): r for r in await server.mcp.list_resources()}
    folders = sorted(p.parent.name for p in (PROJECT_ROOT / "skills").glob("*/SKILL.md"))
    assert "generate-image" in folders and "generate-video" in folders
    for name in folders:
        resource = listed[f"skill://{name}/SKILL.md"]
        assert resource.name == name and resource.description
        [content] = await server.mcp.read_resource(resource.uri)
        assert content.mime_type == "text/markdown"
        assert content.content == (PROJECT_ROOT / "skills" / name / "SKILL.md").read_text(
            encoding="utf-8")


def test_without_a_skills_folder_nothing_is_published(tmp_path):
    assert skill_resources.register(MCPServer("t"), tmp_path / "skills") == []


@pytest.mark.asyncio
async def test_a_bad_front_matter_keeps_the_skill(tmp_path):
    (tmp_path / "odd").mkdir()
    (tmp_path / "odd" / "SKILL.md").write_text("---\nname: [\n---\n\nText\n", encoding="utf-8")
    mcp = MCPServer("t")
    assert skill_resources.register(mcp, tmp_path) == ["skill://odd/SKILL.md"]
    [resource] = await mcp.list_resources()
    assert resource.name == "odd"


def test_the_server_tells_its_version():
    assert server.mcp.version == importlib.metadata.version("arthouse")
