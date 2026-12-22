"""arthouse's skills as MCP resources, for a client that is not on this machine.

A plugin or a chat beside arthouse reads `skills/<name>/SKILL.md` from the disk. A chat on
another machine only has the MCP connection, so each of those files is also a resource,
`skill://<name>/SKILL.md`: the same text, front matter included.
"""
from __future__ import annotations

import logging
from pathlib import Path

import yaml
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.resources import TextResource

logger = logging.getLogger("arthouse.skills")


def _front_matter(text: str) -> dict:
    """The YAML between the first two `---` lines, or nothing: a skill whose front matter
    does not parse is still published, under its folder's name."""
    parts = text.split("---", 2)
    if len(parts) < 3 or parts[0].strip():
        return {}
    try:
        head = yaml.safe_load(parts[1])
    except yaml.YAMLError:
        return {}
    return head if isinstance(head, dict) else {}


def register(mcp: MCPServer, folder: Path) -> list[str]:
    """Publish every skill in `folder` and return their addresses. An arthouse installed
    without its skills has none to publish."""
    published = []
    for path in sorted(folder.glob("*/SKILL.md")):
        name = path.parent.name
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, ValueError) as exc:
            logger.warning("skill '%s' not published: %s", name, exc)
            continue
        head = _front_matter(text)
        uri = f"skill://{name}/SKILL.md"
        mcp.add_resource(TextResource(
            uri=uri, name=str(head.get("name") or name),
            description=str(head.get("description") or "") or None,
            mime_type="text/markdown", text=text))
        published.append(uri)
    return published
