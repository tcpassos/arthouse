"""The plugin's manifests, and the search servers it registers next to arthouse.

The plugin ships in two formats: Claude Code's (`.claude-plugin/`, `.mcp.json`), which
the Grok Build terminal also loads, and the Grok Build editor's (`.cursor-plugin/`,
`mcp.json`). Civitai and Hugging Face are each a server in those files plus a skill
folder with an `integration.json`, which the chat image reads to register the same
server with a list of allowed tools. Hugging Face is its hosted server. Civitai is a
build of the official server, in `vendor/`, that the plugin starts with node.
"""
import json
import re
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SERVERS = json.loads((PROJECT_ROOT / ".mcp.json").read_text(encoding="utf-8"))["mcpServers"]
EDITOR_SERVERS = json.loads((PROJECT_ROOT / "mcp.json").read_text(encoding="utf-8"))["mcpServers"]
INTEGRATIONS = sorted(p.parent.name for p in (PROJECT_ROOT / "skills").glob("*/integration.json"))


def test_the_integrations_are_found():
    assert INTEGRATIONS == ["civitai", "huggingface"]


@pytest.mark.parametrize("name", INTEGRATIONS)
def test_an_integration_has_its_server_and_its_skill(name):
    folder = PROJECT_ROOT / "skills" / name
    cfg = json.loads((folder / "integration.json").read_text(encoding="utf-8"))
    server = SERVERS[name]
    assert cfg["tools"] and all(isinstance(t, str) and t for t in cfg["tools"])
    # One variable holds the token for both uses: the plugin's server and the chat image.
    token = f"${{{cfg['token_env']}:-}}"
    if "url" in server:
        assert server["url"].startswith("https://")
        assert server["headers"]["Authorization"] == f"Bearer {token}"
    else:
        assert server["env"]["CIVITAI_API_KEY"] == token
    skill = (folder / "SKILL.md").read_text(encoding="utf-8")
    assert skill.startswith(f"---\nname: {name}\n")
    assert (PROJECT_ROOT / ".agents" / "skills" / name / "SKILL.md").is_file()


@pytest.mark.parametrize("servers, root", [(SERVERS, "CLAUDE_PLUGIN_ROOT"),
                                           (EDITOR_SERVERS, "CURSOR_PLUGIN_ROOT")])
def test_the_civitai_server_is_the_build_in_vendor_and_only_reads(servers, root):
    server = servers["civitai"]
    # `node` and not `npx`: on Windows npx is a .cmd file, which a client cannot start
    # without a shell.
    assert server["command"] == "node"
    (script,) = server["args"]
    assert script.startswith(f"${{{root}}}/")
    built = PROJECT_ROOT / script.removeprefix(f"${{{root}}}/")
    assert built.is_file() and built.stat().st_size > 100_000
    assert (built.parent / "civitai-mcp-server.LICENSE").is_file()
    assert built.name in (built.parent / "README.md").read_text(encoding="utf-8")
    env = server["env"]
    assert env["MCP_TRANSPORT"] == "stdio"
    # With a token the server would otherwise offer tools that post, comment and message.
    assert env["CIVITAI_BROWSE_ONLY"] == "true"
    cfg = json.loads((PROJECT_ROOT / "skills" / "civitai" / "integration.json")
                     .read_text(encoding="utf-8"))
    # The key the person saved on arthouse's key page, in arthouse's data folder. Cursor
    # names no data folder for a plugin, and takes the key as a plugin variable instead.
    claude_env = dict(SERVERS["civitai"]["env"])
    assert claude_env.pop("CIVITAI_API_KEY_FILE") == "${CLAUDE_PLUGIN_DATA}/keys/civitai.key"
    assert EDITOR_SERVERS["civitai"]["env"].keys() == claude_env.keys()
    assert len(cfg["tools"]) == 7


def test_both_plugin_formats_describe_the_same_plugin():
    claude = json.loads((PROJECT_ROOT / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
    editor = json.loads((PROJECT_ROOT / ".cursor-plugin" / "plugin.json").read_text(encoding="utf-8"))
    for field in ("name", "version", "description", "license"):
        assert claude[field] == editor[field], field
    assert SERVERS.keys() == EDITOR_SERVERS.keys()
    for name, server in SERVERS.items():
        other = EDITOR_SERVERS[name]
        assert server.get("url") == other.get("url"), name
        assert server.get("command") == other.get("command"), name
    # Every placeholder in the editor's mcp.json is its plugin root or a declared variable.
    declared = set(editor["variables"]["properties"]) | {"CURSOR_PLUGIN_ROOT"}
    used = set(re.findall(r"\$\{(\w+)", (PROJECT_ROOT / "mcp.json").read_text(encoding="utf-8")))
    assert used <= declared, used - declared
