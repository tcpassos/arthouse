# vendor

Code arthouse ships but did not write.

## civitai-mcp-server.mjs

The Civitai MCP server, as one file that `node` runs (Node 20 or newer). The plugin
starts it for the `civitai` server in `.mcp.json` and `mcp.json`, and the chat image
runs the same file.

- Source: https://github.com/tcpassos/civitai-mcp-server, commit `53badb0` (branch
  `claude/project-thread-ss05gy`, on top of tag `v0.2.0-easel.3`). A fork of https://github.com/civitai/civitai-mcp-server at
  `2f2bd74`, Apache-2.0: see `civitai-mcp-server.LICENSE`.
- What the fork changes:
  - `LOCAL_USER_BROWSING_LEVEL`: on the user's own machine, searches follow the
    browsing level of the account whose key makes the call. The official server only
    does that behind Cloudflare, so a local one always answered with the public level.
  - `search_images` and `get_image` ask for flat generation data. Without it, an image
    looked up by id came back without its prompt.
  - `get_image` lists the checkpoint and LoRAs the image's page shows, by name and
    version id. The official server often answered with the base model only. Needs a
    token.
  - `CIVITAI_BROWSE_ONLY`: only the seven tools that search and read are offered.
  - An empty key, which is what a client passes when no token is set, is no key. The
    server used to stop at startup on it.
  - The server starts when its file is reached through a symbolic link. It used to
    exit at once, with no message.
  - `CIVITAI_API_KEY_FILE` (stdio only): a file holding the key, read on every request
    when `CIVITAI_API_KEY` is unset. arthouse points it at the key the person saved on
    its key page, so a key saved later reaches the searches without a restart.

To build it again, from a checkout of that tag:

```bash
pnpm install --frozen-lockfile && pnpm run build
pnpm dlx esbuild@0.25.0 dist/index.js --bundle --platform=node --format=esm --target=node20 \
  "--banner:js=import{createRequire as __cr}from'node:module';const require=__cr(import.meta.url);" \
  --outfile=civitai-mcp-server.mjs
```
