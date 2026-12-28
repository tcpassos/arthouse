# arthouse

Turn an idea from a chat into an image or a video, through your own ComfyUI.

arthouse is an MCP server plus agent skills. The agent imagines the scene, writes the
prompt and judges the result. arthouse gives it the three things it cannot do alone:
the prompt rules of the model, a render through your workflow, and the image or the
video back to look at. It works with any ComfyUI it can reach, on your own computer or
on a cloud GPU.

| Mark what to change | The area redone |
| --- | --- |
| ![A chat where the sky of a lighthouse picture is outlined with the lasso, inside the conversation](docs/chat-mark.jpg) | ![The same picture with a stormy sky, the cliff and the waves kept](docs/chat-edit.jpg) |

## Examples

Every picture and clip here was rendered with arthouse and its packages, on the
[chat image](https://github.com/tcpassos/arthouse-chat). The screenshots
under "In the chat" are the pages the chat opens, in English.

**Images**

| Anime from Danbooru tags (`anima`) | A picture from a plain description (`krea2`) |
| --- | --- |
| <img src="docs/examples/anima-rain.webp" alt="An anime girl with long silver hair under a clear umbrella, on a neon street at night in the rain" width="385"> | <img src="docs/examples/krea-bird.webp" alt="A round blue cartoon bird with big eyes standing on a dirt path" width="300"> |

**Video**

| The bird above, brought to life (`wan22`, image to video) | A clip that ends where it starts (`wan22`, loop) | A fox in the snow from a prompt alone (`ltx25`, text to video) |
| --- | --- | --- |
| <img src="docs/examples/wan-image-to-video.webp" alt="The blue bird spreads its wings, takes off and flies away" width="200"> | <img src="docs/examples/wan-loop.webp" alt="The blue bird shifts on the path and comes back to the same pose" width="200"> | <img src="docs/examples/ltx-text-to-video.webp" alt="A red fox trotting through a snowy pine forest at sunset" width="270"> |

The clips here are silent previews; `ltx25` makes its video with sound.

**Views of a place (`angles`)**

| The place's picture | From the left | From above, farther back |
| --- | --- | --- |
| <img src="docs/examples/angles-main.webp" alt="A cozy café with a long wooden counter, hanging plants and tall windows" width="260"> | <img src="docs/examples/angles-left.webp" alt="The same café seen from the left, along the counter toward the windows" width="260"> | <img src="docs/examples/angles-above.webp" alt="The same café seen from above and farther back" width="260"> |

**A scene (`plan_scene`)**

A character and a place made once in the chat and reused, then two blocks of a scene
rendered with `wan22` and joined. The blocks use the place with free framing, so the room
may change:

<img src="docs/examples/scene-lia-cafe.webp" alt="A red-haired girl walks into a café, stops and talks" width="384">

**In the chat**

Draw, and the model follows (`sketch`):

![A rough drawing of two mountains, a sun and a house, and the watercolor landscape rendered from it](docs/sketch.jpg)

A video player with frame by frame and slow motion (`play_video`):

<img src="docs/examples/chat-player.jpg" alt="A clip of Lia walking into the café in the player, with frame and speed controls" width="760">

Pictures side by side or with a slider (`compare_images`), here the café's main picture and its view from the left:

<img src="docs/examples/chat-compare.jpg" alt="The café's main picture and its view from the left, side by side" width="760">

The characters and places of your scenes (`elements_studio`):

<img src="docs/examples/chat-elements.jpg" alt="The Elements page with a café's description, its picture and the button to add a view" width="760">

A scene's blocks on a timeline (`plan_scene`):

<img src="docs/examples/chat-timeline.jpg" alt="The scene editor with who is in the block, where, what happens, and two blocks on a timeline" width="760">

Ask what the model read, and the chat shows the exact prompt of a render (`get_generation`).
The timeline shows it too: the prompt and settings of the block on its monitor.
So do the gallery, the comparison and the player, with a Settings tab: the model,
LoRAs, sampler, steps, CFG, seed and size ComfyUI actually ran with.

The drawing and masking pages come from [mcp-canvas](https://github.com/tcpassos/mcp-canvas),
the pose editor from [mcp-pose](https://github.com/tcpassos/mcp-pose),
the player and the comparison from [mcp-media](https://github.com/tcpassos/mcp-media).

## Status

Version 0.27.0, still young. Images (Anima, Krea 2), video (Wan 2.2, LTX 2.5 and
MiniMax H3 with sound), video finishing, character voices and views of a place (`angles`)
render against a real ComfyUI on Runpod pods; all but video finishing also ran on a
computer with an 8 GB card. On the pods, a local LLM in the chat image has driven images
and video from plain requests, including installing a missing model package from the chat. Scenes of several clips
keep characters and places by their picture, and their sound through the montage. With
more than one image or video model installed, the chat chooses between them by rules
the server gives it. Each guide was corrected from those renders, but only a limited set
of prompts has been tried.

## Quick start

You need [uv](https://docs.astral.sh/uv/) (it brings Python 3.12+) and a running
ComfyUI ([which one](#a-comfyui-to-render-on)). The Civitai search server of the plugin
also needs [Node](https://nodejs.org/) 20 or newer.

arthouse is a plugin: the MCP server, its skills, and the Danbooru, Civitai and Hugging
Face servers it registers. With ComfyUI on the same computer at its default port
(`http://127.0.0.1:8188`) nothing needs setting. For a ComfyUI elsewhere, set
`ARTHOUSE_COMFYUI_URL`, and `ARTHOUSE_COMFYUI_AUTH` when it asks for a credential, in the
environment the agent starts from (all the variables are under
[Configuration](#configuration)).

**Claude Code**

```
/plugin marketplace add tcpassos/arthouse
/plugin install arthouse@arthouse
```

Or load a clone directly: `claude --plugin-dir .`

**Grok Build**

```
grok plugin install tcpassos/arthouse --trust
grok plugin enable arthouse
```

Start a new Grok session, then check that the `arthouse` server is connected with
`grok mcp doctor arthouse`. If it fails to start, register the server from a clone
instead: `grok mcp add arthouse -- uv run --frozen --project /path/to/arthouse python -m arthouse.server`.
Grok's editor reads `.cursor-plugin/` and `mcp.json`
instead; there the two tokens are plugin variables (Plugins > Configure).

**Cursor**: add this repository as a plugin marketplace (`.cursor-plugin/`).

**Codex, Gemini CLI and other agents**: clone the repository (the MCP server runs from
it), install the skills, and register the server. For Codex:

```bash
git clone https://github.com/tcpassos/arthouse
npx skills add tcpassos/arthouse --skill generate-image generate-video setup-environment -g -y -a codex
codex mcp add arthouse --env ARTHOUSE_COMFYUI_AUTH="Bearer <token>" -- uv run --frozen --project /path/to/arthouse python -m arthouse.server
codex mcp add danbooru -- uvx --from https://github.com/tcpassos/mcp-danbooru/archive/refs/tags/v0.7.0.tar.gz mcp-danbooru
```

Codex passes only a few environment variables to MCP servers, so give arthouse's with
`--env` (repeat it for `ARTHOUSE_COMFYUI_URL` and others). Name another agent with `-a`
(for example `-a gemini-cli`), and register the servers in its MCP settings:

```json
{
  "mcpServers": {
    "arthouse": { "command": "uv", "args": ["run", "--frozen", "--project", "/path/to/arthouse", "python", "-m", "arthouse.server"] },
    "danbooru": { "command": "uvx", "args": ["--from", "https://github.com/tcpassos/mcp-danbooru/archive/refs/tags/v0.7.0.tar.gz", "mcp-danbooru"] }
  }
}
```

The `civitai` and `huggingface` skills need their own servers; to add them, register them
as `.mcp.json` does and install those two skills too.

### A ComfyUI to render on

Any ComfyUI arthouse can reach will do: one on your own computer, or one on a remote
machine. For a cloud GPU these are ready to use, and none is required:
[`tcpassos/comfyui-cloud`](https://github.com/tcpassos/comfyui-docker) is ComfyUI for a
pod that installs a list of models and custom nodes on boot, and its
chat image, [`tcpassos/comfyui-cloud-chat`](https://github.com/tcpassos/arthouse-chat), adds Open WebUI,
a local LLM and arthouse. [comfyforge.app](https://comfyforge.app) builds that list,
and can start from the packages in `models/index.json`. The
[comfyforge plugin](https://github.com/tcpassos/comfyforge-plugin) lets an agent bring
up such a pod and hand its address to arthouse. The chat image with `CHAT=off` is also
ComfyUI and arthouse ready on a pod, without the chat: your own MCP client reaches its
`/mcp` with a token (see [Serving over HTTP](#serving-over-http)). For the same chat on
your own computer, [arthouse-chat](https://github.com/tcpassos/arthouse-chat/tree/main/lite)
has a Docker Compose with the chat, for an LLM you choose. It can also run arthouse, for your
own ComfyUI, or use the arthouse of such a pod.

## Supported models

| Package | Model | What the chat can do | Status | Min. VRAM |
|---|---|---|---|---|
| `anima` | Anima | Generate anime-style images from Danbooru tags, with LoRAs | tested | 8 GB |
| `krea2` | Krea 2 | Generate photos, illustrations and designs from a plain description, with text in the image and style LoRAs | tested | 16 GB (8 GB with `krea2_turbo_nvfp4.safetensors`, measured on an RTX 3070) |
| `wan22` | Wan 2.2 | Video from an image, in clips of up to 5 seconds that can be continued clip by clip | tested | 8 GB, with 32 GB of RAM (5 s at 480 on an RTX 3070: under 5 min in the fast rhythm, about 17 in the natural one) |
| `ltx25` | LTX 2.5 | Video with sound (speech, music, effects) from an image or a prompt, up to 10 seconds a call; between two images, through an image at a moment inside the clip, in a loop, or continued | tested | 8 GB, with 32 GB of RAM (5 s in about 2 min on an RTX 3070; it uses up to 24 GB when it can) |
| `h3` | MiniMax H3 | Video with stereo sound (speech, music, effects) from an image or a prompt, 5 to 15 seconds a call; between two images, through an image at a moment inside the clip, in a loop, or continued. Its licence excludes the EU, the UK, South Korea and the US: read it first (in `model.yaml`) | tested | 8 GB, with 32 GB of RAM (5 s at the draft size in under 4 min on an RTX 3070) |
| `h3_ref` | MiniMax H3 from references | Video with stereo sound made from the pictures of up to 3 elements (characters, a place, objects) named in the prompt, with no start image, 5 to 10 seconds a call. It shares all but one of its files with `h3`, and its licence | tested | 8 GB, with 32 GB of RAM (5 s at the draft size in under 3 min on an RTX 3070) |

### Extras

Extras are tools that work on what the models make, or on a file the person brings, or
make what goes with it (a voice). They are never a model to choose: the chat lists them apart in
`get_guide`, and comfyforge.app offers each one beside the models of its kind
(`works_on` in `model.yaml`).

| Package | Extra | Works on | What the chat can do | Status | Min. VRAM |
|---|---|---|---|---|---|
| `video` | Video finishing | video | Make a clip smoother or larger, cut it, or join two, made here or uploaded | tested | 12 GB (ComfyUI peaked near 11 GB on a 48 GB card) |
| `voice` | Character voices | video | Make a voice from a description, then say any line in that same voice. `h3` makes the clip around the line (`speech`), so a character sounds the same in every video, and the scene editor does both from the words written in a block | tested | 8 GB, with 32 GB of RAM (about 6 s a line on an RTX 3070) |
| `angles` | New angles of a place | images | See the place in a picture from another side, from above or below, nearer or farther, or one part of it up close | tested | 8 GB, with 32 GB of RAM (30 to 38 s an image on an RTX 3070) |

### What each package can do

A checklist of features against packages, to see at a glance what is there and what is
missing. A dash is a gap: something the package could have and does not yet. An empty
cell is a feature that does not apply to that package. It is kept by hand: when a
package gains an operation, a control or a param, update the table.

**Images**

| Feature | `anima` | `krea2` |
|---|---|---|
| Text to image | ✓ | ✓ |
| Inpaint (mask) | ✓ | ✓ |
| Redraw | ✓ | ✓ |
| Edit by instruction | ✓ | ✓ |
| Expand (outpaint) | ✓ | ✓ |
| Cut out the subject (transparent background) | ✓ | ✓ |
| Upscale | ✓ | ✓ |
| Control by lines | ✓ | ✓ |
| From a drawing (`sketch`, through the lines control) | ✓ | ✓ |
| Control by depth | ✓ | ✓ |
| Control by pose | ✓ | ✓ |
| Two controls in one render | ✓ | — |
| Character from a reference | ✓ | ✓ |
| Style from a reference | ✓ | ✓ |
| LoRAs | ✓ | ✓ |
| Another version of the model (`use_file`) | ✓ | ✓ |
| A place kept by its picture in a scene's frames (`krea2`: with a character in the frame) | ✓ | ✓ |
| A character's own model file (`elements`) | ✓ | ✓ |
| A style kept as a recipe: model file, LoRAs, values and negative of an image (`elements`) | ✓ | ✓ |
| Text inside the image | — | ✓ |
| Negative prompt | ✓ | — |
| Several variations in one call | — | — |
| Redo faces automatically | — | — |
| A prompt for each region | — | — |

**Video**

| Feature | `wan22` | `ltx25` | `h3` | `h3_ref` | `video` (extra) |
|---|---|---|---|---|---|
| Text to video | — | ✓ | ✓ | | |
| Image to video | ✓ | ✓ | ✓ | | |
| Between two images | ✓ | ✓ | ✓ | | |
| Through an image at a moment inside the clip | — | ✓ | ✓ | | |
| Loop | ✓ | ✓ | ✓ | | |
| Extend | ✓ | ✓ | ✓ | | |
| From the elements' pictures, with no start image (`@Name`) | — | — | — | ✓ | |
| Extend without drift (SVI) | ✓ | — | — | | |
| Sound | — | ✓ | ✓ | ✓ | |
| In the scene timeline (`plan_scene`), with the sound kept through cuts and joins | ✓ | ✓ | ✓ | | |
| Natural pace, about 3 times as long (not in loop or between two images) | ✓ | — | — | | |
| Negative prompt (off by default: needs `nag` or a checkpoint that is not distilled) | ✓ | — | — | | |
| LoRAs | ✓ | ✓ | ✓ | — | |
| Another version of the model, GGUF included (`use_file`) | ✓ | ✓ | ✓ | ✓ | |
| A checkpoint that is not distilled (`speed_lora` set for it) | ✓ | ✓ | ✓ (not rendered yet) | ✓ (not rendered yet) | |
| Single-file checkpoint | ✓ | — | — | | |
| Interpolate frames | | | | | ✓ |
| Upscale | | | | | ✓ |
| Trim | | | | | ✓ |
| Join | | | | | ✓ |
| Keeps the sound when upscaling or smoothing | | | | | ✓ |

**Extras for images**

| Feature | `angles` (extra) |
|---|---|
| The same place from another side (left, right, the far corner) | ✓ |
| From above or below, nearer or farther | ✓ |
| One part of the place up close | ✓ |
| From any picture of a place (the Elements page uses its main picture) | ✓ |

[Image capabilities arthouse does not have yet](docs/capability-gaps.md) says what could
fill the image gaps.

## Tools

| Tool | Purpose |
|---|---|
| `get_guide` | Start here: the model's prompt guide, sizes and params |
| `render` | Render one image; returns the file path, the seed and a preview. `@Name` in the prompt brings a character kept in the elements (its words, picture, LoRAs and model file), and a new character can be offered for keeping. With `control`, the new image follows an earlier one (its outlines, its pose, its character or its style, for a package that declares `controls`) |
| `run_workflow` | Run one of the workflows `get_guide` lists (a clip from an image, continuing a clip, cutting, joining, smoothing, enlarging, or another view of a place from its picture), with the inputs in one object; an image or a video goes in by its `generation_id`. A video comes back as a file, with a contact sheet to look at; an audio (FLAC, MP3 or Opus), as a file with its length. It runs as asked, with no confirmation; after a draft, the result carries the package's larger size and about how long it takes, for the assistant to offer |
| `plan_scene` | Lay out a video of several clips as blocks on a track and open the scene editor in the chat, where the user reorders, cuts, retimes, swaps pictures and generates. Blocks name the elements in them; their start pictures are drawn from those. A character with a voice says a line in a block (`h3`, with the `voice` package): the line is made first and the clip around it |
| `get_scene` | Read a scene as it is now, including what the user changed in the editor |
| `scene_update` | Change a scene or act on it (blocks, pace, quality, joining) |
| `render_scene` | Generate the blocks that have no video yet or changed, block by block, in the background |
| `scene_keyframe` | Make the start picture of scene blocks from the elements they name (`@Name`, `@Name:variant`): their words, picture, LoRAs and model file |
| `show_scene` | Show the scene editor again at the end of the chat, when the chat changed the scene while the user worked in it |
| `improve_video` | Make a finished video sharper (larger) or smoother (more frames a second) without generating it again. With no choice it returns numbered options with their size and time. Anime videos are enlarged with 2x-AnimeSharpV4, others with SeedVR2 |
| `elements` | Keep the user's characters, places, things and styles, with fixed traits, looks, pictures (and views of a place), LoRAs, a model file and a voice (`voice.speak` takes `@Name`), to use in any scene by name. A style can be a recipe: `recipe_from` copies the model file, LoRAs, steps, cfg and negative of an image that came out well, and `@Name` in a render uses them again |
| `elements_studio` | Open the Elements page in the chat, where the user makes and edits elements by hand: words, looks, pictures, views of a place, portraits and tries in a scene, and a character's voice: made from choices or words, or a recording, with a line to test it |
| `get_generation` | Collect a slow render, or reopen an earlier generation with its prompt and scene. `model_read` is the text the model actually read (the prompt or the instruction, and the negative only when it counted); the picture view, gallery, comparison and player show it on request |
| `check_environment` | Verify the package loads, ComfyUI answers and the workflow's nodes are installed; also reports what a machine needs to run the model. With `wait_seconds`, waits for a running install and for ComfyUI |
| `connect` | Point arthouse at another ComfyUI, effective immediately and remembered across restarts |
| `edit` | Change an earlier image with the model that made it, or with another one (`package`, and a prompt written for it): `inpaint` (repaint an area the user marked, or a part named in `area` that arthouse finds itself: SAM 3 for any part, and optional YOLO detectors for faces and nudity), `redraw` (the whole image again, starting from it), `upscale` (larger; with the package's upscale model, such as AnimeSharp for Anima and NomosUni for Krea 2, the picture stays as it was), `expand` (wider or taller, with the new area painted), `cutout` (the subject on a transparent background), or `instruct` (change what a written instruction says, where the package declares how). A package lists the ones it has under `operations` |
| `play_video` | Show a finished video or audio in the chat with a player (play, frame by frame, 0.25× and 0.5×, loop). The page is [mcp-media](https://github.com/tcpassos/mcp-media). Needs a chat program that shows MCP Apps and arthouse served over HTTP with a public address (`ARTHOUSE_PUBLIC_URL`), which the browser loads the video from; a short audio also plays without one, sent in the result itself. `run_workflow` and `get_generation` send the assistant here only when the chat says it shows MCP Apps |
| `compare_images` | Show two to four finished images side by side in the chat, numbered, with one zoom for all of them (slider, side by side, swap, grid), so the user sees what a change did, for example an upscale or an edit beside its original (variations and versions to choose from go to `show_images`). The page is [mcp-media](https://github.com/tcpassos/mcp-media). Needs a chat program that shows MCP Apps; without it, numbered links or paths. Served over HTTP with a public address, the browser loads the images from there; otherwise (over stdio, on the user's computer) the whole images go in the tool result, which every chat program hands the page, up to about 6 MB per result (the rest show reduced) |
| `show_images` | Show finished images in the chat: one large with zoom, or up to 24 as a numbered grid where the user opens any of them large (to put some side by side, `compare_images`): variations, versions to choose from (`render` with `count`), a series. Same page and requirements as `compare_images`. Every finished image the user has not seen is shown on this page or, for an edit, on that of `compare_images`: the result of the tool that made it says so. In a chat without pages it goes in the reply, by its link or path |
| `make_board` | Lay out 2 to 24 finished images in one numbered picture (rows of up to four by default, optional captions), for a series of scenes the person wants as a single image. Made with Pillow on arthouse's side, no ComfyUI. The board is a new generation; it cannot be edited or followed with `control` |
| `mark_area` | Show an earlier image in the chat with a brush, for the user to paint the area `inpaint` changes; `get_generation` then tells the assistant where it is (`marked_area`). Once an edit used the area, the next call opens an empty sheet. The page is [mcp-canvas](https://github.com/tcpassos/mcp-canvas). Needs a chat program that shows MCP Apps (Open WebUI does); `canvas_image` and `save_mask` are that page's own tools, hidden from the assistant |
| `import_image` | Bring in an image arthouse did not make, so `edit` can change it and `render` can follow it: a picture attached in the chat (Open WebUI set up to share it, as the chat image is), a file on the user's computer by its path (over stdio only, from their Pictures, Documents, Downloads and Desktop folders, the project folder and `ARTHOUSE_IMPORT_DIRS`), or an image that is online by its link (public https addresses only). It is stored without its metadata, at a size the model works at (about 1 megapixel on a ComfyUI with only video models, for a video workflow to start from) |
| `import_audio` | Bring in a recording of someone speaking (3 to 30 seconds, with the words it says), attached in the chat or a file on the user's computer, as `import_image` does: to be a character's voice, or a ready line for a video. In the tool list only while a workflow that takes one is ready |
| `ask_for_image` | A page in the chat where the user chooses, pastes or drops a picture of their own, for when `import_image` cannot reach it. Stored like an import |
| `sketch` | Show a blank sheet in the chat with a pen, for the user to draw what the next image should follow (a pose, a layout). `render` then follows the drawing through `control`. Same page and same requirement as `mark_area`; `save_sketch` is the page's own tool |
| `edit_pose` | Open a 3D mannequin in the chat for the user to pose: standing, in a saved pose, or as the people of an earlier image already stand (up to two), read by ComfyUI with SAM 3D Body (the `poses` add-on). `edit` with `instruct` then puts the person of that image in the new pose, where the model declares how (Anima), and `render` follows the pose in a new image through `control`. A change of pose may also change small details of very elaborate clothes. The page is [mcp-pose](https://github.com/tcpassos/mcp-pose), with the same requirement as `mark_area`; `pose_image` and `save_pose` are the page's own tools |
| `list_library` | List the files ComfyUI can load for one library kind (models, LoRAs) |
| `list_generations` | List earlier renders, newest first, to find one by id |
| `install_file` | Download a `.safetensors` file by link (huggingface.co, civitai.com, civitai.red) into ComfyUI's folder for a library kind. A model file must have the default model's weight layout, or it is refused. A Civitai version with several files is answered with the list, saying which suit. A large file goes on in the background, and `use` switches to it once it is there. Only when arthouse shares ComfyUI's disk (`ARTHOUSE_COMFYUI_MODELS_DIR`) |
| `install_package` | Install a package ComfyUI lacks: the model files and custom nodes of the package's own list. Describes first (size, room on the disk, each repository) and runs in the background once called with `confirm`; `check_environment` shows it under `installing` and, with `wait_seconds`, waits for it, so the chat goes on with the request when it ends. Same shared disk as `install_file`. Where arthouse has the models folder but not `custom_nodes`, it installs the files and names the custom nodes ComfyUI lacks |
| `install_node` | Install a custom node from its repository (https, with an optional `ref` and `subdir`) in the `custom_nodes` folder beside ComfyUI's `models`, with its requirements, and restart ComfyUI when it is idle. Describes first, runs with `confirm`. Never replaces a node |
| `use_file` | Make an installed file (such as another version of the image model) the one every later render uses; with no name, back to the package default. Stored in the data directory (or `ARTHOUSE_MODEL_STATE_DIR`) |
| `remove_file` | Delete a model file from ComfyUI's disk, such as a package's own model after another took its place. Describes first (size, where it can be had again, who uses it), deletes with `confirm`. Never a file in use, nor one a package needs. Where the machine is set up from a config.json, the file is noted in `.replaced.json` in the models folder, and the comfyui-cloud image does not download it again while its replacement is there. Same shared disk as `install_file` |

The assistant reads every tool it is given with every message, so the list leaves out
what cannot work yet: `plan_scene`, `scene_update`, `scene_keyframe` and `render_scene`
while no package that makes scenes is ready on ComfyUI, and `improve_video` while the
`video` extra is not. What is ready is looked at in the background (the list never
waits for ComfyUI), every tool shows while it is not known, and a client listening on
`subscriptions/listen` (MCP 2026-07-28) is told when the list changes, for example
when an install ends. A client on an earlier protocol version sees the new tools the
next time it asks for the list (Open WebUI asks with every message). A tool left out
is still answered when called.

## Configuration

All through environment variables.

| Variable | Default | Meaning |
|---|---|---|
| `ARTHOUSE_COMFYUI_URL` | `http://127.0.0.1:8188` | Where ComfyUI answers by default. The `connect` tool overrides it at runtime |
| `ARTHOUSE_COMFYUI_AUTH` | empty | Value of the `Authorization` header, e.g. `Bearer <token>`. For a ComfyUI exposed on the internet |
| `ARTHOUSE_MODELS_DIR` | `<repo>/models` | Where model packages live |
| `ARTHOUSE_DATA_DIR` | see meaning | Where images and generation records are written. Unset (or left as an unreplaced `${...}`, as Cursor does with `${CLAUDE_PLUGIN_DATA}`): `<repo>/data` when that folder exists, otherwise the user's own folder (`%LOCALAPPDATA%\arthouse` on Windows, `~/Library/Application Support/arthouse` on macOS, `~/.local/share/arthouse` elsewhere) |
| `ARTHOUSE_RENDER_WAIT` | `100` | Seconds one tool call waits before returning a "running" generation or says an install is still going |
| `ARTHOUSE_TRANSPORT` | `stdio` | `stdio`, or `http` to serve streamable HTTP for a client on another machine |
| `ARTHOUSE_HTTP_HOST` | `127.0.0.1` | Address the HTTP server binds to. Anything but loopback requires a token |
| `ARTHOUSE_HTTP_PORT` | `8765` | Port of the HTTP server; the endpoint is `/mcp` |
| `ARTHOUSE_HTTP_TOKEN` | empty | Bearer token every HTTP request must carry, at least 24 characters. A client that sends its own `Authorization` (Open WebUI forwarding the user's session) sends it as `X-Arthouse-Token: <token>` instead |
| `ARTHOUSE_HTTP_TOKEN_FILE` | empty | A file with that token, in place of the variable (a Docker secret, or one that a program beside arthouse makes). arthouse does not start with both set, nor while the file is missing or empty |
| `ARTHOUSE_OPENWEBUI_URL` | empty | Open WebUI's address as arthouse reaches it (`http://127.0.0.1:3000` in the chat image). With it, `import_image(attachment=...)` reads a picture attached in the chat a request comes from: Open WebUI must send the user's session (`auth_type: session`) and the headers `X-Arthouse-Chat-Id: {{CHAT_ID}}` and `X-Arthouse-User-Message-Id: {{USER_MESSAGE_ID}}` |
| `ARTHOUSE_IMPORT_DIRS` | empty | More folders `import_image(path=...)` may read files from, separated by `:` (`;` on Windows). Over stdio only |
| `ARTHOUSE_PUBLIC_URL` | empty | Address the HTTP server is reached at from outside. When set, results carry a signed `image_url`. Requests that name it (`Host`, `Origin`) pass the MCP SDK's DNS rebinding check when arthouse is bound to loopback behind a proxy |
| `ARTHOUSE_SIGNING_KEY` | empty | Secret the image URLs are signed with. Unset, the token signs them. Set it to the old token to change the token without breaking the links already handed out |
| `ARTHOUSE_COMFYUI_MODELS_DIR` | empty | ComfyUI's `models` folder, when arthouse runs on the same disk (e.g. `/workspace/models`). Turns on `install_file`, `install_package` and `install_node`, and lets arthouse identify the files there on Civitai by their hash. Unset, and with ComfyUI at a local address, arthouse asks that ComfyUI where its folders are (`/internal/folder_paths`) and uses them when the files it lists are on this disk; otherwise installing is not available. When set, it is checked against the files ComfyUI lists: a folder that has none of them is not used, and `check_environment` says so |
| `ARTHOUSE_PAGES` | empty | `on` or `off` forces arthouse's pages (comparison, gallery, player, canvas, scene editor) for every client of this process; `on` also trusts that they appear, so results leave out the way in words. Empty: pages when the client says it shows them (MCP Apps); until a page of that kind has run on the connection, each result also says what to do in words if no page appears |
| `ARTHOUSE_COMFYUI_OUTPUT_DIR` | empty | ComfyUI's `output` folder, when arthouse runs on the same disk (e.g. `/workspace/output`). The image ComfyUI saved there gets the same Civitai metadata as arthouse's copy, and so does a video. Unset, and with ComfyUI at a local address, arthouse uses the folder ComfyUI's command line names, or `output` beside its `models`. Either way a file there is only rewritten when it is the same file arthouse received |
| `ARTHOUSE_SCRATCH_DIR` | empty | A folder on a local disk for downloads into an object store (a Runpod Global volume): each file is put together there and copied over in one pass, so it needs room for the largest file. Unset, a download is written beside its destination. The chat image sets it when its models are on a Global volume |
| `ARTHOUSE_MODEL_STATE_DIR` | empty | A folder that lives as long as the models, for what was chosen for them (the file in use, its values, where files came from). Unset, the data directory. The chat image sets it, in the models folder, when the models are on a Global volume: the next pod then starts with the same model. What the data directory had is copied there once |
| `ARTHOUSE_INSTALL_MAX_MB` | `8192` | Largest file `install_file` downloads, where the package sets no limit of its own for the kind |
| `ARTHOUSE_DIRECTION` | empty | Experimental art direction to turn on, by name and separated by commas (e.g. `light`), to try it before it is on for everyone. See [docs/adding-art-direction.md](docs/adding-art-direction.md) |
| `ARTHOUSE_PACKAGES` | empty | Packages whose missing model files the HTTP server downloads when it starts, one after another, such as `anima,wan22`; `krea2:turbo_nvfp4` picks a variant. Naming one is your agreement to its files and their size. It needs `ARTHOUSE_COMFYUI_MODELS_DIR`, waits for ComfyUI to answer, never installs a custom node, and `check_environment` shows how it goes under `installing`. A file you delete comes back at the next start while its package is named. `anima+model=mine.safetensors` uses a file ComfyUI has in place of the package's model, `anima+model=mine.safetensors@https://...` downloads it first (Civitai or Hugging Face); the package's own is then not downloaded. Wan 2.2 takes `+model_high=` and `+model_low=`, or `+checkpoint=`. In a file name, encode a comma, space, `+` or `%` (`%2C`, `%20`, `%2B`, `%25`) |
| `ARTHOUSE_COMFYUI_RESTART` | empty | Command that restarts ComfyUI, run after a custom node is installed and ComfyUI is idle. Unset, arthouse asks ComfyUI-Manager when ComfyUI has it, and otherwise tells the person to restart ComfyUI |
| `HF_TOKEN`, `CIVITAI_TOKEN` | empty | Keys `install_file` and `install_package` send to huggingface.co and to civitai.com or civitai.red (gated or login-only files), and the plugin gives to their MCP servers. When set they win over a key saved on the key page (see [Your Civitai and Hugging Face keys](#your-civitai-and-hugging-face-keys)). Never taken from chat |

### Your Civitai and Hugging Face keys

Some downloads need your key: a gated Hugging Face repository, a Civitai file that
needs a login, and Civitai searches that should show what your account sees. arthouse
asks for the key the first time one is needed, never in the chat:

1. It opens a small page on your computer (`http://127.0.0.1:<port>/...`, a one-time
   address that closes after you save, or after 10 minutes). Where the app can open a
   link for you (MCP URL-mode elicitation: Claude Code, Open WebUI), the app shows it;
   elsewhere the agent shows you the link.
2. You paste the key there. arthouse checks it with the site, saves it in its data
   folder (`keys/civitai.key`, `keys/huggingface.key`) and the download goes on.

To change or remove a key later, ask the agent (tool `manage_keys`).
`check_environment` reports under `keys` whether each key is set and where from.

`CIVITAI_TOKEN` and `HF_TOKEN` in arthouse's environment still work and win over a
saved key: that is how a pod gets them (Runpod secrets), and in Cursor you set them as
the plugin's variables (Plugins > Configure). On a pod there is no key page, since your
browser cannot reach it: the agent names the secret to set instead.

### Where your files are

`check_environment` reports under `storage` where the models and arthouse's own data
(images, records, scenes, elements, keys) are kept: for each, the kind of place (a
volume, the machine's own disk, a Runpod Global volume, this computer), how full it is
where the disk says so, and what happens to it when the machine stops or is deleted. The chat answers "where
are my files?" from it.

arthouse also keeps a list of what the chat installed, `installed.json` in the data
folder: each package `install_package` started and each file `install_file`
downloaded, with its link. When the models folder is a new one (a new volume, a Global
volume Runpod deleted; arthouse tells by a hidden `.arthouse-models-id` file in it),
`storage` lists for three days what is missing, so the chat can offer to install it
again.

In the chat image on Runpod, the models can go on a Global volume and the data on a
small Network volume (see
[the chat image](https://github.com/tcpassos/arthouse-chat)). Downloads land on the
pod's container disk before they are copied to the Global volume, and the image keeps a
copy of the models on that disk, because ComfyUI reads weights from a Global volume
several times slower. Give such a pod a container disk of its models plus the largest
one plus about 35 GB ([comfyforge.app](https://comfyforge.app) works it out).

### Remote ComfyUI

A ComfyUI reachable from the internet (a cloud pod behind a proxy URL) lets anyone
with the address queue workflows and run custom-node code on that machine. Put it
behind a proxy that checks a credential, and give arthouse the same credential in
`ARTHOUSE_COMFYUI_AUTH`. The `tcpassos/comfyui-cloud` image does this by default: its
port asks for `Authorization: Bearer <token>`, where the token is the pod's
`COMFYUI_TOKEN`, or one the machine generates and keeps in `/workspace/.comfyui-token`
(on Runpod, best set from a secret: `{{ RUNPOD_SECRET_comfyui_token }}`). Keep it in your environment, not in chat or in a committed file.
arthouse sends the credential only over HTTPS, or over plain HTTP to this machine.

arthouse waits for renders by polling with short requests, so proxies that cut long
connections (such as a 100-second limit) do not interrupt it.

### Serving over HTTP

By default the MCP client starts arthouse and talks to it over stdio. To run arthouse on
another machine, such as a cloud pod next to ComfyUI, serve it over streamable HTTP:

```bash
export ARTHOUSE_TRANSPORT=http ARTHOUSE_HTTP_HOST=0.0.0.0 ARTHOUSE_HTTP_PORT=8765
export ARTHOUSE_HTTP_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
export ARTHOUSE_COMFYUI_URL=http://127.0.0.1:8188 ARTHOUSE_DATA_DIR=/workspace/arthouse-data
uv run --frozen --project /path/to/arthouse python -m arthouse.server
```

The client connects to `http://<host>:8765/mcp` and sends `Authorization: Bearer <token>`.
Anyone who reaches the endpoint can queue renders, so arthouse refuses to bind to a
non-loopback address without a token. With arthouse on the same machine as ComfyUI,
ComfyUI's own port need not be exposed at all. The alternative to a token is binding to
`127.0.0.1` and reaching the server through an SSH tunnel.

A client on another machine has no `skills/` folder to read, so each skill is also an MCP
resource with the same text, `skill://<name>/SKILL.md` (for example
`skill://generate-image/SKILL.md`).

From 0.25.0 on, each release is also a Docker image, `tcpassos/arthouse:<version>` (built from the
repository's `Dockerfile`), that serves over HTTP, for a ComfyUI that runs outside the
container. The [arthouse-chat Compose](https://github.com/tcpassos/arthouse-chat/tree/main/lite)
runs it together with a chat. On its own, on the same computer:

```bash
docker run -d --name arthouse -p 127.0.0.1:8765:8765 -v arthouse-data:/data \
  --add-host host.docker.internal:host-gateway \
  -e ARTHOUSE_HTTP_TOKEN -e ARTHOUSE_PUBLIC_URL=http://localhost:8765 \
  -e ARTHOUSE_COMFYUI_URL=http://host.docker.internal:8188 \
  -v /path/to/ComfyUI/models:/comfyui/models -e ARTHOUSE_COMFYUI_MODELS_DIR=/comfyui/models \
  tcpassos/arthouse:0.26.0
```

The last volume and variable are optional: without them arthouse renders, and does not
install models or read their files. With them, `-e ARTHOUSE_PACKAGES=anima` has the model
files of a package downloaded at start. Custom nodes are added in ComfyUI itself. On Linux,
ComfyUI has to listen on an address the container reaches (`--listen`), and the
container's user (id 1000) needs to write in the models folder.

Behind a plain-HTTP port the token travels in clear; put the endpoint behind HTTPS
(the Runpod proxy URL is HTTPS) or a tunnel.

With `ARTHOUSE_PUBLIC_URL` set (for example `https://<pod-id>-8765.proxy.runpod.net`),
`render`, `get_generation` and `list_generations` also return an `image_url` that serves
the full image from `/images/<file>`. A browser cannot send the bearer header, so each
URL carries its own signature, `?sig=`, an HMAC of the file name under a key derived
from the token (or from `ARTHOUSE_SIGNING_KEY`, when set). It reveals nothing about the
token. Changing the key revokes every URL handed out before, so a server that changes
its token and keeps its links sets `ARTHOUSE_SIGNING_KEY` to the old one. A URL does not
expire on its own.

Bound to `127.0.0.1` behind a reverse proxy (the chat image's nginx), arthouse accepts
the proxy's address only when it is `ARTHOUSE_PUBLIC_URL`: the MCP SDK refuses any other
`Host` (421) or browser `Origin` (403). The proxy must pass the `Host` the client sent,
port included (nginx: `proxy_set_header Host $http_host`).

The token gives full use of the pod: whoever holds it can install custom nodes, whose
code runs on the machine. Treat it like the pod's own password.

The server keeps one ComfyUI address, one model and one data directory for everyone
connected: `connect` from one client changes it for all. Serve one user per process.

### Progress while a render runs

arthouse follows each render on ComfyUI's websocket (`/ws`, the same address and
`Authorization` header as the rest). While `render`, `run_workflow`, `edit` or
`get_generation` waits, it sends MCP progress notifications with one short line:
"Waiting in ComfyUI's queue", "Loading the model", "Step 12 of 20", "Pass 2 of 2, step
3 of 4", "Decoding". A step count goes out at most every 3 s. Whether the line shows
depends on the client; the comfyui-cloud-chat image patches Open WebUI to show it under
the reply. A "running" result carries the same line in `progress`. When the websocket
cannot be opened, renders work as before, without progress.

A render longer than one call is followed to its end: `next` in each "running" result
asks for `get_generation` again for as long as ComfyUI has the job. It says to stop, and
why, only when ComfyUI does not answer, has reported nothing new for 15 minutes while
running it, or has not finished 2 hours after the job was sent.

## How it fits together

| Part | Where | What it holds |
|---|---|---|
| Skill | `skills/generate-image/` | The working loop: when to ask, the scene sheet, rendering, comparing, revising. Names no model. |
| Skill | `skills/generate-video/` | Video from an image or a prompt: which way to go, the first `get_guide`, and how missing files are installed. How to make each clip or a scene of several (one prompt per clip, showing a clip before continuing it, collecting a slow run) is in `src/arthouse/guides/video/`, which `get_guide` gives with every video package. Names no model. Driven by a local LLM in the chat image on a Runpod pod. |
| Skill | `skills/setup-environment/` | Connecting arthouse to a ComfyUI (an address, or one on the user's computer), installing what a model lacks, proving it with a test render. Bringing up a cloud pod is the [comfyforge plugin](https://github.com/tcpassos/comfyforge-plugin)'s job. |
| Skills | `skills/civitai/`, `skills/huggingface/` | Searching Civitai and Hugging Face for LoRAs and model versions, through their own MCP servers. See [Searching](#searching-civitai-and-hugging-face). |
| Model package | `models/<name>/` | `guide.md` (how to prompt this model), `references/` (parts of the guide the chat reads only when a request needs them), `model.yaml` (slots, sizes, params), and the workflows. |
| Server | `src/arthouse/` | Loads the package, fills the workflow's slots, talks to ComfyUI over HTTP, stores generations. |
| Chat pages | [mcp-canvas](https://github.com/tcpassos/mcp-canvas), [mcp-media](https://github.com/tcpassos/mcp-media), [mcp-pose](https://github.com/tcpassos/mcp-pose) | The MCP Apps the chat shows: mcp-canvas for `mark_area`, `sketch` and `ask_for_image` (a brush to mark an area, a sheet to draw on, a picture of the user's), mcp-media for `play_video`, `compare_images` and `show_images`, mcp-pose for `edit_pose`. arthouse depends on all three, each pinned to a commit in `pyproject.toml`. |
| Tag tools | [mcp-danbooru](https://github.com/tcpassos/mcp-danbooru) | A separate MCP server the plugin registers next to arthouse: checking and finding Danbooru tags, and looking up characters (their usual appearance and outfit). A package names the vocabulary it uses (`vocabulary: danbooru`); a prose-only model names none. |

Supporting another image model means adding a folder under `models/`. No server code
changes. [Adding an image model](docs/adding-a-model.md) says what the folder
holds, what each capability promises and how to check a new model keeps the promise.
[Image capabilities arthouse does not have yet](docs/capability-gaps.md) surveys what is
missing and what could carry it.

## A model package

```
models/anima/
  model.yaml      title, description, status, slots, params, sizes, requirements
  guide.md        how to write a prompt for this model
  references/     parts of the guide, read when a request needs them (optional)
  generate.json   your workflow, exported from ComfyUI with "Export (API)"
  comfyforge.json the model files (and custom nodes) a machine must install to run it
```

A slot says where a value enters the workflow, in one of three forms:

```yaml
slots:
  positive: "67.value"                                # node id and input
  negative: { class_type: Text, input: value, title: NEGATIVE }   # anchor by node type
  seed: ["3.seed", "9.noise_seed"]                    # the same value in several nodes
```

A package is validated when it loads: a missing required slot, a slot that matches no
node, or an empty guide stops the server with a message naming the problem.

To use your own workflow, replace `generate.json`, point the slots at the nodes that
hold each literal value, and run `check_environment`.

A package that uses a custom node lists it in `comfyforge.json` and says in
`model.yaml` which node types it provides:

```yaml
custom_nodes:
  https://github.com/someone/comfyui-some-node: [SomeLoader, SomeApply]
```

With that, `check_environment` can tell a machine's user what to do about a missing
node: install that custom node, or, for a type named nowhere, update ComfyUI, which is
where the rest come from, and `install_package` and `install_node` know which commit
and folder of the repository to take.

### Which package and which file a render uses

A package can name more than one file of its model (`variants` in `model.yaml`), each
with the param defaults and the requirements that go with that file. A variant is named
after its file, not with a label of its own. Which one a render uses, in order: the file
the render's `params` or `use_file` names, the first one ComfyUI has installed, the
first one declared.
`check_environment` reports the one in effect and what decided it.

Nothing names the model in arthouse's configuration. arthouse loads every package and
asks ComfyUI which model files it has: with the files of one package installed, that
package is used. With more than one, the agent passes `package` to `get_guide`, `render`
and the other tools. A model the user names is the one used, even when another suits the
request better: `get_guide`'s description names every model, so the agent goes straight
to that guide. When the user names none, `get_guide` lists them, and the agent chooses by
what was asked for. An image package says what it is good at, weak at and which characters it knows by
name (`choose` in `model.yaml`); a video package's line gives its facts (sound, longest
call, a loop, a clip between two images or through one, how long a draft takes). `get_guide` adds the
order to choose by when none is named, so that order lives in the server and not in the skills. With no
package installed, `check_environment` lists the files each package needs. Naming a
`package` also works before a ComfyUI exists, to read what a machine needs. A package
whose files sit in a Hugging Face repository with terms to accept lists it in `gated`:
when those files are missing, arthouse sends the person to the terms page.

The table of supported models mirrors each package's
`model.yaml` (`title`, `description`, `status`, `operations`, `requirements`); a test
fails when a package is missing from it. `models/index.json` is the same list for
tools ([comfyforge.app](https://comfyforge.app) reads it); regenerate it after changing a
package, as [Development](#development) shows.

### A LoRA made for a smaller model

A model can be made larger by putting new blocks between its old ones: Anima-2.9B put
12 between the 28 of Anima. A LoRA of the smaller model loads on the larger one without
a warning, and changes the wrong blocks. A package says where the old blocks went:

```yaml
library:
  lora:
    block_maps:
      - {from: 28, to: 40, map: [0, 1, 3, 4, 6, 7, ...]}   # block i of 28 is block map[i] of 40
```

arthouse reads the headers of the render's model and of each LoRA (when it shares
ComfyUI's disk). A LoRA of the smaller model, on the larger one, is rendered with a
copy whose blocks are renumbered, kept in `.arthouse-remap/` inside the LoRA folder and
made again when the original changes; the generation, the image's text and Civitai still
name the original. A LoRA of the larger model is refused on the smaller one.
`install_file` and `list_library` report the model size a file is for in `blocks`.
ComfyUI's own LoRA lists show the copies; arthouse leaves them out of its own.
Video workflows do not renumber LoRAs.

### Civitai resources in the image

ComfyUI writes the graph into every PNG, and Civitai reads the prompt and the settings
from it. The graph only has file names, so arthouse adds a `parameters` text chunk that
names the Civitai model version of each file it knows. It learns the version in three
ways, and keeps the first two in `sources.json` in the data directory (or `ARTHOUSE_MODEL_STATE_DIR`):

- from the link, for a file `install_file` downloaded from Civitai;
- from the file's SHA-256, for a file that was already on the disk. arthouse reads the file
  while the render runs and asks Civitai which version has that hash. Only the hash is
  sent, once per file, and only when arthouse shares ComfyUI's disk
  (`ARTHOUSE_COMFYUI_MODELS_DIR`). The first image made with a large file may be saved
  before the answer comes; the next ones have it;
- from the package, which can name its own files:

```yaml
library:
  model:
    civitai_versions:
      anima-turbo-v1.2b.safetensors: 3499121   # the id in the file's Civitai download link
```

Upload such an image to Civitai and it shows the model and the LoRAs as linked
resources. The graph stays in the image, so it still opens in ComfyUI. An image with no
known file still carries its prompt and settings.

The text also says how the image was made, and Civitai fills in the technique from it:

| Made by | Technique on Civitai |
|---|---|
| A prompt alone | txt2img |
| Following the lines, depth or pose of an image | controlnet |
| Following the character or the style of an image | img2img (Civitai has none for a reference image) |
| `inpaint`, `expand` | inpainting |
| `redraw`, `instruct` | img2img |
| `upscale` | that of the image enlarged |
| A video from a prompt, from images, from the elements' pictures, continuing a video | txt2vid, img2vid, ref2vid, vid2vid |

Civitai takes one technique from a file; add others on the post's page. Its Remix button
reads it too: an img2img image can open there asking for a source image. A cut-out and a
new angle of a place carry no text.

A video gets the same text, in the mp4's `parameters` tag, without being encoded again.
A video made from others (continued, cut, joined into a scene, made larger or smoother)
names what those were made with: the prompts, models and LoRAs of all of them, and the
settings and technique of the first that has them (a continued video is vid2vid). The upscaler and the interpolation model are not named. An
uploaded video keeps the text it came with. Civitai checks the prompt on upload, as it
does for an image, so one refused prompt of a scene holds back the whole video.

## Tags: the mcp-danbooru server

arthouse renders; it does not know any tag. For a tag-trained model such as Anima, the
plugin also registers [mcp-danbooru](https://github.com/tcpassos/mcp-danbooru)
(`.mcp.json`, server `danbooru`), which serves `check_tags`, `search_tags`,
`suggest_tags`, `browse_tags` (Danbooru's own groups of tags, and what a tag means),
the character lookups and related tags. `open_tagbook` opens the
[Tagbook](https://huggingface.co/spaces/tcpassos/tagbook) in a chat that shows MCP Apps: the
tags by group with pictures, to pick poses or expressions from. `open_characters` opens the
[page of the characters](https://huggingface.co/spaces/tcpassos/danbooru-characters) in the same way:
the looks, clothes and versions of each one, to choose by looking. A character lookup gives the
character's usual appearance and outfit. The model guide and the generate-image
skill name those tools; without that server the agent writes the tags it is sure of
and says the rest in plain language.

## Searching: Civitai and Hugging Face

arthouse installs a file from a link; it does not search. The plugin registers one MCP
server per site for that (`.mcp.json`, servers `civitai` and `huggingface`), each with a
skill that tells the agent how to find a file, show examples and hand the link to
`install_file`.

| Server | What the agent does with it | Token |
|---|---|---|
| `civitai` (`vendor/civitai-mcp-server.mjs`, run with node) | Search LoRAs and model versions, show example images, read the prompt of a Civitai image | `CIVITAI_TOKEN`, or the key saved on the key page (Claude Code) |
| `huggingface` (`https://huggingface.co/mcp`) | Read a repository's card and list its files | `HF_TOKEN` |

Both work without a token.

The Civitai server is Civitai's own, built into one file from a small fork (see
[vendor/README.md](vendor/README.md)) and started on your machine. It offers only the
seven tools that search and read: the ones that post, comment and send messages are
not there. With a Civitai key (`CIVITAI_TOKEN`, or in Claude Code the one saved on the key
page, which the server reads through `CIVITAI_API_KEY_FILE` on each request; Cursor's
plugin passes only `CIVITAI_TOKEN`), results follow the browsing level saved in that
account, mature content included when the account allows it; without a token they are
what anyone sees.

Hugging Face's is its hosted server. With a token it also acts as your account, and it
offers more than the skill uses (it can create repositories and run jobs). Nothing in
the plugin can switch those tools off, so leave your agent asking before it calls a
tool it has not used, or leave `HF_TOKEN` unset.

Each skill folder also has an `integration.json` (the tools the skill needs, the token
variable, starter prompts). The chat image
([comfyui-cloud-chat](https://github.com/tcpassos/arthouse-chat))
reads it to register the same server limited to those tools, and runs the Civitai one
inside the pod.

## Development

```bash
git clone https://github.com/tcpassos/arthouse && cd arthouse
uv sync --extra dev
uv run python -m pytest
```

After changing a package, regenerate `models/index.json` with
`uv run python -m arthouse.catalog`.

## License

MIT. See [LICENSE](LICENSE).
