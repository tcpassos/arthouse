# Image capabilities arthouse does not have yet

A survey made on 11 December 2026 of what a chat cannot ask arthouse for today, how
other projects offer each thing, and what could carry it here. It is a starting point
for deciding what to build, not a plan anyone has committed to.

**Nothing below was rendered.** It comes from reading arthouse, ComfyUI (v0.47.1, the
version the image pins, and master), model pages and repositories. Every candidate has
to be measured on a real ComfyUI before it goes into a package, as
[Adding an image model](adding-a-model.md) describes. Where a claim was not checked at
its source it says so.

## Summary

| # | Capability | Where it would enter | New files or nodes | Effort |
|---|---|---|---|---|
| 1 | [Several variations in one call](#1-several-variations-in-one-call) | not built: the skill asks for N renders | none | — |
| 2 | [Expand the image](#2-expand-the-image) | `edit(id, "expand")`, built by arthouse | none at first | S |
| 3 | [Character reference](#3-character-and-style-reference) | built: the control kind `character` | one file for Anima, none for Krea 2 | done |
| 4 | [Style reference](#3-character-and-style-reference) | built: the control kind `style` | one file per model; a node for Anima | done |
| 5 | [An image of the user's as the source](#4-an-image-of-the-users-as-the-source) | a new tool and page | none | M |
| 6 | [Transparent background](#5-transparent-background) | built: `edit(id, "cutout")` | one file, core nodes | done |
| 7 | [Redo faces automatically](#6-redo-faces-automatically) | `edit(id, "detail")`, built by arthouse | a detector file, core nodes | M |
| 8 | [More than one control](#7-more-than-one-control) | built: `control` takes a list of two | none | done for Anima |
| 9 | [A prompt for each region](#8-a-prompt-for-each-region) | not built: one prompt already places each subject | none | — |

The order is the suggested one: cheap and free of model risk first, then what users
ask for most, then what needs a design decision or the most measuring.

## 1. Several variations in one call

**The gap.** One `render` is one image. To offer a choice the chat calls it again and
again.

**Elsewhere.** A1111 separates batch count (runs in sequence) from batch size (in
parallel). Fooocus has "Image Number" and runs the seeds one after another, each one
more than the last.

**Decided: not built.** The proposal was `render(count=1..4)`, queued as that many
separate generations. Measured on an L40S, it buys little:

| | 4 `render` in sequence | 4 queued at once |
|---|---|---|
| Anima, 896x1152 | 76 s | 61 s |
| Krea 2, 1024x1024 | 159 s | 138 s |

Asked in the chat for four variations, the local LLM called `render` four times with
the same prompt and four seeds (185 s in all, about 70 s of it rendering), and Open
WebUI 0.14.0 showed the four images together when the answer ended, so a `count`
would not show any of them sooner. The skill says how to ask for several of the same.

Not ComfyUI's `batch_size` either: it draws the noise of every image from one seed, so
the second image cannot be made again from a seed, and arthouse's record, preview and
`edit` only know `images[0]`.

## 2. Expand the image

**The gap.** No way to make the canvas larger and fill the new area.

**Elsewhere.** Fooocus: tick left, right, top, bottom; each side grows by a fixed 30%.
InvokeAI and Krita AI Diffusion: drag the frame or extend the canvas, with a choice of
how the new area is pre-filled. ComfyUI core has `ImagePadForOutpaint`.

**Status.** Built and measured on both packages: see "Measured".

**For arthouse.** A new operation built by arthouse, `edit(id, "expand", sides=[…])`, with a
fixed amount like Fooocus: 30% of the picture for each side, on the 16 px grid. It is
the `inpaint` graph on a larger canvas filled with the picture's edge, with all the
new area as the mask and the paint fading 64 px into the old picture. The caller
gives no strength. The package opts in with `expand: {max_pixels}` and may give a
`strength` below 1 (the fill then guides the model).

Later a package could bring its own piece under the same promise:

- Anima: `anima-lllite-inpainting-v2` from
  [Comfy-Org/Anima-LLLite](https://huggingface.co/Comfy-Org/Anima-LLLite), through the
  core `AnimaLLLiteApply` node (it takes a mask). Krita AI Diffusion uses it.
- Krea 2: [Cierpliwy/krea2-inpaint-edit](https://huggingface.co/Cierpliwy/krea2-inpaint-edit),
  through the Ostris nodes the package already has. Trained on Raw; Turbo not stated.

**Measured** (L40S, 30% a side). Anima at full strength: left, right and bottom are
clean from each size (9 of 9, about 1.35 megapixels), but growing upward over a
character draws a second head (5 of 5; still at 0.95, 1 of 2 at 0.9). At 0.8 it does
not (4 of 4 upward, 3 more on the sides and on scenery); at 0.7 the stretched fill
shows as stripes in 1 of 7. So Anima's package gives 0.8. Krea 2 at full strength is
clean in 8 of 8, upward over a person and two sides up to 2048x1024 included; at 0.8
it repeated an object from the edge in 1 of 3, so it stays at 1. About 23 s on Anima
and 70 s on Krea 2.

**Measured again** (L40S, 12 December 2026, the code of `v0.4.0`). The numbers above
came from pictures with room above the head. Where the head touches the top edge,
growing upward fails on both models: Anima at 0.8 drew a second head, rabbit ears or a
tuft of hair in 4 of 6, with a prompt and without one; Krea 2 at 1 drew a second head
in 3 of 3. With room above the head Anima is clean (2 of 2).

**The cause, measured** (same day, four fills of the new area: the edge stretched, one
colour, the edge blurred, noise; two strengths; two prompts). It is the prompt more
than the fill. With the image's own prompt, which still asks for the tight framing,
Krea 2 at 1 drew the second head in 12 of 12 whatever the fill. With a prompt that
drops the tight framing and says there is space on that side, Krea 2 was clean in 9
of 9 and Anima had no second head in 16 of 17. The guide and the skill now say so.
The fill became the edge blurred, which keeps colours and no shapes: with the old
prompt it took Anima from 2 clean of 6 to 3 of 5, and it changes nothing on the
sides, downward or on Krea 2. What is left: on Anima a new plain wall sometimes gets
stains or scribbles (2 of 3 in the last check), which an `inpaint` fixes.

At 50% a side: to the right Anima is clean and Krea 2 added a hand in the corner
(1 each); upward both fail for the reason above. 30% stays.

## 3. Character and style reference

**The gap.** Controls carry structure only (lines, depth, pose). There is no "the same
character in another scene" and no "in the style of this image".

**Elsewhere.** Midjourney has `--oref` (a character or object) and `--sref` (a style),
each with a weight. NovelAI has Character Reference and Vibe Transfer. Fooocus,
InvokeAI, Krita AI Diffusion and IPAdapter share the pattern: one image, a type, a
strength. The simplest form users meet is exactly that.

**Status.** Built on both packages as the control kinds `character` and `style`,
from the measurements below. Anima: Role-Ref-KV v2.0 with a strength, and SnapRef
v2s FP8 in `style` mode with none. Krea 2: Identity Edit v1.2 (the `instruct` file)
set `beside`, and Ostris's style reference with `kv_cache` on, both with no
strength. The reference is cropped to the render's shape like any control: whole or
cropped measured alike. Checked through the chat on a pod at tag `v0.5.0`.

**For arthouse.** Two new control kinds. The one change to the server beyond their line
in `_CONTROL_HELP`: a control whose piece does not use `$strength` takes none.

| Kind | What it would promise |
|---|---|
| `character` | The person or character of the earlier image comes back (face, hair, outfit unless the prompt changes it); the prompt decides the pose, the place and the framing |
| `style` | How the earlier image is drawn or shot (lines, palette, light, medium) carries over; the prompt decides who and what |

Candidates, each one a file and a piece of workflow that fits the control contract:

| Model | Kind | Candidate | Node | Notes |
|---|---|---|---|---|
| Anima | `character` | [AnticPan/Anima-Role-Ref-KV](https://huggingface.co/AnticPan/Anima-Role-Ref-KV) v2.0, 264 MB | `AnimaRoleRefKVApply`, already installed | It is a character-reference adapter first; arthouse uses only its pose input today. The author recommends v2.0 for character alone |
| Anima | `character`, `style` | [SnapRef v2s](https://huggingface.co/0ppxnhximxr/snapref-v2s), 543 MB | its own `SnapRef` node (new) | One file with modes `cs`, `char` and `style`. The style mode is a preview |
| Anima | `character` | SnapRef v2a, 382 MB | `AnimaRefAdapter`, already installed | No style mode through this node |
| Krea 2 | `style` | [ostris/krea2_turbo_style_reference](https://huggingface.co/ostris/krea2_turbo_style_reference), 457 MB | Ostris nodes, already installed | Trained on Turbo; 1–2 images. Whether `kv_cache` should be on is not stated |
| Krea 2 | `character` | [conradlocke/krea2-identity-edit](https://huggingface.co/conradlocke/krea2-identity-edit) V2, 457 MB | krea2edit nodes, already installed | Made for people in photos. Non-commercial without the author's licence |

**Limits of using controls for this.** One control a render (so no character with a
pose until [7](#7-more-than-one-control)); the reference is cropped to the shape of the
render; neither kind may be first in the file, since the first is the default.

**Risks.** The Anima adapters were tested by their authors on the base model with
CFG around 4. arthouse runs Anima-Turbo at CFG 1, where a reference that lives only in
the positive pass may weigh less. The Anima files and Identity Edit are non-commercial.

**Measured** (L40S, 11 December 2026; each candidate as one more control kind in a
copy of the packages, with the node inputs its example workflow uses). One reference
image, two new scenes each, one seed: enough to choose, not to tune.

| Model | Kind | Candidate | Result |
|---|---|---|---|
| Anima | `character` | Role-Ref-KV v2.0, `inject: cond only`, strength 1 | The cleanest: hair, braid, eyepatch and eyes come back in a cafe and running on a beach, and the outfit changes when the prompt names one. `inject: both` gave the same picture. About 25 s |
| Anima | `character` | SnapRef v2a and v2s, mode `char` | The character comes back as well; accessories (gloves) come along where the prompt dressed her otherwise |
| Anima | `style` | SnapRef v2s, mode `style` | Pixel art carries over whole; monochrome ink carries to the background and the line while the subject keeps the colors the prompt names; a picture with little style of its own (a watercolor Anima made) changes almost nothing. Weight 2 is a little stronger than 1 |
| Krea 2 | `style` | Ostris style reference | An ukiyo-e print and an impasto painting both carry over to a fox in the snow and a night market. `kv_cache` off and on look alike; on is a little faster (46 s against 52 s) |
| Krea 2 | `character` | Identity Edit V2 (r64), `ref_boost` 2 | A woman from a studio photo comes back riding a bicycle, and a cartoon robot sitting on a bench. `beside` and `aligned` look alike on these. About 55 s |

SnapRef's separate reference guidance (`ref_guidance_on`, 4.5) makes Anima-Turbo
worse: flat, saturated colors, and the reference's outfit where the prompt gave
another. The worry about CFG 1 did not hold: without it the reference already weighs
enough.

**Measured, second round** (L40S, 12 December 2026; same way, a portrait reference
into a wide full-body scene unless said otherwise).

| Question | Result |
|---|---|
| The reference cropped to the render's shape, or whole | No visible difference on Krea 2 (two people, both modes) or on Anima style. On Anima `character` the whole picture brought the reference's outfit and the cropped one followed the prompt (one seed) |
| Identity Edit `beside` or `aligned` | Alike on both portraits, cropped or whole |
| Identity Edit v1.2, the file the Krea 2 package already ships, as `character` | Keeps the woman and the man as well as V2 does. No new file is needed |
| Identity Edit `ref_boost` 1, 1.5, 2 | The same picture. Not a dial worth offering |
| Ostris style strength 0.6, 1, 1.4 | All three carry the style; the difference is small |
| Role-Ref-KV strength 0.5, 1, 1.5 | A real dial: 0.5 loses the eyepatch and the braid, 1 keeps the character in the prompt's outfit, 1.5 brings the reference's outfit too |
| A photo of a person as an Anima `character` reference | Weak: hair colour and a beard come over, not the person |
| Ostris `kv_cache` off and on, three seeds | The same quality; on is about 5 s faster (60 s against 64 s) |
| SnapRef v2s FP8 (278 MB) against the full file | Practically the same pictures, pixel art and ink |
| Krea 2 references at `large` (2048x2048) | Both work: `character` 144 s, `style` 89 s |
| Character with a pose, Anima (Role-Ref-KV v3.1, both inputs of the one node) | Works in 2 of 2: the character in the asked pose |

Not measured: two references at once, and more than one seed for most rows.

## 4. An image of the user's as the source

**The gap.** `edit` and `control` take only a `generation_id`: an image arthouse made, or
a drawing from `sketch`. A photo attached in the chat cannot be edited or followed.
Everything else on this page gets more useful once this exists.

**Status.** First written as one tool, `import_image`: with `url` it brings in an image
that is online (design D below, with the guards); without it, a page lets the user give
a file (design A; the page is mcp-canvas's `picture` mode, now the tool `ask_for_image`). Both end in the same core.
What A needed beyond this table: the page's frame may connect only to hosts arthouse
declares, so arthouse declares its public address on the page's resource; the picture
goes to `POST /images/<id>.png?key=`, the one prefix that reaches arthouse from the
browser in the chat image, with a key made for that picture and kept in memory; and
where the page cannot connect (the frame forbids it, or arthouse runs over stdio) it
hands the picture to a tool of its own instead, without being told to. Checked with
the real page in a frame with no origin against arthouse over HTTP, both ways. Seen inside Open WebUI
0.14.0 on a pod: the file chooser, a drop and a paste by hand all work, and a URL is
fetched from real hosts. When a chat starts with the picture attached, the local LLM
opens the import page and asks for the picture again, which is the right thing: the
attachment reaches the model, not the server. Not yet seen inside Claude Desktop.

**Since then (December 2026): without the page.** `import_image(attachment="last")` takes
a picture attached in an Open WebUI chat: the chat image's connection sends the user's
session and two headers Open WebUI fills in for the conversation (`{{CHAT_ID}}`,
`{{USER_MESSAGE_ID}}`), and arthouse reads the chat and the file from Open WebUI with
that session (`arthouse.attachments`). `import_image(path=...)` reads a file on the
user's computer when arthouse runs there (stdio), only from their Pictures, Downloads
and Desktop folders, the project folder and `ARTHOUSE_IMPORT_DIRS`; network paths are
refused before anything is opened. The page moved to a tool of its own,
`ask_for_image`, because a chat shows the page of every call to a tool that declares
one. Claude Desktop hands neither the attachment nor a path to MCP servers, so there the
page stays the way in.

**Later.** MCP's file-uploads working group has a draft, SEP-2356 ("Declarative file
inputs"): a tool declares that it takes a file and the client fills it in, without
the model. Once clients adopt it, an attachment could go straight to `import_image`.

**In the code.** `save_sketch` already does what an import needs: a PNG in the images
folder and a finished generation record. An import is the same with another
`operation`, a package chosen at import time, a size brought to a multiple of 16 under
a pixel cap, and `prompt` required later (an edit falls back to the source's prompt,
and an import has none).

**How an attachment can reach the server.**

- Open WebUI (v0.14.0, read in source): a tool gets only the arguments the model
  writes. The attachment goes to the model as an image, not to the server. A page's own
  tool call is confirmed by the user in a dialog that prints the arguments, so an image
  as base64 would fill it.
- Claude Desktop: chat uploads are not handed to MCP servers (community reports, not
  verified here). A page's call to its own server is not confirmed.
- Other MCP servers for ComfyUI take a URL, base64 or a local path. Base64 costs the
  model its context; a path only works on the same machine. fal hands out a signed
  upload URL.

**Designs.**

| | How | Both clients | Notes |
|---|---|---|---|
| A | A page (an mcp-canvas "import" mode: pick, paste or drop) that posts the file straight to arthouse on a signed one-use URL, like `/images/` | Yes, if arthouse is reachable from the browser | The recommended one. Needs an upload route, a size cap, a check of the bytes |
| B | The page sends base64 through its tool call | Poor in Open WebUI (the dialog) | Only after shrinking the image hard |
| C | `import_image(file_id)`, fetched from Open WebUI's files API | Open WebUI only | Small; needs an API key and a setting changed |
| D | `import_image(url)` | Yes, for images already online | Fetching a URL the model gives is a risk to guard (private addresses, redirects, size) |

**To verify before building A.** That Claude Desktop lets a page post to a declared
host of a local server; that pick, paste and drop work inside both clients' frames.

## 5. Transparent background

**The gap.** No cut-out and no PNG with alpha.

**Elsewhere.** rembg, BiRefNet, BRIA RMBG (non-commercial weights), and ComfyUI custom
nodes that wrap them, several with heavy or conflicting dependencies. LayerDiffuse
generates with transparency, for SD 1.5 and SDXL only: not for these two models.

**Status.** Built on both packages with `birefnet.safetensors` (444 MB): the two
files measured alike, so the smaller, general one serves both. A graph of its own
with no sampler; the result keeps the source's prompt, seed and size; the preview
shows the cut over grey squares; a cut-out takes no further `edit`. Not yet run on a
pod as written.

**For arthouse.** ComfyUI core already has it (`comfy_extras/nodes_bg_removal.py`):
`LoadBackgroundRemovalModel` and `RemoveBackground`, then `InvertMask` and
`JoinImageWithAlpha`. A new operation built by arthouse, `edit(id, "cutout")`, with no
sampler; the package declares the file.

| File | Size | Licence | For |
|---|---|---|---|
| [Comfy-Org/BiRefNet](https://huggingface.co/Comfy-Org/BiRefNet) `lucida.safetensors` | 885 MB | MIT | Trained on an anime set; first choice for Anima |
| same, `birefnet.safetensors` | 444 MB | MIT | General; the fallback for photos |

"Generate it transparent" is then a render on a plain background followed by `cutout`.

**What arthouse has to change.** A graph that is not built on the `generate` workflow; a
preview that shows the cut (today it converts to RGB, which would show the image
uncut); later edits of a cut-out either keep the alpha or are refused.

**Measured** (L40S, 12 December 2026, a raw graph of the four core nodes). Both
files cut an anime character and two portrait photos cleanly, hair included, in 6 to
8 s. On an anime scene at a cafe table `lucida` kept the table with the person and
`birefnet` kept the person and the cup only. Not measured: soft or wispy edges, and
whether Open WebUI shows the transparency.

## 6. Redo faces automatically

**The gap.** A small face in a wide shot comes out poor, and fixing it means
`mark_area`, painting and `inpaint`.

**Elsewhere.** A1111's ADetailer and ComfyUI's Impact Pack `FaceDetailer`: detect,
crop with padding, sample at a low strength, paste back. They depend on ultralytics
(AGPL) or are GPL, and bring large dependencies.

**For arthouse.** Detection with core nodes, cropping and pasting in arthouse with Pillow:

1. A small detection graph that ends in an image of the mask.
2. arthouse finds the regions; with none, it says so.
3. For each one, the existing `inpaint` path on a padded crop enlarged to about 1 MP,
   at a strength near 0.4.
4. arthouse scales the result back and pastes it with a soft edge.

Detectors in core: `SAM3_Detect` with the word "face"
([Comfy-Org/sam3.1](https://huggingface.co/Comfy-Org/sam3.1), 1.75 GB, Meta's SAM
licence), or `SDPoseFaceBBoxes` from the pose model the Krea 2 package already
installs (the Anima package does not install SDPose). MediaPipe's face detector is in
core too (5 MB) and is likely weak on anime.

A new operation, `edit(id, "detail")`, promising that faces are redone at a higher
resolution and nothing outside them changes. Hands only after they are measured.

**Measured** (L40S, 12 December 2026, detection only). On a close portrait, anime
and photo, SAM 3 ("face"), SDPose and MediaPipe all box the face; MediaPipe's
short-range model gave a second, false box on the photo. 4 to 19 s. The small-face
test does not count: the wide pictures made for it showed people from behind (SAM 3
and SDPose then boxed the back of a head, MediaPipe mostly nothing).

Redone with small faces seen from the front (two walkers in a park, three hikers):
no detector finds them all. MediaPipe's full-range model found 2 of 2 and 2 of 3;
SAM 3 one in each; SDPose one, or one large wrong box; MediaPipe's short-range
model none. So: MediaPipe full-range for small faces, and it still misses some.

**To measure.** Strength 0.3 to 0.6, padding, the
smallest face worth redoing; a seam or a shift of colour at the paste.

## 7. More than one control

**The gap.** `control` takes one: no pose with depth.

**Elsewhere.** A1111's ControlNet units, InvokeAI's control layers.

**Status.** Built: `control` takes one object or a list of two, and the package
lists under `control_pairs` the pairs measured to work; any other two are refused.
Anima lists `lines` with `depth` and `depth` with `pose`; Krea 2 lists none. Not yet
run on a pod as written.

**For arthouse.** `control` also accepts a list. The code that places a control can
already be run twice; what is missing is the argument, the record, and one generic
rule: refuse two controls whose `also` name the same wire. That rule covers the known
collision without naming a model: on Krea 2, `pose` and `lines` both replace the
prompt.

**Measured** (L40S, 12 December 2026, the placing code run twice). Anima: lines
(0.5 or 0.35) with depth (0.7 or 0.5), and depth (0.7 or 0.5) with pose (1), both
hold the source's pose and the prompt's scene. Krea 2: depth with pose came out
blurred at the strengths tried, so the pair is not usable as it is.

## 8. A prompt for each region

**The gap.** "The girl on the left, the cat on the right", each with its own text.

**Elsewhere.** Forge Couple's basic mode: one line of the prompt for each tile, in
rows or columns; its author says that covers most uses. Regional Prompter's table
lists Anima and Krea 2 as supported. Krita AI Diffusion has region layers, each with a
prompt.

**For arthouse.** `render(regions=[{"area": "left", "prompt": …}])` with named areas, so
it works by text in any chat. Built with core `ConditioningSetMask` and
`ConditioningCombine`: the sampler handles masked prompts for any model, and still
does at CFG 1. Each region is one more pass of the model.

A painted layout could follow: mcp-canvas has regions today only over a picture, not
on a blank sheet.

Single-pass alternatives exist as custom nodes if the core way separates badly:
[Comfyui-Anima-Regional-Conditioning](https://github.com/Sen-sou/Comfyui-Anima-Regional-Conditioning)
and [ComfyUI-Krea2-Regional](https://github.com/januspluto/ComfyUI-Krea2-Regional) (beta).

**Risks.** Regions may not separate cleanly in the 8 to 10 steps of the Turbo files.
On Krea 2, regions with `pose` or `lines` collide on the prompt wire and would be
refused at first.

**Measured, and not worth building** (L40S, 12 December 2026, two seeds, the core
nodes). One ordinary prompt that says who is on the left and who is on the right
already places both subjects correctly on Anima and on Krea 2. The regional version
was no better: on Anima with a base prompt the two women lost their attributes, and
without it the background went blank; on Krea 2 it added a second cat once.

## Not image, and not surveyed here

Video, and reaching the chat's LLM from inside ComfyUI.
