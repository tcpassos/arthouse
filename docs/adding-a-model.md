# Adding an image model

A model is a folder under `models/`. The server has no code for any one model: it
loads the folder, checks it against its workflow, and from then on `render`, `edit`
and the other tools work with it. This page says what the folder holds, what each
capability a package can declare promises to the chat, and how to check that a new
model keeps the promise.

The two shipped packages, `models/anima` and `models/krea2`, are the reference. Their
`model.yaml` files carry, as comments, every value that was measured and why it was
chosen; start from the one whose model is closer to yours.

## The folder

```
models/<name>/
  model.yaml       what the model is, where values enter the workflow, what it can do
  generate.json    the workflow, exported from ComfyUI with "Export (API)"
  guide.md         how to write a prompt for this model
  references/      parts of the guide, read only when needed (optional)
  comfyforge.json  the model files and custom nodes a machine must install
```

`guide.md` is the only place the knowledge of how to prompt the model lives. The chat
reads it through `get_guide` before it writes a prompt, so write it for that reader:
the format that works, worked examples, and what each capability does well and badly
with this model (see "Write down what was measured" below).

### Parts of the guide

Everything in `guide.md` is in the chat's context from the first prompt on, and a local
model has little of it. What only some requests need goes in a file of its own,
`references/<part>.md`, linked from a list that closes the guide:

```markdown
## Before the next call: does the request need one more part?

This part is not in this text. When the request matches, your next call is the one below,
before `run_workflow`.

- A voice off screen, singing, several people speaking together, a line that crosses a cut:
  [speech](references/speech.md).
```

The chat gets that link as the call that returns the part,
`get_guide(package="mymodel", topic="speech")`. Open each line with the request, in the
words a person would use, and end it with the link: this is all the chat has to decide by.
A list at the start of the guide, with the link first, was skipped by the lighter of the
chat's two LLMs about half the time.

- **Stays in `guide.md`:** the prompt's form, and anything whose absence gives a broken
  result or a refusal. A weak model sometimes skips a part: try ten requests that need it on
  the lightest LLM of the chat, and bring back into the guide what fewer than nine read.
- **Goes in a part:** what makes a result better in some requests. If it is skipped, the
  result is weaker and still valid.
- **About LoRAs or other checkpoints:** name the part in `model.yaml` instead of linking
  it, `guide: <part>` under that kind of `library`. arthouse sends it with the result of
  `install_file` and `use_file`, and of `list_library` for LoRAs.
- For a package that makes video, `src/arthouse/guides/video` is a guide of the same shape
  that every such package shares. When both have a part of one name, the chat gets the
  shared one first, then the package's, which holds where they differ.
- What suits a mood or a story (light, framing) is not the model's: it is art direction, which
  every image model gets. See [adding-art-direction.md](adding-art-direction.md).

A link to no file, and a file nothing names, stop the package from loading.

When the model reads its prompt in named fields, list them in `prompt_fields`:
`run_workflow` then refuses a prompt without them, before it costs a render.

## The smallest package

A package that only generates needs this much:

```yaml
name: mymodel                 # the folder's name
title: My Model               # for a person choosing a package
description: One sentence on what the chat can make with it.
status: experimental          # tested once it has rendered end to end (see the end)
negative: false               # true needs a `negative` slot
# vocabulary: danbooru        # only for a model prompted with tags
choose:                       # how the chat picks it among several (a video model: if a comparison showed it)
  good_at: what it does best, in a short phrase
  weak_at: what it does poorly
  # knows_by_name: who it draws from the name alone; leave out when nobody

requirements:                 # what a machine needs; read by whoever provisions one
  min_vram_gb: 16
  # ran_on:                   # card and system RAM measured together, when RAM limits it
  #   - {vram_gb: 16, ram_gb: 32}
  # full_vram_gb: 28          # about what the whole model takes on a card with room for it
  container_disk_gb: 30
  volume_gb: 40
  comfyforge_config: comfyforge.json

operations:
  generate:
    workflow: generate.json
    slots:                    # where each value enters the workflow
      positive: "4.text"      # node id and input name
      seed: "7.seed"
      width: "6.width"
      height: "6.height"
    params:                   # what the caller may tune, with the default
      model: { slot: "1.unet_name", default: mymodel.safetensors }
      steps: { slot: "7.steps", default: 8 }
    sizes:                    # the first is the default
      square: [1024, 1024]
      portrait: [1024, 1280]
```

`positive`, `seed`, `width` and `height` are required. A slot can also be written as
an anchor by node type, or as a list when one value goes into several nodes; the
README shows the three forms.

Everything below is optional and is added one capability at a time.

## Capabilities

What a package can do beyond generating is declared, not programmed. To the chat a
capability is the same call whatever the model: `edit(id, "upscale")` or
`render(..., control={"kind": "pose"})`. What differs between models is how the
package carries it out, and how well.

There are two kinds of capability, and they ask different things of a package.

### Built by arthouse: `inpaint`, `redraw`, `upscale`, `expand`

arthouse builds these itself on the `generate` workflow, with ComfyUI's own nodes. The
package opts in and gives the default strength, or for `expand` the largest image it
makes (and a `strength` below 1 when the model draws a second subject in the new area):

```yaml
operations:
  inpaint: { strength: 1.0 }
  redraw:  { strength: 0.6 }
  upscale:
    upscaler: { folder: upscale_models, file: 2x-AnimeSharpV4_RCAN.safetensors }
    scale: 1.5
    max_side: 2048
    strength: 0.2
  expand:  { max_pixels: 2100000 }
```

`upscaler` names an upscale model that ComfyUI's own `UpscaleModelLoader` reads; list its
file in `comfyforge.json` too. With one, `upscale` runs no sampler, and `strength` is used
only when the caller passes it, to also redraw the detail. Without one, the picture is
resized and always redrawn at `strength`.

| Operation | What it promises |
|---|---|
| `inpaint` | Only the area the user painted changes; the rest is untouched |
| `redraw` | The whole image again from the same composition, with new details |
| `upscale` | The same image, larger and sharper, and nothing else changed |
| `expand` | The picture grows on the sides asked; the new area goes with it and the old picture is untouched |

They need the workflow to have one sampler, one VAE decode and one output node. A
workflow built differently names its own nodes under `anchors` of `generate`.

`cutout` is built by arthouse too, and not on `generate`: a small graph of ComfyUI's own
background-removal nodes, with no sampler. The package names the file that finds the
subject, and nothing else:

```yaml
operations:
  cutout: { folder: background_removal, file: birefnet.safetensors }
```

It promises the same picture as a PNG with everything but the subject transparent.
It is the last step: a cut-out takes no further `edit`. The file does not depend on
the image model, so a new package can copy this line and the link in
`comfyforge.json`.

### Brought by the package: `controls` and `instruct`

Here the package supplies a file and a small piece of workflow (`nodes`), and arthouse
places it on the graph for the one run that asks for it. The contract is the same for
every model:

- In `nodes`, an input is a literal, a link to another node of the piece
  (`[key, output]`), or one of the values arthouse fills in:

  | Value | What it is |
  |---|---|
  | `$model` | The model wire being replaced |
  | `$image` | The earlier image, already at the size of the render |
  | `$file` | The control's `file` |
  | `$strength` | The strength asked for, or the default |
  | `$vae`, `$latent` | The VAE and the empty latent of the workflow |
  | `$prompt`, `$clip` | The text of the prompt and the text encoder |

- The last node's first output takes the place of the model wire. A piece must use
  `$model` and `$image`.
- `also` names other wires the piece replaces (the prompt, for a file that goes in
  through the text encoder), each with the node that feeds it.
- `needs` lists other files the nodes name outright, such as a detector's model.
- `extract` names the node that turns a picture into what the file expects (an edge
  detector). It is left out when the image followed is a drawing the user made.

`check_nodes` in `src/arthouse/render/control.py` is the exact rule; a piece that breaks
it stops the package from loading, with a message naming the node.

A control, then:

```yaml
controls:
  lines:
    folder: loras                     # the ComfyUI model folder of `file`
    file: mymodel-lineart.safetensors
    # copies: look                    # for a kind like `character` or `style` (see below)
    strength: 1.0                     # the default, measured
    drawing_strength: 0.7             # only if it can follow a `sketch` drawing
    # thin_drawing: true              # if the file paints a thick line into the image
    extract: edges
    nodes:
      edges: { class_type: Canny, inputs: { image: $image, low_threshold: 0.1, high_threshold: 0.3 } }
      apply: { class_type: SomeApply, inputs: { model: $model, image: [edges, 0], name: $file, strength: $strength } }
```

The kinds the shipped packages have, and what each promises the chat:

| Kind | What it promises | Follows a drawing |
|---|---|---|
| `lines` | The outlines of the earlier image stay: same pose and composition. The prompt decides colours, style and what things are | Yes |
| `depth` | The volumes and where things stand stay, near and far; the outlines are free | No |
| `pose` | The pose of one person stays and nothing else: the prompt decides who, the clothes, the place | No |
| `character` | Who is in the earlier image comes back (the face, the hair, what marks them) in a new picture: the prompt decides the pose, the place, the framing and the clothes | No |
| `style` | How the earlier image is drawn or shot carries over, and nothing of what it shows | No |
| `character_in_place` | Who is in a second image goes into the place of the earlier one: the place and its view stay, the prompt decides what they do | No |

`character` and `style` read the picture itself, so they have no `extract`. A piece
that reads a second picture uses `$second_image` (a render then passes it as
`second_generation_id`); it follows no drawing, so it has no `extract` or
`drawing_strength`. A piece
that works at one setting leaves `$strength` out: the chat is then told the kind
takes no strength, and a caller that passes one is refused. Give a dial only when
measuring shows it changes the picture.

`copies` says what the new image takes from the earlier one: `shape` (the default: lines,
depth, a pose) or `look` (who is in it, how it is drawn). Civitai then lists the image
under controlnet for the first and img2img for the second.

The first control in the file is the one used when the chat names none.

A render follows one control unless the package lists pairs that go together:

```yaml
control_pairs:
  - [lines, depth]
```

List a pair only after measuring it: two controls that each work alone can blur the
picture together. Two that both replace a wire besides the model's (the prompt,
say) are refused at load.

A scene's elements (see the `elements` tool) keep their pictures through these
controls. Without `follows`, a character follows the control named `character` and a
style the one named `style`, where the package has them, and a place goes by its
words. `follows` says it outright, with a strength where the control's own does not
suit (it must be a control that takes a strength):

```yaml
follows:
  character: {control: character}
  place: {control: lines, strength: 1.0}
  style: {control: style}
```

The character is chosen first, then the place, then the style, each only where it
makes one of `control_pairs` with those already in; the others go by their words.
A place whose control reads a second picture (`$second_image`, as krea2's
`character_in_place`) goes in with the character: that control takes the place's
picture and the character's as its second, in place of the character's own control.
With no character with a picture, the place goes by its words.

A kind's name is a key you choose, and nothing in the code checks that a control
called `pose` follows a pose. That is why the promise is written here: **use one of
these names only for a control that keeps this promise**, so the chat can ask any
model for the same thing. For something none of them describes (a normal map, a
colour layout), pick a new name and add its one-sentence promise to `_CONTROL_HELP`
in `src/arthouse/server.py`; without it the chat is told only that the control "follows
the earlier image".

`instruct` is the same contract under `operations`, with `max_pixels` in place of a
strength:

```yaml
operations:
  instruct:
    folder: loras
    file: mymodel-edit.safetensors
    max_pixels: 2100000               # the largest image it takes
    nodes: { ... }                    # `$image` is the earlier image, `$prompt` the instruction
```

It promises that what the written instruction says changes and the rest of the image
stays, with no area marked. A model that reads the instruction where it reads any
prompt uses no `$prompt` node: the instruction goes there anyway.

An `instruct` may also take a pose the user made on the mannequin of `edit_pose`:

```yaml
  instruct:
    # ... as above, and:
    pose:
      folder: model_patches
      file: mymodel-pose.safetensors
      strength: 1.0
      guide: mesh                     # the picture of the pose the piece reads
      nodes: { ... }                  # `$model` is the edit's own; `$image` is the guide
```

The page draws three guides: `line` (the outline of the mannequin), `mesh` (its shaded
body) and `openpose` (the coloured skeleton, hands included). `controls.pose` names one
too, with `people` when it follows more than one person. A piece with an `extract` that
makes a skeleton names `guide: openpose` and `extract: skeleton`: for a pose from the
mannequin the detector is left out, since the guide is already what it would make.
Without a `guide`, the piece never takes a pose from the mannequin. Measure which guide
it follows best before naming one.

### The rest of `model.yaml`

- `library`: ComfyUI folders the chat may list and pick from. `model` fills a param
  with one file; `lora` is a list of `{name, strength}` spliced on with `insert`.
- `variants`: other files of the same model (a smaller quantisation, say), each with
  the params and requirements that change with it. Name a variant after its file.
- `custom_nodes`: for each custom-node repository in `comfyforge.json`, the node types
  it provides, so `check_environment` can say what to install when one is missing.
- `model_folder`: for a model that comes as a folder of files, which its node takes by
  name (`{node, input, name, folder}`, with `folder` from ComfyUI's `models` on, such as
  `tts/VoxCPM/VoxCPM2`). In `comfyforge.json` each file is an entry with that folder as
  its `category`, a link at a fixed revision and its `sha256`. Put last the weight
  file the node looks for, so an install that stops halfway never looks whole to it. Leave out `.py` files: arthouse does not install them.
- `requirements: false` on a node of `comfyforge.json`: its `requirements.txt` is not
  installed. For a node that runs with what ComfyUI has, and whose list would change
  versions that others need.
- In a workflow's `params`, `type: audio` takes the audio another workflow made (one whose
  `output` says `type: audio`, and in `transcript` the param with the words it says).
  `min_seconds` and `max_seconds` limit it; `within: {param, spare}` asks for a clip long
  enough; `quoted_in` names the marks its words go between in the prompt;
  `transcript_slot` is where the words go in the workflow; `voice_sample: true` says the
  audio is the voice to speak in, so it also takes a character of the elements (`@Name`).
- `wires`, on an image, video or audio that may be left out: the links that change when it
  is given (`{"10.latent_image": "79.0"}`: that input then reads output 0 of node 79).
  Keep the nodes that serve it in the workflow file: they are not sent in a call without
  it. `models/h3` does this for `speech`.
- `references`, on a workflow: it makes the clip from the pictures of the elements its
  prompt names (`@Name`), with no start image. The workflow file holds no picture: for
  each one, arthouse adds a `loader` node linked to the `{i}` input of `into` (from 0), up
  to `max`, people first, then places, then objects. In the prompt a mention becomes
  `name` (`{n}` counts from 1), and `text` puts the lines of `define` and `keep` before or
  after the marks the chat writes; `keep` has a line for each kind of element, and a kind
  left out goes by its words. `needs` lists marks the prompt must have, `reserved`
  what the chat must not write, `listed` the words around a description that is a list of
  traits, `words_before` the
  field the words of an element without a picture go before. `models/h3_ref` is the
  example.
- `forms`, on a library kind whose files come in two forms that only the name tells apart:
  the words of the package's `own` form, of the `other`, and of files that are `both`, with
  the package that runs the other form (`both_in`).
- `suggestions`: starter prompts for a chat's empty screen.
- `gated`: the Hugging Face repositories (`owner/name`) of the package's files that
  ask each account to accept their terms. Without that the files never download;
  arthouse, comfyforge and the pod's log then point the person to the repository's
  page. A test checks that each one is the repository of a file in `comfyforge.json`.

## Check that it works

Loading validates the shape of a package. Whether a capability keeps its promise can
only be seen on a real ComfyUI with the model installed.

1. **Load.** Run the tests (`pytest`): they load every package under `models/`.
2. **Environment.** Call `check_environment` with `package` set to yours, against a
   ComfyUI that has the files of `comfyforge.json`. It reports missing files, missing
   node types and, for each capability, whether it can run.
3. **Each capability, by its promise.** Render a few images and look at them:

   | Capability | What to look at |
   |---|---|
   | `generate` | Every size of the list; each variant; with a LoRA if the package has `library.lora` |
   | `inpaint` | The marked area changes and the rest looks the same: no shift in colour, no visible seam |
   | `redraw` | Same composition; find the strength where details change and the subject does not |
   | `upscale` | Sharper, and the same face, hands and small objects. With an `upscaler`, compare a few models at 100%: some turn a faint pattern of the generator into texture. Without one, lower the strength until nothing changes |
   | `expand` | One side and two, from each size: no visible seam, no second subject in the new area; raise `max_pixels` only as far as that holds |
   | `cutout` | A picture this model makes, a character and a scene: the subject is whole, hair included, and nothing of the background is left |
   | `lines`, `depth`, `pose` | A source image and a prompt that asks for something different (another subject, another medium). What the kind promises stays; what it leaves free changes. Try the strength from low to high and keep the lowest that holds |
   | a drawing | A real drawing from `sketch`, thin and thick pen. Things land where they were drawn, and the drawn lines do not show in the image |
   | `instruct` | One instruction of each sort: a new colour, adding a thing, removing a thing, the background, the time of day, a person's expression. Then `upscale` of the result, and an image above `max_pixels` (it must be refused) |

   Use at least two seeds before trusting a value. Test with inherited LoRAs too: an
   edit of an image made with a style LoRA keeps that LoRA.
4. **Through a chat.** Ask in plain words for what each capability does, without
   naming it, and check that the chat picks the right tool and argument. The guide is
   what makes this work.

## Write down what was measured

Two places, for two readers:

- **`model.yaml`, as comments** next to each value: the machine and model file it was
  measured on, the range tried, what happens at each end, and what was tried and
  dropped. The next person to change the value reads this.
- **`guide.md`, as instructions**: what a capability does badly with this model and
  what to use instead ("removing a thing can come out half done: use `inpaint` on a
  marked area"). The chat reads this and steers the user accordingly.

A weakness that is written down is acceptable; one the chat walks into is not.

## Before it ships

- [ ] `pytest` passes and `ruff check` reports nothing new.
- [ ] `comfyforge.json` lists every file and custom node the package names, each
      custom node pinned to a commit.
- [ ] `custom_nodes` in `model.yaml` maps each of those repositories to its node types.
- [ ] Every declared capability was rendered on a real ComfyUI and looked at.
- [ ] Measured values and their limits are in `model.yaml`; weaknesses are in `guide.md`.
- [ ] The licence of the model and of each extra file is noted where the file is named.
- [ ] An image model has `choose` (`good_at`, `weak_at`, and `knows_by_name` when it
      knows characters by name), read against the other image models' lines. A video
      model has it only from a comparison with the others; its facts (sound, length,
      time) come from `timeline`.
- [ ] A video model whose workflows take a ready line (an `audio` parameter with `quoted_in`)
      has `timeline.speech`, the sentence that puts the line in a scene block's prompt, with
      `{who}` and `{text}`.
- [ ] `python -m arthouse.catalog` was run (it rewrites `models/index.json`) and the
      package has its row in the README's "Supported models" table.
- [ ] `status: tested`, once all of the above holds; `experimental` until then.
