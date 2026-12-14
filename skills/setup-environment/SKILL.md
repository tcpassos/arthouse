---
name: setup-environment
description: Get a ComfyUI ready for arthouse to render with, and put it away afterwards. Use when the user asks to set up, prepare, start, launch, stop or shut down the image-generation environment or a GPU pod; when they want to add a model or LoRA to it; or when they ask for an image and arthouse's check_environment says no ComfyUI is ready.
---

# Set up the rendering environment

You get one ComfyUI into a state where arthouse can render with it: the model files
installed, the machine running, arthouse connected and a test render done. Then you hand
over to the `generate-image` skill. When the work is finished you put the machine away.

Three tools do the work. You only sequence them:

- **arthouse** (`check_environment`, `connect`, `render`) says what the model needs and
  whether a ComfyUI is ready.
- **comfyforge** (a CLI: `npx comfyforge ...`) turns a list of models into a published
  config that a cloud machine installs from.
- **Runpod's MCP tools** create, start, stop and terminate the cloud machine. If the
  Runpod plugin's own skills are available (`runpod-mcp`, `runpod-pod-deploy`), load
  them before the first Runpod call and follow their rules too.

If comfyforge or the Runpod tools are missing, say which one, and offer the local path
in [local.md](local.md).

## 1. Read the state before changing anything

Make these reads first, every time:

1. `check_environment`. Note `ready`, `comfyui_url`, and the `requirements` block
   (VRAM, disk sizes, and the path of the package's base comfyforge config). When it
   answers with a `packages` list instead (no ComfyUI yet, or none or several models
   installed), settle with the user which model the environment is for and call it
   again with `package` set to that name.
2. If the Runpod tools are present, list the pods. Only pods whose name starts with
   `arthouse-` are candidates.

Then take exactly one path:

| What you found | Path |
|---|---|
| `ready` is true | Nothing to set up. Say so and stop, unless the user wants a different model or extra files |
| A stopped `arthouse-` pod exists | **Ask the user** whether to start it, naming it and its price per hour. On a yes, step 5, **start** it. Its volume already holds the models |
| No usable pod, Runpod tools present | Steps 2 to 6, **create** one |
| The user wants their own computer, or there are no Runpod tools | [local.md](local.md) |

A pod you found by listing is not yours to touch until the user says so: the name
only makes it a candidate. Their yes to starting that pod is what makes it yours for
this conversation.

## 2. Find out what will be created

The base config installs the package's default model. Ask one question, and only if
the request leaves it open: does the user need anything beyond the default — another
model version, LoRAs, extra models? For each extra you need its download URL and the
ComfyUI folder it belongs in (`loras`, `diffusion_models`, `vae`, ...).

Do not ask about GPUs, disks or data centers. Those come from the reads.

## 3. Build and publish the config

Start from the package's base config (the `comfyforge_config` path from step 1):

```
npx --yes comfyforge@latest init --no-interactive --from <base config> -o <work dir>/config.json \
    --model "loras=<url>" --model "diffusion_models=<url>#<filename>"
npx --yes comfyforge@latest publish <work dir>/config.json --json
```

Always use the `npx --yes comfyforge@latest` form: it runs the published version and
does not depend on whatever is installed on the machine. With no extras, publish the
base config as it is. Keep the `url` and `expiresAt` from
the JSON output; the URL is what the machine installs from.

- Never put a token in a model URL. `publish` refuses a config that embeds one; do not
  pass `--allow-secrets`. A gated or private model needs `HF_TOKEN` or `CIVITAI_TOKEN`
  set on the machine by the user.
- Add the size of the extras to the volume size from `requirements`.

## 4. Choose the machine and get a yes

Read GPU stock and price for pods now; never quote a price from memory. Stock and
price differ between Runpod's two clouds, and a read covers one cloud at a time, so
read **both** (`SECURE` and `COMMUNITY`), each with the image's CUDA floor (see
[troubleshooting.md](troubleshooting.md) for the image tags). Quote each price from the
read of the cloud you would create in.

Pick the cheapest GPU in stock, across both clouds, with at least `min_vram_gb` of
VRAM. If no GPU that fits has CUDA 13 stock in either cloud, tell the user and stop. That number is a size the model was verified to run on, so a card of exactly
that size is fine. Offer one step up as the alternative.

Then show the user, in one message: the GPU and its cloud, its price per hour, the two
disk sizes, the data center when the read gives one, and their account balance.
**Create or start nothing until they say yes.** Starting a stopped pod bills the same
hourly rate as a new one, so it needs the same yes. This holds even when they asked
for the environment in the first place: the request is not the approval of a price
they have not seen.

The one case where you need not ask again: the user's own message already approved a
specific pod at a specific price, and your read shows that same pod and price. Say the
price you read and go ahead.

## 5. Create or start, then wait for ComfyUI

**Create** with:

- name `arthouse-<model>` (add a short suffix if that name is taken)
- image `tcpassos/comfyui-cloud:latest`, CUDA floor 13.0
- env `CONFIG_URL` = the published URL, and `INSTALL_SAGE=false` unless the user's
  workflow needs SageAttention
- env `COMFYUI_TOKEN` = the literal text `{{ RUNPOD_SECRET_comfyui_token }}`. Runpod
  puts the user's secret in its place when the pod starts, so the token never passes
  through you. See "ComfyUI's token" below for what the user sets up once
- port `8188/http` only
- container disk and a persistent volume at `/workspace`, sized from step 3
- the temporary entrypoint workaround from [troubleshooting.md](troubleshooting.md),
  while it is still listed there as needed

**Start** a stopped pod with the start action instead. If the start is refused because
the GPU is gone, tell the user and offer to create a new pod; do not delete the old one.

### ComfyUI's token (Runpod pods)

This part is for the Runpod pod you create here. A ComfyUI on the user's own computer
([local.md](local.md)) has no token. A machine the user runs elsewhere (another GPU
provider, their own server) with the `tcpassos/comfyui-cloud` image asks for a token
too: there the user sets `COMFYUI_TOKEN` in that machine's environment, or reads the one
it generated (`/workspace/.comfyui-token`, or the link in its container log), and puts
the same value in `ARTHOUSE_COMFYUI_AUTH`. They do that themselves; you only call
`connect` with the address they give you.

The image's ComfyUI port answers only requests that carry its token; without it, every
call gets HTTP 401. arthouse sends it from `ARTHOUSE_COMFYUI_AUTH`, and the pod takes it
from the Runpod secret above, so both must hold the same value. Before the first
create, read `comfyui_auth` in `check_environment`:

- `set`: go ahead. The user set this up before. It says arthouse has a token, not that
  the Runpod secret exists: a pod whose secret is missing stops at boot with "Runpod
  did not find that secret" in its container log.
- `not set`: stop before creating and tell the user what to do once, in their own
  tools, never in chat: create a token (any random string of at least 20 characters
  of `A-Z a-z 0-9 _ -`), save it as a Runpod secret named `comfyui_token`, and set
  `ARTHOUSE_COMFYUI_AUTH` to `Bearer <that token>` in arthouse's MCP configuration,
  then restart the MCP client. Do not generate, read or repeat the value yourself.
- If the user would rather not, a pod with env `COMFYUI_AUTH_MODE=off` needs no token,
  but then anyone who has its address can run code on it. Create one only when the
  user says so after you have said that.

The pod's address is `https://<pod id>-8188.proxy.runpod.net`. Call `connect` with it
straight away. Then wait by calling `check_environment` with `wait_seconds: 90`, again
and again, until `ready` is true. Each call holds for up to 90 seconds, so no other
waiting or polling command is needed. A pod that reports RUNNING is not a ComfyUI that
is up: the first boot pulls the image and downloads the models, typically 3 to 6
minutes.

- Wait with patience, not with a second pod. Never create another machine because the
  first is slow.
- After about seven calls (ten minutes) without `ready`, read the pod's **container**
  logs, find the failing line, and use [troubleshooting.md](troubleshooting.md). Ask
  for the container source only: the system source is image-pull noise. Container logs
  do not exist until the image has been pulled, so an empty or timed-out read in the
  first minutes is normal. Report the cause you found; do not guess.

## 6. Prove it, then hand over

Render one test image with `render` and look at it: a trivial subject (a single
object on a table), the default size, no other params. Its only job is to show that
the models load and an image comes back. Only then tell the user the environment is
ready, with:

- the pod id and name, the GPU, and the price per hour that is now running
- the ComfyUI address. To open it in a browser the user adds `?token=<their token>`
  once; the browser remembers it. Say so; do not print the token yourself. With `COMFYUI_AUTH_MODE=off`, say that the
  address is public and unauthenticated while the pod is on
- what to do next: ask for an image

From here the `generate-image` skill takes over.

## 7. Put it away

When the user says they are done, offer the three states and what each one means,
then do the one they choose and confirm it with a fresh read. If they already said
which state they want ("stop it when you finish"), do that one, confirm it with a
read, and state its consequence from the table; do not offer the menu.

| State | GPU charge | Models on the volume | Coming back |
|---|---|---|---|
| Keep running | continues | kept | immediate |
| Stop | ends | kept, disk still billed at the stopped rate | start it; may fail if the GPU was taken |
| Terminate | ends | **deleted** | create again, models download again |

After a stop or terminate, call `connect` with no address so arthouse returns to its
default ComfyUI.

A stopped pod's disk keeps being billed. Quote that rate only if a read gave it to
you; otherwise say that it is billed and that you did not read the rate.

If you created or started a pod in this conversation and the conversation is ending
without the user choosing, say plainly that it is still running and what it costs per
hour. Never leave that unsaid.

## Rules that always hold

- Stop, start, change or terminate only a pod you created in this conversation, one
  the user named, or one the user agreed to when you asked about it. A pod you merely
  found by listing is a candidate to ask about, whatever its name.
- Every create and every start needs the user's yes to the quoted price.
- Never ask for a token, key or password in chat, and never print one. If a credential
  is missing, name the environment variable the user must set.
- Connect only to an address the user gave you or to a machine started for them in
  this conversation.
- State what you verified and what you did not. "Ready" means a test image rendered.
