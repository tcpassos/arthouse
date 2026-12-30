# Troubleshooting the environment

Each entry is a failure that actually happened, with its cause. Match on the evidence
(a log line, an HTTP status), not on a guess.

## The address answers 401

**Evidence:** `connect` or `check_environment` reports that ComfyUI answered HTTP 401.

**Cause:** the machine runs the `tcpassos/comfyui-cloud` image, which asks for a token,
and arthouse sent none, or a different one. `comfyui_auth` says which: `not set` means
`ARTHOUSE_COMFYUI_AUTH` is missing; `set` means the value differs from the machine's
`COMFYUI_TOKEN`, or the machine had none and generated its own (kept in
`/workspace/.comfyui-token` there). On a pod made by the comfyforge plugin, the token
comes from the Runpod secret `comfyui_token`, which was probably changed. Tell the user
which one it is and that the two must match. Never ask for either value in chat.

## The address answers 404 or 502

**Evidence:** `connect` or `check_environment` reports that ComfyUI answered HTTP 404
or 502 to `/api/system_stats`.

**Cause:** the proxy is up but ComfyUI is not listening yet. On a first boot it is
still downloading models. Wait and call `check_environment` again. If it lasts more
than about ten minutes, the machine itself has a problem: on a pod made by the
comfyforge plugin, its `deploy-comfyui` skill reads the pod's logs.

## ComfyUI is up but a render is rejected

**Evidence:** `render` returns `ComfyRejected` naming a node and a file, such as
`unet_name: '...' not in [...]`.

**Cause:** the workflow asks for a model file that is not installed. Either the config
did not list it, or the `model` param names a version that was not downloaded. Compare
the file name in the error with what `check_environment` lists for the package, or
with the machine's config.

## A render is rejected for a node ComfyUI does not have

**Evidence:** `render` returns `ComfyRejected` saying a node type does not exist, or
`check_environment` lists it under `missing_node_types` or `controls_unavailable`.

**Cause:** either ComfyUI is older than a node of its own, or a custom node is not
installed (or failed to load). The name does not tell which: read
`to_get_the_missing_nodes` in `check_environment`, and follow step 4 of
[local.md](local.md) for a machine of the user's. On a pod, the image installs the
config's custom nodes when it starts; a node of ComfyUI's own that is missing there
means the image is old.

## A render finishes with no image

**Evidence:** the generation fails with "ComfyUI finished but reported no image".

**Cause:** ComfyUI reused a cached result because prompt, seed and params were all
identical to the previous run. Change the seed.
