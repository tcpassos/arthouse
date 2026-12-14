# Troubleshooting the environment

Each entry is a failure that actually happened, with its cause. Match on the evidence
(a log line, an HTTP status), not on a guess.

## Image tags and CUDA

Use `tcpassos/comfyui-cloud:latest` and always request CUDA 13.0 as the floor. An
image on a host with an older driver aborts in its own pre-flight check; create the pod
again on another machine.

Never offer `tcpassos/comfyui-cloud:cu128`. It is retired: frozen on an old ComfyUI
where Anima models generate noise. When no GPU that fits has CUDA 13 stock in either
cloud, tell the user that and stop, rather than falling back to it.

## The container restarts in a loop

**Evidence:** the container log repeats

```
[FATAL tini] exec /usr/local/bin/comfy-entrypoint failed: No such file or directory
```

**Cause:** the image was built with Windows line endings in its entrypoint script, so
the kernel cannot find the interpreter named on the first line.

**Temporary workaround, still needed** until a rebuilt image is published: create the
pod with this start command (the pod's `args` field), which strips the carriage returns
and then runs the real entrypoint:

```json
{"entrypoint":["/bin/bash","-c"],"cmd":["sed -i 's/\\r$//' /usr/local/bin/comfy-entrypoint && exec /usr/local/bin/comfy-entrypoint"]}
```

It is harmless on a fixed image, so apply it on every create while this section says
"still needed". If a pod was created without it, update the pod's `args` to this value;
it restarts and boots normally. Remove this section once the fixed image is published.

## The address answers 401

**Evidence:** `connect` or `check_environment` reports that ComfyUI answered HTTP 401.

**Cause:** the machine runs the `tcpassos/comfyui-cloud` image, which asks for a token,
and arthouse sent none, or a different one. `comfyui_auth` says which: `not set` means
`ARTHOUSE_COMFYUI_AUTH` is missing; `set` means the value differs from the machine's
`COMFYUI_TOKEN`, or the machine had none and generated its own (kept in
`/workspace/.comfyui-token` there). On a Runpod pod created by this skill, the Runpod
secret `comfyui_token` was probably changed; a secret that does not exist does not get
this far, the pod stops at boot with "Runpod did not find that secret" in its container
log. Tell the user which one it is and that the two must match (see "ComfyUI's token" in
[SKILL.md](SKILL.md)). Never ask for either value in chat.

## The address answers 404 or 502

**Evidence:** `connect` or `check_environment` reports that ComfyUI answered HTTP 404
or 502 to `/system_stats`.

**Cause:** the proxy is up but ComfyUI is not listening yet. On a first boot it is
still downloading models. Wait and call `check_environment` again. If it lasts more
than about ten minutes, read the container log: a restart loop (above) and a failed
download both look like this from outside.

## A model download fails on the pod

**Evidence:** the container log shows a 401 or 403 from huggingface.co or civitai.com,
or a file that is a few kilobytes of HTML.

**Cause:** the model is gated or private and the machine has no token. The user must
set `HF_TOKEN` or `CIVITAI_TOKEN` on the pod. Tell them which; do not ask for the value.

## ComfyUI is up but a render is rejected

**Evidence:** `render` returns `ComfyRejected` naming a node and a file, such as
`unet_name: '...' not in [...]`.

**Cause:** the workflow asks for a model file that is not installed. Either the config
did not list it, or the `model` param names a version that was not downloaded. Compare
the file name in the error with the published config.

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

## Disk full

**Evidence:** the container log shows `Disk quota exceeded`, or `curl: (23) Failure
writing output`.

**Cause:** the volume is smaller than the models. Size it as the `requirements` volume
plus the extras, with headroom. A volume cannot be grown from here: the user resizes
it in the Runpod console, or a new pod is created with a larger one.
