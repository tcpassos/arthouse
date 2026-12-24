# Using a ComfyUI on the user's own computer

Use this path when the user wants to render locally, or when no cloud tools are
available. Nothing here costs money, so no price confirmation is needed, but the
downloads are large: say the total size before starting one.

## 1. Find the ComfyUI

Ask the user where ComfyUI is installed if you do not know. You need two things:

- the folder that contains `models/` (the ComfyUI base directory)
- the address it listens on, normally `http://127.0.0.1:8188`

Do not search the disk for it, and do not install ComfyUI yourself.

## 2. Download the models into it

When arthouse runs on the same computer with `ARTHOUSE_COMFYUI_MODELS_DIR` set to
ComfyUI's `models` folder, `install_package` downloads a package's model files and
custom nodes itself: call it without `confirm`, tell the user the size, and confirm only
after they agree. Otherwise, download the package's base config (the
`comfyforge_config` path from `check_environment`) with comfyforge:

```
npx --yes comfyforge@1 fetch <config> --out <ComfyUI base directory> --status
npx --yes comfyforge@1 fetch <config> --out <ComfyUI base directory>
```

`--status` first shows what is already there; the second command downloads only what
is missing. Files land in `models/<category>/`, where ComfyUI finds them.

A gated model needs `HF_TOKEN` in the user's environment, and a Civitai one needs
`CIVITAI_TOKEN`. Name the variable; never ask for the value in chat.

## 3. Custom nodes

`comfyforge fetch` downloads models and workflows, not custom nodes; `install_package`
and `install_node` do install them, when arthouse shares a disk with ComfyUI (with only
its models folder, `install_package` names the missing ones under `custom_nodes_to_add`,
for the user to add). Most of
what a package uses comes with ComfyUI itself; the few custom nodes it needs are the
`nodes` of its config, each a repository at a `ref`, sometimes only a `subdir` of it. A
package's custom nodes usually serve one way of following an image, not plain rendering:
leave them until `check_environment` (step 4) says one is missing.

## 4. Connect and prove it

The user starts ComfyUI. Then:

1. `connect` with the local address (or with no address, if it is the default).
2. `check_environment` until `ready` is true. A node type ComfyUI lacks is under
   `missing_node_types` (the render itself) or `controls_unavailable` (one way of
   following an image; plain renders still work). Do not guess what such a node is:
   `to_get_the_missing_nodes` says, for each, one of two things.
   - **It comes with ComfyUI.** The user's ComfyUI is older than the node. They update
     ComfyUI (the portable build has `update\update_comfyui.bat`) and restart it.
     Installing something will not help.
   - **A custom node provides it**, with its `url`, `ref` and `subdir`. Tell the user
     what it is and where it comes from, and ask before installing: it is someone
     else's code running on their machine. With their yes, install it with
     `install_node` when arthouse shares a disk with ComfyUI, or yourself with a
     shell on the machine that runs ComfyUI; otherwise give them these steps.
     1. Ask for the ComfyUI folder if you do not have it (never search the disk).
     2. Clone the repository at that `ref` and put it in `custom_nodes`. With a
        `subdir`, only that folder goes there (clone elsewhere, copy the folder),
        under a name of its own.
     3. If it has a `requirements.txt`, install it with ComfyUI's Python, not the
        system's: `python_embeded\python.exe -m pip install -r …` in the portable
        build, the venv's Python otherwise.
     4. The user restarts ComfyUI. Call `check_environment` again. If the type is
        still missing, the node failed to load: ComfyUI's log says why.
3. One test render, as in the main skill, before saying it is ready.

A render error that names a model file means that file is not in the folder ComfyUI
reads, or ComfyUI was started before the download finished: restart it.
