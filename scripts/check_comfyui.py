"""Check that a running ComfyUI still fits what arthouse sends it.

    uv run python scripts/check_comfyui.py http://localhost:8188 [--token TOKEN]

For a new ComfyUI version, before it reaches anyone. It needs the custom nodes of the
packages, but no model file and no GPU:

1. Every graph arthouse can build is compared with the nodes ComfyUI has: a node type
   that is gone, an input or a listed value that was renamed.
2. ComfyUI validates each of those graphs itself. Only the ones that cannot start are
   sent, because they name a file that is not there; a graph that could run is left out.
3. The workflows that need no model (`video.trim` and `video.join`) run to the end on a
   short clip made here.

It says nothing about the pictures: those need a GPU and the models. Exits with 1 when
something does not fit.
"""
from __future__ import annotations

import argparse
import asyncio
import io
import os
import sys
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import av
import httpx
from PIL import Image

from arthouse import modelpkg
from arthouse.render import areas, control, edit, generate, slots, workflow
from arthouse.render.client import ComfyClient, ComfyError

MODELS = Path(__file__).resolve().parent.parent / "models"
#: Stands for every picture, video and sound: no ComfyUI has it, so a graph that reads
#: one is refused instead of run.
ABSENT = "arthouse-check-absent"
LORA = "arthouse-check-absent.safetensors"
MODEL_SUFFIXES = (".safetensors", ".gguf", ".pt", ".pth", ".ckpt", ".onnx", ".bin")
#: The workflows that need no model file, run for real.
RUNS = (("video", "trim"), ("video", "join"))
RUN_TIMEOUT = 120
#: Values only a ComfyUI with a GPU offers.
GPU_ONLY = ("cuda",)


@dataclass
class Case:
    """One graph arthouse sends. `also` is the same graph with one listed value changed:
    those are compared with the nodes, and not sent."""
    name: str
    graph: dict
    also: list[tuple[str, dict]] = field(default_factory=list)


def _others(params: dict[str, modelpkg.ParamSpec]) -> Iterator[tuple[str, Any]]:
    """Each value a caller may choose for a param instead of its default."""
    for name, spec in params.items():
        for value in spec.allowed or ():
            if value != spec.default:
                yield name, value


def _workflow_cases(pkg: modelpkg.ModelPackage) -> Iterator[Case]:
    for name in pkg.workflows():
        specs = workflow.inputs_of(pkg, name)
        files = {key: ABSENT for key, spec in specs.items() if spec.type in workflow.MEDIA}
        values = {key: spec.default for key, spec in specs.items() if spec.default is not None}
        values |= files
        values |= {key: [{"name": LORA, "strength": 1.0}] for key in workflow.stacks_of(pkg)}

        def built(changed: dict, name: str = name, files: dict = files,
                  values: dict = values) -> dict:
            return workflow.build(pkg, name, {**values, **changed}, files, whole=True)

        yield Case(f"{pkg.name}.{name}{' (single file)' if pkg.form == 'single' else ''}",
                   built({}),
                   [(f"{key}={value}", built({key: value})) for key, value in _others(specs)
                    if workflow.runs_with(pkg, name, key, value)])


def _image_cases(pkg: modelpkg.ModelPackage) -> Iterator[Case]:
    if generate.OPERATION not in pkg.operations:
        return
    operation = pkg.operation(generate.OPERATION)
    stacks = {entry.param: [{"name": LORA}] for entry in pkg.library.values()
              if entry.insert is not None}

    def built(**params: Any) -> dict:
        return generate.build_graph(pkg, prompt="a cat", seed=1, params=params)[0]

    yield Case(f"{pkg.name}.generate", built(**stacks),
               [(f"{key}={value}", built(**{key: value}))
                for key, value in _others(operation.params)])
    size = next(iter(operation.sizes.values()))
    for kind, spec in pkg.controls.items():
        graph = built()
        control.apply(graph, spec, ABSENT, spec.strength, operation=operation,
                      second_name=ABSENT if control.second(spec) else None)
        yield Case(f"{pkg.name} control {kind}", graph)
    for kind, spec in pkg.edits().items():
        graph = built()
        edit.apply(graph, operation.anchors, kind, ABSENT, spec.strength,
                   (spec.upscaler.file, size) if spec.upscaler else None)
        yield Case(f"{pkg.name} edit {kind}", graph)
    if (wider := pkg.expand()) is not None:
        graph = built()
        edit.apply(graph, operation.anchors, modelpkg.EXPAND, ABSENT, wider.strength)
        yield Case(f"{pkg.name} edit expand", graph)
    if (told := pkg.instruct()) is not None:
        graph = built()
        edit.instruct(graph, operation, told, ABSENT, "make it night", size)
        yield Case(f"{pkg.name} edit instruct", graph)
    if (cut := pkg.cutout()) is not None:
        yield Case(f"{pkg.name} edit cutout", edit.cutout_graph(ABSENT, cut.file))
    if "upscale" in pkg.edits() and (upscaler := pkg.edit("upscale").upscaler):
        yield Case(f"{pkg.name} upscale alone", edit.upscale_graph(ABSENT, upscaler.file, size))


def _area_cases() -> Iterator[Case]:
    files = {"sam3": areas.SAM3_FILE, "face": f"bbox/{areas.FACE_MODEL}",
             "nsfw": f"segm/{areas.NSFW_MODEL}"}
    for word in ("hand", "face", "nipple"):
        found_by = areas.route(word, files)
        yield Case(f"area {found_by.detector}", areas.graph(found_by, ABSENT, files))


def cases(packages: list[modelpkg.ModelPackage]) -> Iterator[Case]:
    """Every graph arthouse sends for these packages."""
    for pkg in packages:
        yield from _workflow_cases(pkg)
        if any(op.single for op in pkg.workflows().values()):
            yield from _workflow_cases(pkg.single_form())
        yield from _image_cases(pkg)
    yield from _area_cases()


def is_absent_file(value: Any) -> bool:
    """Whether a value names a file this check does not expect to be there."""
    return isinstance(value, str) and (value == ABSENT or value.lower().endswith(MODEL_SUFFIXES))


def misfits(graph: dict, object_info: dict[str, Any], gpu: bool) -> list[str]:
    """What in `graph` these nodes do not take, other than files that are not there."""
    lacking = workflow.lacking(graph, object_info)
    found = [f"node type {name} does not exist" for name in lacking.get("node_types", [])]
    found += [f"{one['node']}.{one['input']} does not offer {one['value']!r}"
              for one in lacking.get("values", [])
              if not is_absent_file(one["value"]) and (gpu or one["value"] not in GPU_ONLY)]
    for node in graph.values():
        about = object_info.get(node["class_type"])
        if about is None:
            continue
        declared = {name for group in about["input"].values() for name in group}
        # ComfyUI ignores an input it does not know. One that grows is named after its
        # group: "values.a" belongs to "values".
        given = {part for name in node.get("inputs") or {} for part in (name, name.partition(".")[0])}
        found += [f"{node['class_type']} has no input {name}" for name in node.get("inputs") or {}
                  if name not in declared and name.partition(".")[0] not in declared]
        found += [f"{node['class_type']} now needs {name}"
                  for name in about["input"].get("required") or {} if name not in given]
    return sorted(set(found))


def cannot_start(graph: dict, object_info: dict[str, Any]) -> bool:
    """Whether every output of `graph` needs a file that is not there, so that sending it
    only gets ComfyUI's validation. For a graph with no `misfits`: ComfyUI does not follow
    a link into an input it does not know."""
    missing = {(one["node"], one["input"], one["value"])
               for one in workflow.lacking(graph, object_info).get("values", [])
               if is_absent_file(one["value"])}
    absent = {id_ for id_, node in graph.items()
              if any((node["class_type"], name, value) in missing
                     for name, value in (node.get("inputs") or {}).items()
                     if isinstance(value, str))}
    outputs = [id_ for id_, node in graph.items()
               if (object_info.get(node["class_type"]) or {}).get("output_node")]
    return bool(outputs) and all(slots.reached(graph, id_) & absent for id_ in outputs)


def refusals(graph: dict, answer: dict[str, Any], gpu: bool) -> list[str]:
    """What ComfyUI's validation has against `graph`, other than files that are not there."""
    found = []
    for id_, about in (answer.get("node_errors") or {}).items():
        for error in about.get("errors") or []:
            name = (error.get("extra_info") or {}).get("input_name")
            value = (graph.get(id_, {}).get("inputs") or {}).get(name)
            if is_absent_file(value) or (not gpu and value in GPU_ONLY):
                continue
            found.append(f"{about.get('class_type')}: {error.get('message')}: "
                         f"{error.get('details')}")
    error = answer.get("error")
    if not answer.get("node_errors") and error:
        found.append(str(error.get("message") if isinstance(error, dict) else error))
    return sorted(set(found))


async def validate(client: ComfyClient, http: httpx.AsyncClient, graph: dict,
                   gpu: bool) -> list[str]:
    """What ComfyUI itself has against a graph that cannot start."""
    try:
        response = await http.post(f"{client.base_url}/api/prompt", json={"prompt": graph})
        answer = response.json()
    except (httpx.HTTPError, ValueError) as exc:
        return [f"ComfyUI did not validate it ({type(exc).__name__})"]
    if answer.get("prompt_id"):
        await client.cancel(answer["prompt_id"])
        return ["ComfyUI accepted it without its files"]
    return refusals(graph, answer, gpu)


def clip() -> bytes:
    """Two seconds of video with sound."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "clip.mp4"
        with av.open(str(path), "w") as out:
            video = out.add_stream("libx264", rate=16)
            codec = video.codec_context
            codec.width, codec.height, codec.pix_fmt = 320, 192, "yuv420p"
            audio = out.add_stream("aac", rate=44100, layout="mono")
            for index in range(32):
                picture = Image.new("RGB", (320, 192), (index * 8, 80, 160))
                out.mux(video.encode(av.VideoFrame.from_image(picture)))
            out.mux(video.encode())
            for index in range(2 * 44100 // 1024):
                sound = av.AudioFrame(format="fltp", layout="mono", samples=1024)
                sound.planes[0].update(bytes(sound.planes[0].buffer_size))
                sound.sample_rate, sound.pts = 44100, index * 1024
                out.mux(audio.encode(sound))
            out.mux(audio.encode())
        return path.read_bytes()


async def run(client: ComfyClient, pkg: modelpkg.ModelPackage, name: str, data: bytes) -> None:
    """Run one workflow that needs no model, and open the video it makes."""
    file = await client.upload_image("arthouse-check.mp4", data, content_type="video/mp4")
    specs = workflow.inputs_of(pkg, name)
    files = {key: file for key, spec in specs.items() if spec.type in workflow.MEDIA}
    values = {key: spec.default for key, spec in specs.items() if spec.default is not None}
    prompt = await client.submit(workflow.build(pkg, name, {**values, **files}, files))
    entry = await client.wait(prompt, timeout=RUN_TIMEOUT)
    made = [one for node in entry["outputs"].values() for group in node.values()
            if isinstance(group, list) for one in group
            if isinstance(one, dict) and str(one.get("filename", "")).endswith(".mp4")]
    if not made:
        raise ValueError("it made no video")
    with av.open(io.BytesIO(await client.download(made[0]))) as video:
        if not sum(1 for _ in video.decode(video=0)):
            raise ValueError("the video has no frame")


async def check(url: str, token: str = "") -> int:
    """Print what does not fit, and return how many things."""
    packages = [modelpkg.load_package(MODELS / name) for name in modelpkg.list_packages(MODELS)]
    auth = f"Bearer {token}" if token else ""
    client = ComfyClient(url, auth=auth)
    stats = await client.system_stats()
    gpu = any(device.get("type") != "cpu" for device in stats.get("devices") or [])
    print(f"ComfyUI {stats['system'].get('comfyui_version')}, "
          f"{'with' if gpu else 'without'} a GPU")
    object_info = await client.object_info()
    problems = validated = 0
    unsent = []
    async with httpx.AsyncClient(headers={"Authorization": auth} if auth else {},
                                 timeout=60) as http:
        found_cases = list(cases(packages))
        for case in found_cases:
            found = misfits(case.graph, object_info, gpu)
            for label, graph in case.also:
                found += [f"{one} ({label})" for one in misfits(graph, object_info, gpu)
                          if one not in found]
            if not found and cannot_start(case.graph, object_info):
                found = await validate(client, http, case.graph, gpu)
                validated += 1
            elif not found:
                unsent.append(case.name)
            problems += len(found)
            for one in found:
                print(f"FAIL {case.name}: {one}")
    print(f"{len(found_cases)} graphs compared with the nodes, {validated} validated by ComfyUI")
    if unsent:
        print(f"Not sent, they could run: {', '.join(unsent)}")
    data = clip()
    for package, name in RUNS:
        pkg = next(one for one in packages if one.name == package)
        try:
            await run(client, pkg, name, data)
            print(f"{package}.{name} ran")
        except (ComfyError, ValueError, av.FFmpegError) as exc:
            problems += 1
            print(f"FAIL {package}.{name}: {exc}")
    print("Everything fits" if not problems else f"{problems} problem(s)")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument("url", help="where ComfyUI answers, such as http://localhost:8188")
    parser.add_argument("--token", default=os.environ.get("COMFYUI_TOKEN", ""),
                        help="its access token (default: COMFYUI_TOKEN)")
    args = parser.parse_args()
    try:
        return 1 if asyncio.run(check(args.url, args.token)) else 0
    except ComfyError as exc:
        print(f"FAIL {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
