"""The check of a new ComfyUI version (scripts/check_comfyui.py), without a ComfyUI."""
import importlib.util
import sys
from pathlib import Path

import httpx
import pytest

from arthouse import modelpkg

PATH = Path(__file__).resolve().parent.parent / "scripts" / "check_comfyui.py"
spec = importlib.util.spec_from_file_location("check_comfyui", PATH)
check = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = check  # its dataclass looks its module up
spec.loader.exec_module(check)

INFO = {
    "Loader": {"input": {"required": {"file": [["other.safetensors"]]}}},
    "Sampler": {"input": {"required": {"model": ["MODEL"], "name": [["euler", "heun"]]},
                          "optional": {"device": ["COMBO", {"options": ["cpu"]}],
                                       "values": ["AUTOGROW", {}]}}},
    "LoadImage": {"input": {"required": {"image": [["here.png"]]}}},
    "Save": {"input": {"required": {"images": ["IMAGE"]}}, "output_node": True},
}


def graph(**inputs):
    return {"1": {"class_type": "Loader", "inputs": {"file": "wanted.safetensors"}},
            "2": {"class_type": "Sampler", "inputs": {"model": ["1", 0], "name": "euler", **inputs}},
            "3": {"class_type": "Save", "inputs": {"images": ["2", 0]}}}


def test_every_package_gives_its_graphs():
    packages = [modelpkg.load_package(check.MODELS / name)
                for name in modelpkg.list_packages(check.MODELS)]
    names = [case.name for case in check.cases(packages)]
    assert len(names) == len(set(names))
    for pkg in packages:
        assert {f"{pkg.name}.{name}" for name in pkg.workflows()} <= set(names)
        assert {f"{pkg.name} control {kind}" for kind in pkg.controls} <= set(names)
    assert {"anima.generate", "krea2 edit instruct", "area sam3",
            "wan22.image_to_video (single file)"} <= set(names)
    assert all(name in {pkg.name for pkg in packages} for name, _ in check.RUNS)


def test_a_missing_file_is_no_misfit():
    assert check.misfits(graph(**{"values.a": 1}), INFO, gpu=True) == []


@pytest.mark.parametrize("inputs, said", [
    ({"name": "gone"}, "Sampler.name does not offer 'gone'"),
    ({"renamed": 1}, "Sampler has no input renamed"),
    ({"values.a": 1, "vals.a": 1}, "Sampler has no input vals.a"),
    ({"device": "cuda"}, "Sampler.device does not offer 'cuda'"),
])
def test_what_was_renamed_is_told(inputs, said):
    assert check.misfits(graph(**inputs), INFO, gpu=True) == [said]


def test_the_gpu_is_not_asked_of_a_comfyui_without_one():
    assert check.misfits(graph(device="cuda"), INFO, gpu=False) == []


def test_a_node_that_is_gone_is_told():
    info = {name: about for name, about in INFO.items() if name != "Sampler"}
    assert check.misfits(graph(), info, gpu=True) == ["node type Sampler does not exist"]


def test_an_input_that_became_required_is_told():
    info = {**INFO, "Save": {"input": {"required": {"images": ["IMAGE"], "quality": ["INT"]}},
                             "output_node": True}}
    assert check.misfits(graph(), info, gpu=True) == ["Save now needs quality"]


REFUSED = """{"error": {"message": "no"}, "node_errors": {"1": {"class_type": "Loader",
    "errors": [{"message": "m", "extra_info": {"input_name": "file"}}]}}}"""


@pytest.mark.parametrize("status, body, said", [
    (400, REFUSED, []),
    (200, '{"prompt_id": "p1", "node_errors": {}}', ["ComfyUI accepted it without its files"]),
    (500, "<html>", ["ComfyUI did not validate it (JSONDecodeError)"]),
])
@pytest.mark.asyncio
async def test_what_comfyui_answers_to_a_graph_that_cannot_start(status, body, said):
    cancelled = []

    class Client:
        base_url = "http://comfyui"

        async def cancel(self, prompt_id):
            cancelled.append(prompt_id)

    def answer(request):
        assert request.url.path == "/api/prompt"
        return httpx.Response(status, text=body)

    transport = httpx.MockTransport(answer)
    async with httpx.AsyncClient(transport=transport) as http:
        assert await check.validate(Client(), http, graph(), gpu=False) == said
    assert cancelled == (["p1"] if status == 200 else [])


def test_only_a_graph_that_cannot_run_is_sent():
    assert check.cannot_start(graph(), INFO)
    here = graph()
    here["1"]["inputs"]["file"] = "other.safetensors"
    assert not check.cannot_start(here, INFO)
    # A value that is not listed is no proof: a node may take it all the same.
    here["2"]["inputs"]["name"] = "gone"
    assert not check.cannot_start(here, INFO)
    # One output that could run is enough to hold the graph back.
    two = graph()
    two["4"] = {"class_type": "LoadImage", "inputs": {"image": "here.png"}}
    two["5"] = {"class_type": "Save", "inputs": {"images": ["4", 0]}}
    assert not check.cannot_start(two, INFO)
    two["4"]["inputs"]["image"] = check.ABSENT
    assert check.cannot_start(two, INFO)
    # Nor is an absent file, where ComfyUI does not look a value up.
    free = {**INFO, "Loader": {"input": {"required": {"file": ["STRING"]}}}}
    assert not check.cannot_start(graph(), free)


def test_what_comfyui_refuses_other_than_absent_files():
    def error(name, details):
        return {"message": "Value not in list", "details": details,
                "extra_info": {"input_name": name}}

    answer = {"error": {"message": "Prompt outputs failed validation"}, "node_errors": {
        "1": {"class_type": "Loader", "errors": [error("file", "file: wanted")]},
        "2": {"class_type": "Sampler", "errors": [error("name", "name: 'gone'")]}}}
    assert check.refusals(graph(name="gone"), answer, gpu=False) == [
        "Sampler: Value not in list: name: 'gone'"]
    del answer["node_errors"]["2"]
    assert check.refusals(graph(), answer, gpu=False) == []
    assert check.refusals(graph(), {"error": {"message": "no outputs"}}, gpu=False) == ["no outputs"]


def test_the_clip_it_runs_has_picture_and_sound():
    import io

    import av

    with av.open(io.BytesIO(check.clip())) as made:
        assert made.streams.video and made.streams.audio
        assert sum(1 for _ in made.decode(video=0)) == 32
