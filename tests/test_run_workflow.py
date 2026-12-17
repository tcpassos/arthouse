"""`run_workflow` against a fake ComfyUI: the refusals, a run, a slow run, a lost one."""
from __future__ import annotations

import asyncio
import io
import json
import time

import httpx
import pytest
from PIL import Image

from arthouse import server
from arthouse.render import generate as gen_mod
from arthouse.render.client import ComfyClient
from tests.test_workflows import I2V, MANIFEST, SMOOTH

URL = "http://comfy.test"
pytestmark = pytest.mark.asyncio


class Comfy:
    """ComfyUI's routes, as far as a workflow run uses them."""

    #: What /view serves: not a real video unless a test puts one here.
    video = b"\x00\x00\x00\x18ftypmp42"

    def __init__(self):
        #: The node types it has, with the inputs that are a list of options.
        self.nodes = {
            "Loader": {"unet_name": [["hi.safetensors", "lo"], {}]},
            "Text": {}, "Sampler": {}, "Length": {}, "SaveVideo": {},
            "LoadImage": {"image": [["a.png"], {"image_upload": True}]},
            "LoadVideo": {"file": ["COMBO", {"options": ["a.mp4"]}]},
        }
        self.argv = ["main.py", "--use-sage-attention"]
        self.uploads: list[str] = []
        self.graphs: list[dict] = []
        self.state = "done"  # what /history and /queue say of the prompt
        self.history_reads = 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/object_info":
            return httpx.Response(200, json={
                name: {"input": {"required": inputs}} for name, inputs in self.nodes.items()})
        if path == "/system_stats":
            return httpx.Response(200, json={"system": {"argv": self.argv}, "devices": []})
        if path.startswith("/models/"):
            return httpx.Response(200, json=[])
        if path == "/upload/image":
            name = request.content.split(b'filename="')[1].split(b'"')[0].decode()
            self.uploads.append(name)
            return httpx.Response(200, json={"name": name, "subfolder": ""})
        if path == "/prompt":
            self.graphs.append(json.loads(request.content)["prompt"])
            return httpx.Response(200, json={"prompt_id": "p1"})
        if path.startswith("/history/"):
            self.history_reads += 1
            if self.state == "silent":
                raise httpx.ReadTimeout("loading a model", request=request)
            if self.state != "done":
                return httpx.Response(200, json={})
            return httpx.Response(200, json={"p1": {
                "status": {"completed": True, "status_str": "success"},
                "outputs": {"9": {"images": [{"filename": "clip_00001_.mp4", "subfolder": "video",
                                              "type": "output"}], "animated": [True]}}}})
        if path == "/queue":
            running = [[0, "p1", {}, {}, []]] if self.state == "running" else []
            return httpx.Response(200, json={"queue_running": running, "queue_pending": []})
        if path == "/view":
            return httpx.Response(200, content=self.video)
        return httpx.Response(404)


@pytest.fixture
def comfy(monkeypatch, tmp_path):
    root = tmp_path / "models" / "clips"
    root.mkdir(parents=True)
    (root / "model.yaml").write_text(MANIFEST, encoding="utf-8")
    (root / "guide.md").write_text("# Clips guide.", encoding="utf-8")
    (root / "i2v.json").write_text(json.dumps(I2V), encoding="utf-8")
    (root / "smooth.json").write_text(json.dumps(SMOOTH), encoding="utf-8")
    monkeypatch.setenv("ARTHOUSE_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("ARTHOUSE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("ARTHOUSE_RENDER_WAIT", "0.2")
    monkeypatch.setattr(server, "_settings", None)
    monkeypatch.setattr(server, "_packages", None)
    fake = Comfy()
    client = lambda *_: ComfyClient(URL, transport=httpx.MockTransport(fake))
    monkeypatch.setattr(server, "_client", client)
    monkeypatch.setattr(server, "_client_of", client)
    return fake


def _media(suffix: str = ".png", status: str = "done") -> str:
    """A generation with a file of its own, as `render` or an earlier run left it."""
    cfg = server.settings()
    gen_id = gen_mod.new_generation_id()
    cfg.images_dir.mkdir(parents=True, exist_ok=True)
    file = cfg.images_dir / f"{gen_id}{suffix}"
    file.write_bytes(b"data")
    gen_mod.save_generation(cfg.generations_dir, gen_mod.Generation(
        id=gen_id, model="anima", status=status, prompt_id="p0", prompt="a fox", seed=1,
        size="square", width=64, height=64, images=[str(file)] if status == "done" else []))
    return gen_id


async def _run(workflow, inputs=None) -> dict:
    return json.loads((await server.run_workflow(workflow, inputs))[0])


async def test_a_run_fills_the_graph_and_keeps_the_video(comfy):
    image = _media()
    out = await _run("clips.image_to_video", {"prompt": "the fox turns", "image": image,
                                              "seed": 7, "steps": 6, "sampler": "UNI_PC"})
    assert out["status"] == "done" and out["workflow"] == "clips.image_to_video"
    assert out["video_path"].endswith(f"{out['generation_id']}.mp4")
    assert out["params"] == {"model_high": "hi.safetensors", "steps": 6, "sampler": "uni_pc",
                             "image": image, "seconds": 5}
    graph = comfy.graphs[0]
    assert comfy.uploads == [f"{image}.png"]
    assert graph["6"]["inputs"]["image"] == f"{image}.png"
    assert (graph["4"]["inputs"]["steps"], graph["5"]["inputs"]["steps"]) == (6, 6)
    assert graph["4"]["inputs"]["seed"] == 7 and graph["1"]["inputs"]["unet_name"] == "hi.safetensors"
    assert graph["3"]["inputs"]["text"] == "uni_pc"  # the last slot written to node 3 wins
    assert I2V["4"]["inputs"]["steps"] == 4  # the package's graph is untouched


async def test_every_problem_comes_at_once_with_the_call_to_send(comfy):
    image = _media()
    out = await _run("clips.image_to_video", {"prompt": "<prompt>", "steps": "many",
                                              "sampler": "karras", "frames": 81, "seed": 3})
    assert out["status"] == "error" and len(out["problems"]) == 5
    text = "\n".join(out["problems"])
    for fragment in ("no input named frames", "prompt: it takes the real text",
                     "steps: it takes a number", "sampler: it takes one of euler, uni_pc",
                     "image is required"):
        assert fragment in text
    # The one image there is goes in; what was wrong is left for the caller to write.
    assert out["send"] == {"tool": "run_workflow", "arguments": {
        "workflow": "clips.image_to_video", "inputs": {"seed": 3, "image": image}}}
    assert comfy.graphs == []


async def test_a_number_out_of_range_is_brought_in_and_said(comfy):
    out = await _run("clips.image_to_video", {"prompt": "it walks", "image": _media(),
                                              "seconds": 30, "steps": "40"})
    assert out["status"] == "done"
    assert out["params"]["seconds"] == 5 and out["params"]["steps"] == 12
    assert out["notes"] == ["steps: 40 is outside its range, used 12.",
                            "seconds: 30 is outside its range, used 5. Up to 5 seconds a call."]


async def test_which_media_an_input_takes(comfy):
    video, running = _media(".mp4"), _media(status="running")
    out = await _run("clips.image_to_video", {"prompt": "x y", "image": video})
    assert "is a video; this input takes an image" in out["problems"][0]
    out = await _run("clips.image_to_video", {"prompt": "x y", "image": running})
    assert out["send"] == {"tool": "get_generation", "arguments": {"generation_id": running}}
    out = await _run("clips.image_to_video", {"prompt": "x y", "image": "nope"})
    assert "no generation with id 'nope'" in out["problems"][0]
    _media(), _media()
    out = await _run("clips.image_to_video", {"prompt": "x y"})
    assert "Ask the person which one." in out["problems"][0]
    assert "image" not in out["send"]["arguments"]["inputs"]
    out = await _run("clips.smooth", {"video": video})
    assert out["status"] == "done" and comfy.uploads == [f"{video}.mp4"]
    assert "seed" not in comfy.graphs[0]["1"]["inputs"] and out["seed"] == 0


async def test_a_name_that_is_wrong_or_inputs_left_out(comfy):
    out = await _run("clips.text_to_video", {})
    assert "The workflows: clips.image_to_video, clips.smooth" in out["problems"][0]
    out = await _run("clips.image_to_video")
    assert "inside `inputs`" in out["problems"][0] and "prompt: text, required" in out["problems"][0]


async def test_a_slow_run_is_collected_later(comfy):
    comfy.state = "running"
    out = await _run("clips.image_to_video", {"prompt": "it walks", "image": _media()})
    assert out["status"] == "running" and "get_generation" in out["next"]
    assert "expected_seconds" not in out
    again = json.loads((await server.get_generation(out["generation_id"]))[0])
    assert again["status"] == "running" and again["next"] == server._CALL_AGAIN
    comfy.state = "done"
    done = json.loads((await server.get_generation(out["generation_id"]))[0])
    assert done["status"] == "done" and done["prompt"] == "it walks"
    # The next run of the same workflow knows how long this one took.
    comfy.state = "running"
    out = await _run("clips.image_to_video", {"prompt": "it runs", "image": done["params"]["image"]})
    assert out["expected_seconds"] >= 0.2


async def test_a_run_that_outlasts_what_is_expected_says_stop(comfy, monkeypatch):
    comfy.state = "running"
    out = await _run("clips.image_to_video", {"prompt": "it walks", "image": _media()})
    monkeypatch.setattr(server, "WORKFLOW_PATIENCE", 0.0)
    again = json.loads((await server.get_generation(out["generation_id"]))[0])
    assert again["status"] == "running" and again["next"] == server._STOP


async def test_a_run_comfyui_lost_fails_with_the_call_to_send(comfy):
    comfy.state = "lost"
    image = _media()
    out = await _run("clips.image_to_video", {"prompt": "it walks", "image": image, "seed": 9})
    assert out["status"] == "failed" and "no longer has prompt" in out["error"]
    assert comfy.history_reads == 2  # one reading alone does not decide
    assert out["send"]["arguments"] == {"workflow": "clips.image_to_video", "inputs": {
        "model_high": "hi.safetensors", "steps": 4, "sampler": "euler", "image": image,
        "seconds": 5, "prompt": "it walks"}}


async def test_one_deadline_covers_the_whole_call(comfy, monkeypatch):
    comfy.state = "running"
    real = ComfyClient.submit

    async def slow_submit(self, graph, **kw):
        await asyncio.sleep(0.3)  # the upload and the submit used the whole budget
        return await real(self, graph, **kw)

    monkeypatch.setattr(ComfyClient, "submit", slow_submit)
    started = time.monotonic()
    out = await _run("clips.image_to_video", {"prompt": "it walks", "image": _media()})
    assert out["status"] == "running" and time.monotonic() - started < 0.45
    assert comfy.history_reads == 1


async def test_the_image_tools_refuse_a_video(comfy):
    video = _media(".mp4")
    with pytest.raises(Exception, match="is a video.*run_workflow takes a video in: clips.smooth"):
        server._done_generation(video)


async def test_a_workflow_this_comfyui_cannot_run_is_refused_by_name(comfy):
    del comfy.nodes["Sampler"]
    comfy.nodes["Loader"] = {"unet_name": [["other.safetensors", "lo"], {}]}
    out = await _run("clips.image_to_video", {"prompt": "it walks", "image": _media()})
    assert out["status"] == "error" and comfy.graphs == [] and comfy.uploads == []
    assert out["problems"] == [
        "ComfyUI has no node type Sampler: clips.image_to_video cannot run here. "
        "`check_environment` says how to get it.",
        "'hi.safetensors' is not among what ComfyUI offers for Loader.unet_name"]
    # A value of the call decides it, not only the package's default.
    out = await _run("clips.smooth", {"video": _media(".mp4")})
    assert out["status"] == "done"


async def test_get_guide_lists_video_only_where_it_is_ready(comfy):
    listing = await server.get_guide()
    assert listing.startswith("# No image model here")
    assert '- `clips`: clips Read `get_guide(package="clips")` before using it.' in listing
    guide = await server.get_guide(package="clips")
    assert "Model file in use: `hi.safetensors`." in guide
    assert ('Example: `{"workflow": "clips.image_to_video", "inputs": {"prompt": "what happens '
            'in the clip", "image": "the generation_id of an image"}}`') in guide
    assert "- seconds: int from 1 to 5, default 5. Up to 5 seconds a call." in guide
    assert "- steps: int from 2 to 12, default 4" in guide and guide.count("- steps:") == 1
    assert guide.rstrip().endswith("# Clips guide.")
    del comfy.nodes["LoadVideo"]
    guide = await server.get_guide(package="clips")
    assert "## `clips.smooth`\nNot ready on this machine" in guide
    del comfy.nodes["Loader"]
    assert "## Video" not in await server.get_guide()


async def test_check_environment_reports_by_workflow(comfy):
    del comfy.nodes["LoadVideo"]
    report = json.loads(await server.check_environment())
    assert report["ready"] is True and report["sage_attention"] is True
    assert report["reads_comfyui_disk"] is False
    assert report["workflows"]["clips.image_to_video"] == "ready"
    lacking = report["workflows"]["clips.smooth"]
    assert lacking["node_types"] == ["LoadVideo"] and lacking["to_get_the_missing_nodes"]
    named = json.loads(await server.check_environment(package="clips"))
    assert named["ready"] is True and named["model"] == "clips"
    del comfy.nodes["Sampler"]
    comfy.argv = ["main.py"]
    report = json.loads(await server.check_environment())
    assert report["ready"] is False and report["sage_attention"] is False


async def test_a_picture_is_taken_with_no_image_model(comfy, monkeypatch):
    buffer = io.BytesIO()
    Image.new("RGB", (640, 360), (9, 9, 9)).save(buffer, format="PNG")
    monkeypatch.setattr(server.imports, "fetch", lambda url: buffer.getvalue())
    result = await server.import_image(url="https://example.test/a.png")
    assert not result.is_error
    image = _recent()[0]
    out = await _run("clips.image_to_video", {"prompt": "it walks", "image": image})
    assert out["status"] == "done"


def _recent() -> list[str]:
    return server._recent_media("image")


async def test_comfyui_silent_after_taking_the_job_keeps_it_running(comfy):
    comfy.state = "silent"
    out = await _run("clips.image_to_video", {"prompt": "the fox turns", "image": _media()})
    assert out["status"] == "running" and out["generation_id"]
    assert any("do not run it again" in note for note in out["notes"])
    assert len(comfy.graphs) == 1
    comfy.state = "done"
    done = json.loads((await server.get_generation(out["generation_id"]))[0])
    assert done["status"] == "done"


PACE = MANIFEST.replace(
    "      seconds: {slot: \"7.value\", default: 5, min: 1, max: 5, help: Up to 5 seconds a call.}\n",
    "      seconds: {slot: \"7.value\", default: 5, min: 1, max: 5, help: Up to 5 seconds a call.}\n"
    "      quality:\n"
    "        slot: \"4.size\"\n"
    "        default: 480\n"
    "        allowed: [480, 720]\n"
    "        ask: Quality\n"
    "        labels: {\"480\": \"480: a draft\", \"720\": \"720: more detail\"}\n"
    "      pace:\n"
    "        default: fast\n"
    "        allowed: [fast, natural]\n"
    "        ask: Pace\n"
    "        labels: {fast: Fast, natural: Natural pace}\n"
    "        sets: {natural: {slots: {\"5.steps\": 8}}}\n").replace(
    "operations:\n", "draft:\n  size_param: quality\n  prefer: {pace: natural}\noperations:\n", 1)


@pytest.fixture
def paced(comfy):
    root = server.settings().models_dir / "clips"
    (root / "model.yaml").write_text(PACE, encoding="utf-8")
    graph = json.loads(json.dumps(I2V))
    graph["4"]["inputs"]["size"] = 480
    (root / "i2v.json").write_text(json.dumps(graph), encoding="utf-8")
    server._packages = None
    return comfy


async def _call(inputs, answer=None, **more) -> tuple[dict, list]:
    """run_workflow through an MCP client; `answer` is what the person does with the
    form (an ElicitResult), None for a client that shows no forms."""
    from mcp.client.client import Client
    asked: list = []

    async def form(context, params):
        asked.append(params.requested_schema)
        return answer

    async with Client(server.mcp, **({"elicitation_callback": form} if answer else {})) as client:
        result = await client.call_tool("run_workflow", {"workflow": "clips.image_to_video",
                                                         "inputs": inputs, **more})
    return json.loads(result.content[0].text), asked


async def test_a_draft_runs_at_the_preferred_pace_without_asking(paced):
    from mcp.types import ElicitResult
    out, asked = await _call({"prompt": "the fox turns", "image": _media()},
                             ElicitResult(action="accept", content={"go": True}))
    assert asked == [] and out["status"] == "done"
    assert out["params"]["pace"] == "natural" and out["params"]["quality"] == 480
    assert paced.graphs[0]["5"]["inputs"]["steps"] == 8
    assert "Made as a draft (quality 480, pace natural)" in out["draft"]
    assert any("draft choice: pace natural" in n for n in out["notes"])


async def test_the_pace_the_call_gives_or_one_that_cannot_run_stays(paced):
    out, _ = await _call({"prompt": "the fox turns", "image": _media(), "pace": "fast"})
    assert out["params"]["pace"] == "fast"
    # steps given: natural would set them itself, so the call runs at its default.
    out, _ = await _call({"prompt": "the fox turns", "image": _media(), "steps": 6})
    assert out["status"] == "done" and out["params"]["pace"] == "fast"
    assert [g["5"]["inputs"]["steps"] for g in paced.graphs] == [4, 6]


async def test_more_than_a_draft_asks_in_a_form_with_the_ways_that_run(paced):
    from mcp.types import ElicitResult
    out, asked = await _call({"prompt": "the fox turns", "image": _media(), "quality": 720},
                             ElicitResult(action="accept",
                                          content={"how": "quality=480|pace=natural"}))
    field = asked[0]["properties"]["how"]
    assert field["default"] == "quality=720|pace=natural"
    assert field["enum"][0] == "quality=720|pace=natural"
    assert "quality=480|pace=natural" in field["enum"] and len(field["enum"]) == 4
    assert all("min" in label for label in field["enumNames"])
    assert out["status"] == "done" and out["params"]["quality"] == 480
    assert any("said yes in the form" in n for n in out["notes"])


async def test_a_yes_in_the_form_runs_what_was_asked(paced):
    from mcp.types import ElicitResult
    out, asked = await _call({"prompt": "the fox turns", "image": _media(), "quality": 720},
                             ElicitResult(action="accept",
                                          content={"how": "quality=720|pace=natural"}))
    assert asked and out["status"] == "done" and out["params"]["quality"] == 720
    assert paced.graphs[0]["4"]["inputs"]["size"] == 720


async def test_a_closed_form_runs_nothing(paced):
    from mcp.types import ElicitResult
    for action in ("decline", "cancel"):
        out, asked = await _call({"prompt": "the fox turns", "image": _media(),
                                  "quality": 720}, ElicitResult(action=action))
        assert asked and out["status"] == "not_run" and "do not send" in out["reason"]
    assert paced.graphs == []


async def test_without_forms_it_asks_in_words_and_takes_the_yes(paced):
    inputs = {"prompt": "the fox turns", "image": _media(), "quality": 720}
    out, _ = await _call(inputs)
    assert out["status"] == "needs_yes" and "send" not in out
    assert "ask_user" in out and "720" in out["ask_user"] and "user_confirmed" in out["next"]
    assert paced.graphs == []
    out, _ = await _call(inputs, user_confirmed="sim, pode fazer em 720")
    assert out["status"] == "done" and out["params"]["quality"] == 720
    assert any("sim, pode fazer em 720" in n for n in out["notes"])


async def test_a_yes_in_words_is_not_taken_where_forms_are_shown(paced):
    from mcp.types import ElicitResult
    out, asked = await _call({"prompt": "the fox turns", "image": _media(), "quality": 720},
                             ElicitResult(action="decline"), user_confirmed="yes")
    assert asked and out["status"] == "not_run" and paced.graphs == []


async def test_the_form_tells_each_way_its_own_time(paced):
    from mcp.types import ElicitResult
    _, asked = await _call({"prompt": "the fox turns", "image": _media(), "quality": 720},
                           ElicitResult(action="decline"))
    names = asked[0]["properties"]["how"]["enumNames"]
    minutes = [int(n.split("about ")[1].split(" min")[0]) for n in names]
    assert len(set(minutes)) > 1, names


async def test_continuing_a_larger_video_asks_by_the_size_it_was_made_at(paced):
    from arthouse.render import generate
    video = _media(".mp4")
    gen = generate.load_generation(server.settings().generations_dir, video)
    gen.params = {"quality": 720}
    generate.save_generation(server.settings().generations_dir, gen)
    out = json.loads((await server.run_workflow("clips.smooth", {"video": video}))[0])
    assert out["status"] == "needs_yes" and "720" in out["ask_user"]
    gen.params = {"quality": 480}
    generate.save_generation(server.settings().generations_dir, gen)
    out = json.loads((await server.run_workflow("clips.smooth", {"video": video}))[0])
    assert out["status"] == "done"


async def test_a_yes_in_words_without_the_question_is_not_taken(paced):
    out, _ = await _call({"prompt": "the fox turns", "image": _media(), "quality": 720},
                         user_confirmed="yes")
    assert out["status"] == "needs_yes" and paced.graphs == []


async def test_an_image_extra_is_listed_apart_from_the_video_models(comfy, tmp_path):
    root = tmp_path / "models" / "views"
    root.mkdir(parents=True)
    (root / "model.yaml").write_text(MANIFEST.replace("type: video}", "type: image}")
                                     .replace("name: clips", "name: views")
                                     + "\nworks_on: image\ntitle: Views of a place\n",
                                     encoding="utf-8")
    (root / "guide.md").write_text("# Views guide.", encoding="utf-8")
    (root / "i2v.json").write_text(json.dumps(I2V), encoding="utf-8")
    (root / "smooth.json").write_text(json.dumps(SMOOTH), encoding="utf-8")
    listing = await server.get_guide()
    video, tools = listing.split("## Video")[1].split("## Extras")
    assert "`clips`" in video and "`views`" not in video
    assert "`views`" in tools and "`clips`" not in tools
    assert "- `views` (Views of a place, works on images): " in tools
    assert (await server.get_guide(package="views")).startswith("# Extra: Views of a place")
    assert (await server.get_guide(package="clips")).startswith("# Video: clips")
    for name in ("Loader", "LoadVideo"):
        del comfy.nodes[name]
    assert "## Extras" not in await server.get_guide()  # none ready, none to install


async def test_an_extra_is_listed_apart_from_the_video_models(comfy, tmp_path):
    """A package of tools (`works_on`) is never offered as a model that makes clips."""
    manifest = tmp_path / "models" / "clips" / "model.yaml"
    manifest.write_text(manifest.read_text(encoding="utf-8")
                        + "\nworks_on: video\ntitle: Clip finishing\n", encoding="utf-8")
    listing = await server.get_guide()
    assert "## Video" not in listing
    assert ("## Extras\nThese change a picture or video already made, here or brought by "
            "the person, with `run_workflow`. They are not models to choose.\n"
            "- `clips` (Clip finishing, works on video): ") in listing
    assert (await server.get_guide(package="clips")).startswith("# Extra: Clip finishing\n")
    del comfy.nodes["Loader"], comfy.nodes["LoadVideo"]
    assert "## Video" not in await server.get_guide()
