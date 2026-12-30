"""The mannequin of `edit_pose`: what the page opens with, the pose it saves, reading the
people of a picture, and the two ways a picture is made in a pose."""
from __future__ import annotations

import asyncio
import base64
import io
import json
import struct
from pathlib import Path

import httpx
import pytest
from mcp_pose import CONFIG_KEY
from PIL import Image

from arthouse import pose_server as ps
from arthouse import poses, server
from arthouse.modelpkg import INSTRUCT_POSE, PackageError, load_package
from arthouse.render import control, pose_reader
from arthouse.render import edit as edit_mod
from arthouse.render import generate as gen_mod
from arthouse.render.client import ComfyClient, ComfyError
from tests.test_edit import MODELS, FakeComfy, _png, _summary

#: What ComfyUI 0.47.1 wrote for two generated pictures (one person running, two hugging),
#: without the limbs' own nodes: the JSON head of the files, by picture and file.
FILES = json.loads((Path(__file__).parent / "pose_files.json").read_text())
PORTRAIT = (896, 1152)
MESH = "anima_3dpose_6200.safetensors"
ROLE_REF = "anima-role-ref-kv-v3.1.safetensors"
EDIT = "AnimaEdit_v4_pre.safetensors"


def _glb(scene: dict) -> bytes:
    text = json.dumps(scene).encode()
    text += b" " * (-len(text) % 4)
    body = struct.pack("<I4s", len(text), b"JSON") + text + struct.pack("<I4s", 8, b"BIN\0") + bytes(8)
    return struct.pack("<4sII", b"glTF", 2, 12 + len(body)) + body


def _pose(size=PORTRAIT, people=1) -> dict:
    return {"version": 1, "size": list(size),
            "camera": {"az": 0, "el": 5, "dist": 4, "target": [0, 0.9, 0]},
            "figures": [{"at": [k, 0, 0], "turn": 0, "q": {"head": [0, 0, 0, 1]}}
                        for k in range(people)]}


#: A colour for each picture of the pose, to tell which one was sent.
COLOURS = {"line": (255, 255, 255), "mesh": (10, 200, 10), "openpose": (10, 10, 200)}


def _guides(size=PORTRAIT) -> dict:
    found = {}
    for name, colour in COLOURS.items():
        buffer = io.BytesIO()
        Image.new("RGB", size, colour).save(buffer, format="PNG")
        found[name] = {"mimeType": "image/png",
                       "data": base64.b64encode(buffer.getvalue()).decode()}
    return found


class PoseComfy(FakeComfy):
    """A ComfyUI that reads poses, and answers a graph by what it saves."""
    ranges = True

    def __init__(self):
        super().__init__()
        self.scene, self.views, self.seen = "run", [], (255, 255, 255)
        self.files += [MESH, ROLE_REF, EDIT]
        nodes = {name: {} for name in (*pose_reader.NODES, "AnimaRefAdapter", "ModelPatchLoader",
                                       "AnimaLLLiteApply", "AnimaRoleRefKVApply")}
        nodes["CheckpointLoaderSimple"] = {"input": {"required": {
            "ckpt_name": [["sam3.1_multiplex_fp16.safetensors"]]}}}
        nodes["SAM3DBody_Loader"] = {"input": {"required": {
            "model_file": ["COMBO", {"options": [pose_reader.BODY_FILE]}]}}}
        self.info = nodes
        self.failed = False

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/api/object_info":
            return httpx.Response(200, json=self.info)
        if path == "/api/history/pid-1" and self.submitted and "joints" in self.submitted[-1]:
            return httpx.Response(200, json={"pid-1": {
                "status": {"status_str": "success", "completed": True},
                "outputs": {name: {"3d": [{"filename": f"{name}.glb", "subfolder": "arthouse",
                                           "type": "output"}]} for name in ("joints", "bones")}
                | {"seen": {"images": [{"filename": "seen.png", "subfolder": "",
                                        "type": "temp"}]}}}})
        if path == "/api/history/pid-1" and self.failed:
            return httpx.Response(200, json={"pid-1": {
                "status": {"status_str": "error", "messages": []}, "outputs": {}}})
        if path == "/api/view" and request.url.params["filename"] == "seen.png":
            buffer = io.BytesIO()
            Image.new("RGB", (64, 64), self.seen).save(buffer, format="PNG")
            return httpx.Response(200, content=buffer.getvalue())
        if path == "/api/view" and request.url.params["filename"].endswith(".glb"):
            name = request.url.params["filename"].removesuffix(".glb")
            self.views.append((name, request.headers.get("range")))
            data = _glb(FILES[self.scene][name])
            return httpx.Response(206 if self.ranges else 200, content=data)
        return super().__call__(request)

    @property
    def reads(self) -> int:
        return sum("joints" in graph for graph in self.submitted)


@pytest.fixture
def world(monkeypatch, tmp_path):
    monkeypatch.setenv("ARTHOUSE_DATA_DIR", str(tmp_path))
    fake = PoseComfy()
    monkeypatch.setattr(server, "_client", lambda: ComfyClient(
        "http://comfy.test", transport=httpx.MockTransport(fake)))
    cfg = server.settings()
    return fake, cfg, _picture(cfg)


def _picture(cfg, gen_id="20260101-000000-abcd", size=PORTRAIT, **more) -> gen_mod.Generation:
    cfg.images_dir.mkdir(parents=True, exist_ok=True)
    path = cfg.images_dir / f"{gen_id}.png"
    path.write_bytes(_png(size))
    gen = gen_mod.Generation(**{
        "id": gen_id, "model": "anima", "status": "done", "prompt_id": "x",
        "prompt": "1girl, hat", "negative_prompt": "bad", "seed": 5, "size": "portrait",
        "width": size[0], "height": size[1], "params": {"steps": 10, "loras": []},
        "images": [str(path)], **more})
    gen_mod.save_generation(cfg.generations_dir, gen)
    return gen


async def _open(*args, **kwargs) -> tuple[dict, dict]:
    """What the assistant is told, and the page's config."""
    result = await ps.edit_pose(*args, **kwargs)
    told = json.loads(result.content[0].text)
    assert not result.is_error, told
    return told, result.meta[CONFIG_KEY]


async def _refused(*args, **kwargs) -> str:
    result = await ps.edit_pose(*args, **kwargs)
    assert result.is_error
    return json.loads(result.content[0].text)["error"]


def _saved(pose_id: str, size=PORTRAIT, people=1) -> dict:
    return json.loads(ps.save_pose(pose_id, _pose(size, people), _guides(size)))


async def _posed(*args, people=1, **kwargs) -> str:
    told, _ = await _open(*args, **kwargs)
    assert _saved(told["pose_id"], people=people) == {"pose_id": told["pose_id"]}
    return told["pose_id"]


def _nodes(graph: dict) -> dict:
    return {node["class_type"]: node["inputs"] for node in graph.values()}


# --- reading a picture ----------------------------------------------------------------------

def _people(name: str) -> list[dict]:
    return pose_reader.people(_glb(FILES[name]["joints"]), _glb(FILES[name]["bones"]))


def test_the_named_joints_of_a_pose_file_become_the_points_of_the_page():
    runner, = _people("run")
    sides = [f"{part}_{side}" for side in "lr" for part in
             ("ear", "shoulder", "elbow", "wrist", "hip", "knee", "ankle", "toes", "hand")]
    assert set(runner) == {"nose", *sides}
    assert len(runner["hand_l"]) == 21 and runner["hand_l"][0] == runner["wrist_l"]
    # Where the numpy reader the measurements were made with put them.
    assert runner["nose"] == pytest.approx([-0.28987, 0.59365, -2.65958], abs=1e-3)
    assert runner["toes_l"] == pytest.approx([-0.346, -0.680, -2.603], abs=1e-3)


def test_two_people_come_the_larger_first_and_the_background_is_left_out():
    first, second = _people("hug")
    assert pose_reader._height(first) >= pose_reader._height(second)
    scene = json.loads(json.dumps(FILES["hug"]))
    for part in scene.values():  # the second one far behind
        root = next(node for node in part["nodes"] if node["name"] == "track01")
        root["translation"][2] -= 6
    far = pose_reader.people(_glb(scene["joints"]), _glb(scene["bones"]))
    assert len(far) == 1


def test_a_person_without_feet_or_a_trunk():
    scene = json.loads(json.dumps(FILES["run"]))
    for node in scene["bones"]["nodes"]:
        node["name"] = node["name"].replace("bone_", "joint_")
    runner, = pose_reader.people(_glb(scene["joints"]), _glb(scene["bones"]))
    assert "toes_l" not in runner and "ankle_l" in runner
    for node in scene["joints"]["nodes"]:
        node["name"] = node["name"].replace("LHip", "hip")
    assert pose_reader.people(_glb(scene["joints"]), _glb(scene["bones"])) == []


@pytest.mark.parametrize("head", [b"", b"glTF", _png(), _glb(FILES["run"]["joints"])[:500],
                                  _glb({"nodes": []}), _glb({"nodes": 3, "scenes": [{"nodes": [0]}]}),
                                  _glb({"nodes": [{"children": [0]}], "scenes": [{"nodes": [0]}]})])
def test_a_file_that_is_no_pose_file(head):
    try:
        assert list(pose_reader.places(head)) == ["0"]  # a node that hangs from itself: it ends
    except pose_reader.PoseReadError as exc:
        assert "cannot read" in str(exc)


@pytest.mark.asyncio
async def test_only_the_start_of_a_large_file_is_fetched():
    asked = []

    def answer(request):
        asked.append(request.headers["range"])
        return httpx.Response(200, content=b"x" * 5000)  # a server that ignores the range
    client = ComfyClient("http://comfy.test", transport=httpx.MockTransport(answer))
    assert await client.download_start({"filename": "a.glb"}, 100) == b"x" * 100
    assert asked == ["bytes=0-99"]
    client = ComfyClient("http://comfy.test",
                         transport=httpx.MockTransport(lambda request: httpx.Response(404)))
    with pytest.raises(ComfyError, match="404"):
        await client.download_start({"filename": "a.glb"}, 100)


# --- the page -------------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_a_pose_from_nothing_is_offered_the_sizes_of_the_model(world):
    told, config = await _open(package="anima", size="landscape")
    sizes = load_package(MODELS / "anima").operation("generate").sizes
    assert config["sizes"][0] == list(sizes["landscape"])
    assert sorted(config["sizes"]) == sorted(map(list, sizes.values()))
    assert "points" not in config and "imageTool" not in config
    assert config["saveTool"] == {"name": "save_pose", "arguments": {"pose_id": told["pose_id"]}}
    assert ps.saved_pose(told["pose_id"]) == "" and ps.saved_pose("../x") == ""
    assert "http" not in config["shapesResource"] and ps.pose_shapes()
    assert "unknown size" in await _refused(package="anima", size="huge")


@pytest.mark.asyncio
async def test_the_pose_is_kept_as_a_generation_that_get_generation_shows(world):
    _, cfg, _ = world
    pose_id = await _posed(package="anima")
    assert json.loads(ps.saved_pose(pose_id)) == _pose()
    told = _summary(await server.get_generation(pose_id))
    assert (told["operation"], told["people"], told["size"]) == ("pose", 1, "portrait")
    assert "render" in told["next"] and "instruct" not in told["next"]
    for guide, colour in COLOURS.items():
        with Image.open(poses.guide_path(cfg.images_dir, pose_id, guide)) as img:
            assert img.convert("RGB").getpixel((0, 0)) == colour
    # A pose is no picture of the user's to start a video from.
    assert pose_id not in server._recent_media("image")


@pytest.mark.asyncio
async def test_a_pose_not_saved_yet_says_so(world):
    told, _ = await _open(package="anima")
    with pytest.raises(server.canvas.MaskError, match="not been saved yet"):
        server._done_generation(told["pose_id"])


@pytest.mark.asyncio
@pytest.mark.parametrize(("change", "message"), [
    (lambda pose, guides: pose.update(size=[640, 640]), "not of the size"),
    (lambda pose, guides: guides.pop("line"), "is missing"),
    (lambda pose, guides: pose.update(figures=[]), "1 to 2 people"),
    (lambda pose, guides: guides["mesh"].update(data=base64.b64encode(
        base64.b64decode(guides["mesh"]["data"])[:60]).decode()), "cannot be read"),
])
async def test_what_the_page_cannot_have_sent_is_not_kept(world, change, message):
    _, cfg, _ = world
    told, _ = await _open(package="anima")
    pose, guides = _pose(), _guides()
    change(pose, guides)
    assert message in json.loads(ps.save_pose(told["pose_id"], pose, guides))["error"]
    assert not (cfg.images_dir / f"{told['pose_id']}.png").exists()


@pytest.mark.asyncio
async def test_a_page_saves_only_the_pose_it_was_opened_for(world):
    _, _cfg, source = world
    before = Path(source.images[0]).read_bytes()
    assert "expired" in _saved(source.id)["error"]      # a picture, not a pose
    assert "expired" in _saved("../../x")["error"]
    assert Path(source.images[0]).read_bytes() == before
    told, _ = await _open(package="anima")
    assert "size this page was given" in _saved(told["pose_id"], (640, 640))["error"]


@pytest.mark.asyncio
async def test_a_chat_without_pages_is_told_what_to_do_instead(world, monkeypatch):
    monkeypatch.setattr(server, "_offers_pages", lambda ctx: False)
    result = await ps.edit_pose(package="anima", ctx=object())
    assert result.is_error and "description" in json.loads(result.content[0].text)["next"]


# --- the pose of a picture --------------------------------------------------------------------

@pytest.mark.asyncio
async def test_the_page_opens_on_the_people_of_a_picture_and_reads_it_once(world):
    fake, _, source = world
    told, config = await _open(source.id)
    assert config["sizes"] == [list(PORTRAIT)]
    person, = config["points"]["people"]
    assert person["nose"] == pytest.approx([-0.28987, 0.59365, -2.65958], abs=1e-3)
    assert config["imageTool"] == {"name": "pose_image", "arguments": {"pose_id": told["pose_id"]}}
    assert ps.pose_image(told["pose_id"])[0].data
    assert {name for name, _ in fake.views} == {"joints", "bones"}
    assert all(asked.startswith("bytes=0-") for _, asked in fake.views)
    # A tool called again before anything was made with the pose: the same page.
    again, _ = await _open(source.id)
    assert again["pose_id"] == told["pose_id"] and fake.reads == 1


@pytest.mark.asyncio
async def test_two_calls_at_once_read_the_picture_once(world):
    fake, _, source = world
    await asyncio.gather(_open(source.id), _open(source.id))
    assert fake.reads == 1


@pytest.mark.asyncio
async def test_another_picture_under_the_same_id_is_read_again(world):
    fake, _cfg, source = world
    first, _ = await _open(source.id)
    fake.scene = "hug"
    Path(source.images[0]).write_bytes(_png((768, 1024)))
    second, config = await _open(source.id)
    assert fake.reads == 2 and len(config["points"]["people"]) == 2
    assert second["pose_id"] != first["pose_id"]
    assert "only a picture of one can be" in second["next"]


@pytest.mark.asyncio
async def test_a_large_picture_is_posed_at_a_smaller_size_of_the_same_shape():
    size = ps._size_for(gen_mod.Generation(
        id="a", model="", status="done", prompt_id="", prompt="", seed=1, size="", width=2000,
        height=3000))
    assert size == (1024, 1536)


@pytest.mark.asyncio
async def test_what_reading_a_picture_lacks_comes_with_the_way_to_get_it(world, monkeypatch):
    fake, _, source = world
    fake.info["SAM3DBody_Loader"]["input"]["required"]["model_file"] = [[]]
    said = await _refused(source.id)
    assert f"file {pose_reader.BODY_FILE}" in said and "cannot install" in said
    monkeypatch.setattr(server, "_install_unavailable", lambda: None)
    assert 'install_package(package="poses")' in await _refused(source.id)
    del fake.info["SAM3DBody_Predict"]
    assert "has to be updated" in await _refused(source.id)
    assert ps.report(fake.info)["from_a_picture"]["missing"]
    assert fake.submitted == []


@pytest.mark.asyncio
async def test_nobody_in_the_picture_opens_no_page_and_is_not_kept(world):
    fake, cfg, source = world
    fake.seen = (0, 0, 0)  # SAM 3 found no one, and SAM 3D Body still gave a body
    assert "nobody was found" in await _refused(source.id)
    assert poses.kept_read(cfg.data_dir, source) is None


@pytest.mark.asyncio
async def test_a_change_that_cannot_be_made_is_said_before_the_user_makes_the_pose(world):
    fake, cfg, source = world
    fake.files.remove(MESH)
    assert MESH in await _refused(source.id)
    large = _picture(cfg, "20260101-000000-big1", (1792, 2304), operation="upscale",
                     source_id=source.id)
    fake.files.append(MESH)
    assert f"enlarged from {source.id}" in await _refused(large.id)
    drawing = _picture(cfg, "20260101-000000-draw", operation="sketch")
    assert "drawing" in await _refused(drawing.id)
    assert "leave `size` out" in await _refused(source.id, size="portrait")
    assert fake.submitted == []


@pytest.mark.asyncio
async def test_a_model_that_cannot_change_a_pose_still_takes_it_for_a_new_picture(world):
    _, cfg, _ = world
    other = _picture(cfg, "20260101-000000-krea", model="krea2", params={})
    told, config = await _open(other.id)
    assert "serves for a new picture" in told["next"]
    _saved(told["pose_id"], config["sizes"][0])
    after = _summary(await server.get_generation(told["pose_id"]))["next"]
    assert "instruct" not in after and "render" in after


@pytest.mark.asyncio
async def test_a_pose_for_a_new_picture_has_a_size_the_model_makes(world):
    _, cfg, _ = world
    size = (1000, 1500)  # no size of the model has this shape
    other = _picture(cfg, "20260101-000000-krea", size=size, model="krea2", params={})
    _, config = await _open(other.id)
    sizes = load_package(MODELS / "krea2").operation("generate").sizes
    first = config["sizes"][0]
    assert sorted(config["sizes"]) == sorted(map(list, sizes.values()))
    # As much from top to bottom as in the picture, whose diagonal was the focal length.
    assert config["points"]["focal"] == pytest.approx(
        (1000 ** 2 + 1500 ** 2) ** 0.5 * first[1] / 1500)
    assert "imageTool" not in config  # the picture would not lie behind the mannequin


@pytest.mark.asyncio
async def test_a_picture_of_another_model_is_changed_by_the_one_that_can(world):
    _, cfg, _ = world
    other = _picture(cfg, "20260101-000000-krea", model="krea2", params={})
    told, _ = await _open(other.id, package="anima")
    _saved(told["pose_id"])
    after = _summary(await server.get_generation(told["pose_id"]))["next"]
    assert '`package` "anima"' in after and "full `prompt`" in after


@pytest.mark.asyncio
async def test_a_picture_of_two_people_is_not_changed_with_a_pose_of_one(world):
    fake, _, source = world
    fake.scene = "hug"
    told, config = await _open(source.id)
    size = config["sizes"][0]
    assert _saved(told["pose_id"], size) == {"pose_id": told["pose_id"]}  # one taken out
    assert "instruct" not in _summary(await server.get_generation(told["pose_id"]))["next"]
    said = _summary(await server.edit(source.id, "instruct", instruction="She waves.",
                                      pose=told["pose_id"]))["error"]
    assert "there are 2 people in this picture" in said


@pytest.mark.asyncio
async def test_a_hand_held_out_past_the_camera_is_left_out(world, monkeypatch):
    _fake, _, source = world
    scene = json.loads(json.dumps(FILES["run"]))
    for node in scene["joints"]["nodes"]:
        if node["name"] == "openpose_LWrist":
            node["translation"][2] += 5
    monkeypatch.setitem(FILES, "run", scene)
    _, config = await _open(source.id)
    person, = config["points"]["people"]
    assert "wrist_l" not in person and "wrist_r" in person


# --- going on with a pose ------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_a_pose_opens_again_as_itself_until_a_picture_is_made_with_it(world):
    _fake, _cfg, source = world
    pose_id = await _posed(source.id)
    told, _ = await _open(pose_id)
    assert told["pose_id"] == pose_id
    made = _summary(await server.edit(source.id, "instruct", instruction="She waves.",
                                      pose=pose_id))
    assert made["pose"] == pose_id
    # The page still in the chat may not change what that picture was made with.
    assert "already made" in _saved(pose_id)["error"]
    copy, config = await _open(pose_id)
    assert copy["pose_id"] != pose_id and config["imageTool"]
    assert json.loads(ps.saved_pose(copy["pose_id"])) == _pose()
    fresh, _ = await _open(source.id)  # the picture itself: its own pose again
    assert fresh["pose_id"] not in (pose_id, copy["pose_id"])
    assert ps.saved_pose(fresh["pose_id"]) == ""


@pytest.mark.asyncio
async def test_a_picture_that_failed_leaves_the_pose_free(world):
    fake, _, source = world
    pose_id = await _posed(source.id)
    fake.failed = True
    made = _summary(await server.edit(source.id, "instruct", instruction="She waves.",
                                      pose=pose_id))
    assert made["status"] == "failed"
    assert _saved(pose_id) == {"pose_id": pose_id}


@pytest.mark.asyncio
async def test_a_later_picture_that_failed_does_not_free_the_pose_of_an_earlier_one(world):
    fake, _, source = world
    pose_id = await _posed(source.id)
    for fake.failed in (False, True):
        await server.edit(source.id, "instruct", instruction="She waves.", pose=pose_id)
    assert "already made" in _saved(pose_id)["error"]


@pytest.mark.asyncio
async def test_a_pose_stays_as_it_is_while_a_picture_is_sent_with_it(world, monkeypatch):
    _fake, _, source = world
    pose_id = await _posed(source.id)
    said, start = [], gen_mod.start

    async def started(*args, **kwargs):
        said.append(_saved(pose_id))
        return await start(*args, **kwargs)
    monkeypatch.setattr(gen_mod, "start", started)
    await server.edit(source.id, "instruct", instruction="She waves.", pose=pose_id)
    await server.render("1girl", package="anima", control={"generation_id": pose_id})
    assert ["already made" in one["error"] for one in said] == [True, True]
    assert not poses._held


@pytest.mark.asyncio
async def test_a_pose_is_framed_again_for_another_size(world):
    pose_id = await _posed(package="anima", size="portrait")
    square = load_package(MODELS / "anima").operation("generate").sizes["square"]
    told, config = await _open(pose_id, size="square")
    assert told["pose_id"] != pose_id and config["sizes"] == [list(square)]
    assert json.loads(ps.saved_pose(told["pose_id"])) == _pose(square)


# --- a picture in the pose ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_the_person_of_a_picture_takes_the_pose(world):
    fake, _, source = world
    pose_id = await _posed(source.id)
    told = _summary(await server.get_generation(pose_id))
    assert source.id in told["next"] and "instruct" in told["next"]
    fake.uploaded.clear()
    made = _summary(await server.edit(source.id, "instruct", instruction="She waves.",
                                      pose=pose_id))
    graph = fake.submitted[-1]
    nodes = _nodes(graph)
    applied = nodes["AnimaLLLiteApply"]
    assert nodes["KSampler"]["model"][0] in graph
    assert graph[nodes["KSampler"]["model"][0]]["class_type"] == "AnimaLLLiteApply"
    assert graph[applied["model"][0]]["class_type"] == "AnimaRefAdapter"  # over the edit
    assert nodes["ModelPatchLoader"] == {"name": MESH} and applied["strength"] == 1.0
    picture, guide = fake.uploaded
    assert picture.size == guide.size == PORTRAIT
    assert guide.convert("RGB").getpixel((0, 0)) == COLOURS["mesh"]
    # The next change of the result is of the result alone.
    await server.edit(made["generation_id"], "instruct", instruction="Make the hat red.")
    assert "AnimaLLLiteApply" not in _nodes(fake.submitted[-1])


@pytest.mark.asyncio
async def test_a_pose_the_change_cannot_use_is_refused_before_anything_is_sent(world):
    fake, _cfg, source = world
    square = (1024, 1024)
    told, _ = await _open(package="anima", size="square")
    _saved(told["pose_id"], square)

    async def said(pose, operation="instruct", **more):
        return _summary(await server.edit(source.id, operation, pose=pose, **more))["error"]
    order = {"instruction": "She waves."}
    assert "open the editor on this picture" in await said(told["pose_id"], **order)
    assert "is not a pose" in await said(source.id, **order)
    assert "is for the operation 'instruct'" in await said(told["pose_id"], "redraw")
    two = await _posed(package="anima", people=2)
    assert "has 2 people" in await said(two, **order)
    assert "is a pose, not a picture" in _summary(
        await server.edit(two, "redraw", prompt="x"))["error"]
    assert fake.submitted == []


@pytest.mark.asyncio
async def test_a_plain_instruct_asks_for_no_file_of_the_pose(world):
    fake, _, source = world
    fake.files.remove(MESH)
    del fake.info["AnimaLLLiteApply"]
    made = _summary(await server.edit(source.id, "instruct", instruction="Make the hat red."))
    assert made["status"] == "done"


@pytest.mark.asyncio
async def test_a_file_that_ignores_the_pose_is_refused(world, monkeypatch):
    _, _, source = world
    pkg = load_package(MODELS / "anima")
    monkeypatch.setattr(server, "file_controls", lambda pkg, file: {"character", "pose"})
    assert "does not follow a pose" in ps._cannot_change(pkg, source, source.params)
    monkeypatch.setattr(server, "file_controls", lambda pkg, file: {INSTRUCT_POSE})
    assert ps._cannot_change(pkg, source, source.params) is None


@pytest.mark.asyncio
async def test_render_follows_the_outline_of_the_mannequin(world):
    fake, _, _ = world
    pose_id = await _posed(package="anima", people=2)
    fake.uploaded.clear()
    made = _summary(await server.render("2girls, hugging", package="anima",
                                        control={"generation_id": pose_id}))
    assert made["size"] == "portrait"
    assert made["control"] == {"kind": "pose", "generation_id": pose_id, "strength": 1.0}
    assert fake.uploaded[0].convert("RGB").getpixel((0, 0)) == COLOURS["line"]
    assert _nodes(fake.submitted[-1])["AnimaRoleRefKVApply"]["adapter"] == ROLE_REF
    assert "already made" in _saved(pose_id, people=2)["error"]


@pytest.mark.asyncio
async def test_render_never_crops_a_pose_and_follows_it_only_by_its_guide(world):
    fake, _, _ = world
    pose_id = await _posed(package="anima")
    for control_, size, message in (({}, "square", 'size="square"'),
                                    ({"kind": "lines"}, None, "use pose")):
        said = _summary(await server.render(
            "1girl", package="anima", size=size,
            control={"generation_id": pose_id, **control_}))["error"]
        assert message in said
    assert 'package="anima"' in _summary(await server.render(
        "1girl", package="anima", size="square", control={"generation_id": pose_id}))["error"]
    assert fake.submitted == []


def test_the_skeleton_goes_in_without_the_detector_or_its_file():
    pkg = load_package(MODELS / "krea2")
    spec = pkg.controls["pose"]
    assert spec.guide == "openpose"
    detector = ("checkpoints", "sdpose_wholebody_fp16.safetensors")
    assert detector in spec.files() and detector not in spec.files(ready=True)
    graph, _ = gen_mod.build_graph(pkg, prompt="p", seed=1)
    control.apply(graph, spec, "pose.png", 1.0, ready=True, operation=pkg.operation("generate"))
    nodes = _nodes(graph)
    assert not {"SDPoseKeypointExtractor", "SDPoseDrawKeypoints", "CheckpointLoaderSimple"} & set(nodes)
    assert graph[nodes["TextEncodeKrea2OstrisEdit"]["image1"][0]]["inputs"] == {"image": "pose.png"}


@pytest.mark.parametrize(("change", "message"), [
    ("      guide: mesh\n", "names the 'guide'"),
])
def test_the_pose_of_an_instruct_names_its_guide(tmp_path, change, message):
    import shutil
    root = tmp_path / "pkg"
    shutil.copytree(MODELS / "anima", root)
    text = (root / "model.yaml").read_text()
    assert change in text
    (root / "model.yaml").write_text(text.replace(change, ""))
    with pytest.raises(PackageError, match=message):
        load_package(root)


def test_instruct_puts_the_pose_over_the_edit_only_when_given():
    pkg = load_package(MODELS / "anima")
    operation = pkg.operation("generate")
    for guide in (None, "guide.png"):
        graph, _ = gen_mod.build_graph(pkg, prompt="p", seed=1)
        edit_mod.instruct(graph, operation, pkg.instruct(), "x.png", "Do it.", PORTRAIT, guide)
        assert ("AnimaLLLiteApply" in _nodes(graph)) == (guide is not None)


@pytest.mark.asyncio
async def test_the_guide_says_when_to_open_the_mannequin(world):
    anima = await server.get_guide("anima")
    assert anima.count("`edit_pose`") >= 2 and "for up to two people" in anima
    krea = await server.get_guide("krea2")
    assert "`edit_pose`" in krea and "for one person" in krea and "as `pose`" not in krea


@pytest.mark.asyncio
async def test_a_workflow_does_not_take_a_pose_for_a_picture(world):
    pose_id = await _posed(package="anima")
    said = _summary(await server.run_workflow("angles.angle", {"image": pose_id}))
    assert "is a pose on a mannequin" in json.dumps(said)


def test_the_add_on_brings_what_reading_a_picture_asks_for():
    addon = json.loads((MODELS / "addons" / "poses.json").read_text())
    names = {model["url"].rsplit("/", 1)[-1] for model in addon["models"]}
    info = PoseComfy().info
    files, lacking = pose_reader.readiness(info)
    assert lacking == [] and pose_reader.BODY_FILE in names
    assert set(files.values() if isinstance(files, dict) else files) == names
