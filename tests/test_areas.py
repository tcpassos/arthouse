"""`inpaint` with `area`: a part found by its name instead of painted by the user."""
from __future__ import annotations

import io
import json
from pathlib import Path

import httpx
import pytest
from PIL import Image, ImageDraw

from arthouse import canvas, server
from arthouse.render import areas
from arthouse.render import generate as gen_mod
from arthouse.render.client import ComfyClient

SAM3_INFO = {
    "LoadImage": {}, "CLIPTextEncode": {}, "SAM3_Detect": {}, "MaskToImage": {},
    "PreviewImage": {},
    "CheckpointLoaderSimple": {"input": {"required": {
        "ckpt_name": [["other.safetensors", "sam3/sam3.1_multiplex_fp16.safetensors"]]}}},
}
@pytest.fixture(autouse=True)
def _fresh_readiness():
    server._area_ready_cache.clear()
    yield
    server._area_ready_cache.clear()


YOLO_INFO = {
    "UltralyticsDetectorProvider": {"input": {"required": {"model_name": [
        "COMBO", {"options": ["bbox/face_yolov9c.pt",
                              "segm/ntd11_anime_nsfw_segm_v5-variant1.pt"]}]}}},
    "BboxDetectorCombined_v2": {}, "SegmDetectorSEGS": {}, "SegsToCombinedMask": {},
}


# ----- words and detectors ----------------------------------------------------

def test_words_are_cleaned_and_odd_ones_refused():
    assert areas.clean("  Eyes ") == "eyes"
    assert areas.clean("left hand") == "left hand"
    for bad in ["", "eye:2", "eye, hand", "(eye)", "olho ç", "a b c d e f"]:
        with pytest.raises(areas.AreaError):
            areas.clean(bad)


def test_routes_go_to_the_detector_that_suits_the_word():
    both = {"sam3": "s", "face": "f", "nsfw": "n"}
    eye = areas.route("eyes", both)
    assert (eye.detector, eye.query) == ("sam3", "eye:16")   # the singular measured better
    assert areas.route("hair", both).query == "hair:16"
    assert areas.route("glasses", both).query == "glasses:16"  # no blind "drop the s"
    assert areas.route("face", both).detector == "face"
    assert areas.route("face", {"sam3": "s"}).query == "face:16"
    assert areas.route("faces", {"sam3": "s"}).query == "face:16"
    assert areas.route("blue eyes", both).query == "blue eye:16"  # the last word counts
    nude = areas.route("genitals", both)
    assert nude.detector == "nsfw" and nude.labels == ("pussy", "penis", "testicles")
    assert nude.query == "pussy,penis,testicles"


def test_nudity_never_falls_back_to_sam3():
    with pytest.raises(areas.AreaError, match="NSFW detector"):
        areas.route("nipples", {"sam3": "s"})


def test_without_sam3_a_named_part_cannot_be_found():
    with pytest.raises(areas.AreaError, match="mark_area"):
        areas.route("eye", {})


def test_readiness_reads_the_file_names_comfyui_offers():
    ready, lacking = areas.readiness({**SAM3_INFO, **YOLO_INFO})
    assert ready == {"sam3": "sam3/sam3.1_multiplex_fp16.safetensors",
                     "face": "bbox/face_yolov9c.pt",
                     "nsfw": "segm/ntd11_anime_nsfw_segm_v5-variant1.pt"}
    assert lacking == {}
    ready, lacking = areas.readiness({"CheckpointLoaderSimple": {"input": {"required": {
        "ckpt_name": [["x.safetensors"]]}}}})
    assert ready == {}
    assert "node SAM3_Detect" in lacking["sam3"] and f"file {areas.SAM3_FILE}" in lacking["sam3"]
    assert "node UltralyticsDetectorProvider" in lacking["face"]


def test_graphs_wire_each_detector():
    ready = areas.readiness({**SAM3_INFO, **YOLO_INFO})[0]
    sam = areas.graph(areas.route("eye", ready), "in.png", ready)
    assert sam["2"]["inputs"]["ckpt_name"] == ready["sam3"]
    assert sam["3"]["inputs"] == {"clip": ["2", 1], "text": "eye:16"}
    assert sam["5"]["inputs"]["individual_masks"] is False
    assert sam["9"]["class_type"] == "PreviewImage"
    face = areas.graph(areas.route("face", ready), "in.png", ready)
    assert face["5"]["class_type"] == "BboxDetectorCombined_v2"
    assert face["5"]["inputs"]["bbox_detector"] == ["2", 0]
    nude = areas.graph(areas.route("nipple", ready), "in.png", ready)
    assert nude["4"]["inputs"]["segm_detector"] == ["2", 1]
    assert nude["4"]["inputs"]["labels"] == "nipples"
    assert nude["4"]["inputs"]["threshold"] == areas.NSFW_THRESHOLD


def _mask(size, boxes) -> Image.Image:
    img = Image.new("L", size, 0)
    draw = ImageDraw.Draw(img)
    for box in boxes:
        draw.ellipse(box, fill=255)
    return img


def test_regions_are_counted_apart_and_specks_left_out():
    mask = _mask((896, 1152), [(300, 400, 360, 440), (520, 400, 580, 440)])
    mask.putpixel((10, 10), 255)
    found = areas.regions(mask)
    assert len(found) == 2
    assert sorted(x for x, *_ in found) == [pytest.approx(300, abs=6), pytest.approx(520, abs=6)]
    for x, y, w, h in found:
        assert 390 <= y <= 410 and 50 <= w <= 75


def test_a_thin_part_stays_one_region():
    mask = Image.new("L", (896, 1152), 0)
    draw = ImageDraw.Draw(mask)
    draw.line((100, 100, 700, 300), fill=255, width=2)    # a glasses frame, a strand
    draw.line((100, 900, 700, 900), fill=255, width=1)
    assert len(areas.regions(mask)) == 2


def test_read_mask_scales_to_the_image_and_measures_it():
    buffer = io.BytesIO()
    _mask((448, 576), [(100, 100, 200, 200)]).save(buffer, format="PNG")
    found = areas.read_mask(buffer.getvalue(), (896, 1152))
    assert found.mask.size == (896, 1152) and len(found.boxes) == 1
    assert 2.5 < found.percent < 3.5


# ----- `edit` with `area` against a fake ComfyUI ------------------------------

def _png(img: Image.Image) -> bytes:
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    return buffer.getvalue()


class FakeComfy:
    def __init__(self, mask: Image.Image, info: dict):
        self.mask, self.info = mask, info
        self.fail_detection = False
        self.submitted: list[dict] = []
        self.uploaded: list[Image.Image] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/api/upload/image":
            body = request.read()
            start = body.index(b"\r\n\r\n", body.index(b'name="image"')) + 4
            self.uploaded.append(Image.open(io.BytesIO(body[start:])).copy())
            name = body.split(b'filename="')[1].split(b'"')[0].decode()
            return httpx.Response(200, json={"name": name, "subfolder": "", "type": "input"})
        if path == "/api/prompt":
            self.submitted.append(json.loads(request.content)["prompt"])
            return httpx.Response(200, json={"prompt_id": f"pid-{len(self.submitted)}",
                                             "node_errors": {}})
        if path.startswith("/api/history/"):
            pid = path.rsplit("/", 1)[1]
            if self.fail_detection and pid == "pid-1":
                return httpx.Response(200, json={pid: {
                    "status": {"status_str": "error", "completed": False, "messages": [
                        ["execution_error", {"node_type": "SAM3_Detect",
                                             "exception_message": "out of memory"}]]},
                    "outputs": {}}})
            kind = "temp" if pid == "pid-1" else "output"
            return httpx.Response(200, json={pid: {
                "status": {"status_str": "success", "completed": True},
                "outputs": {"9": {"images": [{"filename": f"{pid}.png", "subfolder": "",
                                              "type": kind}]}}}})
        if path == "/api/view":
            if request.url.params.get("type") == "temp":
                return httpx.Response(200, content=_png(self.mask))
            return httpx.Response(200, content=_png(Image.new("RGB", (896, 1152), "red")))
        if path.startswith("/api/models/"):
            return httpx.Response(200, json=["anima-turbo-v1.2b.safetensors"])
        if path == "/api/object_info":
            return httpx.Response(200, json=self.info)
        return httpx.Response(404)


def _world(monkeypatch, tmp_path, mask: Image.Image, info: dict | None = None):
    monkeypatch.setenv("ARTHOUSE_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(server, "_settings", None)
    monkeypatch.setattr(server, "_packages", None)
    fake = FakeComfy(mask, SAM3_INFO if info is None else info)
    monkeypatch.setattr(server, "_client", lambda: ComfyClient(
        "http://comfy.test", transport=httpx.MockTransport(fake)))
    cfg = server.settings()
    cfg.images_dir.mkdir(parents=True, exist_ok=True)
    image = cfg.images_dir / "src.png"
    image.write_bytes(_png(Image.new("RGB", (896, 1152), (200, 40, 90))))
    source = gen_mod.Generation(
        id="20260101-000000-abcd", model="anima", status="done", prompt_id="x",
        prompt="1girl, blue eyes", seed=5, size="portrait", width=896, height=1152,
        params={"steps": 10, "loras": []}, images=[str(image)])
    gen_mod.save_generation(cfg.generations_dir, source)
    return fake, cfg, source


EYES = [(300, 400, 360, 440), (520, 400, 580, 440)]


@pytest.mark.asyncio
async def test_inpaint_with_an_area_needs_no_painting(monkeypatch, tmp_path):
    fake, cfg, source = _world(monkeypatch, tmp_path, _mask((896, 1152), EYES))
    canvas.save_mask(cfg.data_dir, source.id, source.images[0], "60:10,10 50,50")
    painted = canvas.mask_path(cfg.data_dir, source.id).read_bytes()
    done = json.loads((await server.edit(source.id, "inpaint", prompt="1girl, dark eyes",
                                         area="eyes"))[0])
    assert done["status"] == "done", done
    assert done["area"]["text"] == "eyes" and done["area"]["detector"] == "sam3"
    assert done["area"]["regions"] == 2 and len(done["area"]["boxes"]) == 2
    assert fake.submitted[0]["3"]["inputs"]["text"] == "eye:16"
    assert fake.submitted[0]["2"]["inputs"]["ckpt_name"] == "sam3/sam3.1_multiplex_fp16.safetensors"
    # The found area is what is repainted: transparent at the eyes, opaque far away.
    sent = fake.uploaded[1]
    assert sent.mode == "RGBA" and sent.getpixel((330, 420))[3] < 30
    assert sent.getpixel((30, 1100))[3] == 255
    # The painted mask and its strokes are left as they were.
    assert canvas.mask_path(cfg.data_dir, source.id).read_bytes() == painted
    assert server.saved_strokes(source.id) == "60:10,10 50,50"
    stored = gen_mod.load_generation(cfg.generations_dir, done["generation_id"])
    assert Path(stored.mask).is_file() and stored.area["regions"] == 2


@pytest.mark.asyncio
async def test_nothing_found_says_to_mark_the_area(monkeypatch, tmp_path):
    fake, _, source = _world(monkeypatch, tmp_path, Image.new("L", (896, 1152), 0))
    told = json.loads((await server.edit(source.id, "inpaint", area="tail"))[0])
    assert told["status"] == "error" and "nothing was found" in told["error"]
    assert "mark_area" in told["error"] and len(fake.submitted) == 1


@pytest.mark.asyncio
async def test_too_large_an_area_is_refused(monkeypatch, tmp_path):
    big = _mask((896, 1152), [(0, 0, 896, 900)])
    fake, _, source = _world(monkeypatch, tmp_path, big)
    told = json.loads((await server.edit(source.id, "inpaint", area="hair"))[0])
    assert told["status"] == "error" and "too much" in told["error"]
    assert len(fake.submitted) == 1


@pytest.mark.asyncio
async def test_area_is_only_for_inpaint_and_needs_sam3(monkeypatch, tmp_path):
    fake, _, source = _world(monkeypatch, tmp_path, _mask((896, 1152), EYES), info={})
    wrong = json.loads((await server.edit(source.id, "redraw", area="eye"))[0])
    assert wrong["status"] == "error" and "'area' is for the operation 'inpaint'" in wrong["error"]
    cut = json.loads((await server.edit(source.id, "cutout", area="eye"))[0])
    assert cut["status"] == "error" and "inpaint" in cut["error"]
    none = json.loads((await server.edit(source.id, "inpaint", area="eye"))[0])
    assert none["status"] == "error" and "SAM 3" in none["error"]
    assert fake.submitted == []


def test_check_environment_reports_what_finds_areas():
    report = server._area_report({**SAM3_INFO})
    assert report["sam3"] == "ready"
    assert report["face"]["missing"] and "face_yolov9c.pt" in report["to_install"]
    assert "node UltralyticsDetectorProvider" in report["nsfw"]["missing"]
    assert "(inside the zip)" in report["to_install"] and "GPL" in report["to_install"]


def test_the_guide_offers_area_only_where_it_works():
    from arthouse.modelpkg import load_package
    pkg = load_package(Path(__file__).parents[1] / "models" / "anima")
    plain = "\n".join(server._edit_lines(pkg, {}))
    assert "`area`" not in plain and "Call `mark_area` first" in plain
    found = "\n".join(server._edit_lines(pkg, {"sam3": "x", "nsfw": "y"}))
    assert "pass `area`" in found and "nipples" in found


@pytest.mark.asyncio
async def test_a_failed_search_says_to_paint_the_area(monkeypatch, tmp_path):
    fake, _, source = _world(monkeypatch, tmp_path, _mask((896, 1152), EYES))
    fake.fail_detection = True
    told = json.loads((await server.edit(source.id, "inpaint", area="eye"))[0])
    assert told["status"] == "error" and "failed in ComfyUI" in told["error"]
    assert "mark_area" in told["error"] and len(fake.submitted) == 1


@pytest.mark.asyncio
async def test_a_bad_area_is_refused_before_comfyui_is_asked(monkeypatch, tmp_path):
    fake, _, source = _world(monkeypatch, tmp_path, _mask((896, 1152), EYES))
    for bad in ["", "eye:2"]:
        told = json.loads((await server.edit(source.id, "inpaint", area=bad))[0])
        assert told["status"] == "error" and "plain English" in told["error"]
    assert fake.submitted == [] and fake.uploaded == []


@pytest.mark.asyncio
async def test_the_guide_answers_when_object_info_is_not_json(monkeypatch, tmp_path):
    fake, _, _ = _world(monkeypatch, tmp_path, _mask((896, 1152), EYES))
    original = fake.__call__

    def html(request):
        if request.url.path == "/api/object_info":
            return httpx.Response(200, content=b"<html>proxy</html>")
        return original(request)

    monkeypatch.setattr(server, "_client", lambda: ComfyClient(
        "http://comfy.test", transport=httpx.MockTransport(html)))
    guide = await server.get_guide("anima")
    assert "inpaint" in guide and "Parts can be found here" not in guide


@pytest.mark.parametrize("box, words", [
    ([700, 100, 100, 100], "upper right of the image"),
    ([0, 450, 100, 100], "left side of the image"),
    ([450, 450, 100, 100], "center of the image"),
    ([450, 850, 100, 100], "lower middle of the image"),
    ([0, 0, 1000, 200], "upper part of the image, across its whole width"),
    ([700, 0, 300, 1000], "right side of the image, over its whole height"),
    ([10, 10, 980, 980], "most of the image"),
])
def test_the_place_of_a_region_in_words(box, words):
    assert areas.place(box, (1000, 1000)) == words
