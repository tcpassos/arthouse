"""A place's view made from its main picture by the `angles` package: the choices
written into the prompt by `sets`, the Elements page's `angle` action, the view
marked when the main picture changes, and an image of the package edited like an
imported one."""
from __future__ import annotations

import asyncio
import json

import httpx

from arthouse import elements as elements_mod
from arthouse import elements_page, elements_server, server
from arthouse import elements_work as work
from arthouse.modelpkg import load_package
from arthouse.render import generate as gen_mod
from arthouse.render import workflow as workflow_mod
from arthouse.render.client import ComfyClient
from tests.test_edit import world  # noqa: F401  (a fixture)
from tests.test_elements_page import _out, _page, _settle
from tests.test_render import MODELS_DIR, FakeComfy


def test_each_choice_writes_its_piece_of_the_prompt():
    pkg = load_package(MODELS_DIR / "angles")
    graph = workflow_mod.build(pkg, "angle", {"turn": "left", "height": "high",
                                              "distance": "farther", "seed": 1},
                               {"image": "up.png"})
    assert graph["20"]["inputs"]["string_a"] == "<sks> front-left quarter view"
    assert graph["20"]["inputs"]["string_b"] == "high-angle shot"
    assert graph["21"]["inputs"]["string_b"] == "wide shot"
    part = workflow_mod.build(pkg, "angle_part", {"part": "the counter", "seed": 1},
                              {"image": "up.png"})
    assert part["22"]["inputs"]["string_b"] == "the counter"
    assert part["21"]["inputs"]["string_b"] == "close-up"   # the default: what was tested
    assert part["20"]["inputs"]["string_a"] == "<sks> front view"
    assert pkg.workflows()["angle"].output.type == "image"


class _AngleComfy(FakeComfy):
    """Takes uploads, and saves the view under node 17 as the angles workflows do."""

    def __init__(self) -> None:
        super().__init__(polls_before_done=0, outputs={
            "17": {"images": [{"filename": "a.png", "subfolder": "", "type": "output"}]}})
        self.uploaded: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/upload/image":
            self.uploaded.append("x")
            return httpx.Response(200, json={"name": f"up{len(self.uploaded)}.png"})
        return super().__call__(request)


def _place(world, monkeypatch):  # noqa: F811
    _, cfg, source = world
    fake = _AngleComfy()
    monkeypatch.setattr(server, "_client", lambda: ComfyClient(
        "http://comfy.test", transport=httpx.MockTransport(fake)))

    async def info(client=None):
        return {}
    monkeypatch.setattr(server, "_object_info", info)
    monkeypatch.setattr(workflow_mod, "missing", lambda *a, **k: {})
    elements_server.elements("add", name="Cafe", kind="place", traits="small wooden cafe",
                             generation_id=source.id)
    return fake, cfg, elements_mod.find(cfg.data_dir, "Cafe")


def test_a_view_is_made_from_the_main_picture_and_marked_when_it_changes(world, monkeypatch):  # noqa: F811
    fake, cfg, cafe = _place(world, monkeypatch)
    refused = _out(_page("angle", id=cafe.id, variant="same", text="Same", angle={}))
    assert refused["code"] == "angle_unchanged"
    out = _page("angle", id=cafe.id, variant="da-esquerda", text="Da esquerda",
                angle={"turn": "left", "height": "high"})
    assert out.is_error is False, _out(out)
    _settle(cafe.id)
    cafe = elements_mod.load(cfg.data_dir, cafe.id)
    var = cafe.variants["da-esquerda"]
    assert var.name == "Da esquerda" and var.angle.turn == "left" and not var.pictures
    sent = [s["prompt"] for s in fake.submitted]
    assert len(sent) == 2 and sent[0]["20"]["inputs"]["string_a"] == \
        "<sks> front-left quarter view"
    seen = json.loads(elements_page.elements_view())["entries"][0]
    cands = [c for c in seen["candidates"] if c["variant"] == "da-esquerda"]
    assert len(cands) == 2
    assert not {c["generation_id"] for c in cands} & set(server._recent_media("image"))
    # Chosen as the view's picture: made from today's main picture, so not marked.
    saved = _out(_page("save", id=cafe.id, seen=cafe.version, variants={
        "da-esquerda": {"picture": {"generation_id": cands[0]["generation_id"]}}}))
    view = next(v for v in saved["entry"]["variants"] if v["key"] == "da-esquerda")
    assert view["angle"]["turn"] == "left" and view["angle"]["stale"] is False
    # A new main picture: the view says it came from the one before.
    newer = gen_mod.Generation(id="20260101-000000-ffff", model="anima", status="done",
                               prompt_id="y", prompt="cafe", seed=1, size="wide", width=896,
                               height=512, images=[world[2].images[0]])
    gen_mod.save_generation(cfg.generations_dir, newer)
    cafe = elements_mod.load(cfg.data_dir, cafe.id)
    saved = _out(_page("save", id=cafe.id, seen=cafe.version,
                       picture={"generation_id": newer.id}))
    view = next(v for v in saved["entry"]["variants"] if v["key"] == "da-esquerda")
    assert view["angle"]["stale"] is True
    # Made again as it was: two more, from the main picture there is now.
    again = _page("angle", id=cafe.id, variant="da-esquerda")
    assert again.is_error is False, _out(again)
    _settle(cafe.id)
    assert len(fake.submitted) == 4


def test_a_part_of_the_place_becomes_the_view_s_words(world, monkeypatch):  # noqa: F811
    fake, cfg, cafe = _place(world, monkeypatch)
    out = _out(_page("angle", id=cafe.id, variant="lousa", text="Lousa",
                     angle={"part": "  the green   chalkboard ", "distance": "closer"}))
    assert out["variant"] == "lousa"
    _settle(cafe.id)
    var = elements_mod.load(cfg.data_dir, cafe.id).variants["lousa"]
    assert var.look == "the green chalkboard" and var.angle.part == "the green chalkboard"
    assert fake.submitted[0]["prompt"]["22"]["inputs"]["string_b"] == "the green chalkboard"
    taken = _out(_page("angle", id=cafe.id, variant="lousa", text="Lousa",
                       angle={"turn": "right"}))
    assert taken["code"] == "variant_taken"


def test_a_place_with_no_main_picture_cannot_make_a_view(world, monkeypatch):  # noqa: F811
    _place(world, monkeypatch)
    elements_server.elements("add", name="Plaza", kind="place", traits="a town plaza")
    plaza = elements_mod.find(server.settings().data_dir, "Plaza")
    out = _out(_page("angle", id=plaza.id, variant="de-cima", text="De cima",
                     angle={"height": "high"}))
    assert out["code"] == "no_main_picture"


def test_an_image_of_the_angles_package_is_edited_like_an_imported_one(world):  # noqa: F811
    _, cfg, source = world
    view = gen_mod.Generation(id="20260101-000000-eeee", model="angles", operation="angle",
                              workflow="angle", status="done", prompt_id="z", prompt="",
                              seed=1, size="", width=896, height=1152,
                              params={"turn": "left"}, images=[source.images[0]])
    gen_mod.save_generation(cfg.generations_dir, view)
    told = json.loads(asyncio.run(server.edit(view.id, "redraw"))[0])
    assert "has no prompt" in told["error"]
    assert work.ANGLES == "angles"


def test_a_view_the_queue_refuses_is_not_left_behind(world, monkeypatch):  # noqa: F811
    _fake, cfg, cafe = _place(world, monkeypatch)

    def full(items):
        raise work.WorkRefused("too many pictures waiting: wait for these", "busy")

    monkeypatch.setattr(work, "ask", full)
    out = _out(_page("angle", id=cafe.id, variant="de-cima", text="De cima",
                     angle={"height": "high"}))
    assert out["code"] == "busy"
    assert "de-cima" not in elements_mod.load(cfg.data_dir, cafe.id).variants
    dash = _out(_page("angle", id=cafe.id, variant="de-cima-", text="De cima",
                      angle={"height": "high"}))
    assert dash["status"] == "error"


def test_a_picture_being_made_is_not_collected_again_when_the_page_opens(world, monkeypatch):  # noqa: F811
    _fake, cfg, cafe = _place(world, monkeypatch)
    making = work.Item(kind=work.PORTRAIT, entry_id=cafe.id, variant="de-cima", gen_id="g-now")
    drafts = work.candidates(cfg.data_dir, cafe.id)
    drafts["pending"] = [{"id": making.id, "generation_id": "g-now", "variant": "de-cima"},
                         {"id": 1, "generation_id": "g-before", "variant": "lousa"}]
    work._write_drafts(cfg.data_dir, cafe.id, drafts)
    asked: list = []
    monkeypatch.setattr(work, "_current", making)
    monkeypatch.setattr(work, "_collected", False)
    monkeypatch.setattr(work, "ask", asked.append)
    work.collect_after_restart()
    assert [[i.gen_id for i in items] for items in asked] == [["g-before"]]


def test_the_model_runs_with_plain_attention_in_every_workflow():
    """Qwen Image Edit draws a black picture with SageAttention, which the chat image
    turns on for all of ComfyUI: each workflow sets plain attention for its model."""
    pkg = load_package(MODELS_DIR / "angles")
    for name in pkg.workflows():
        graph = pkg.graphs[name]
        samplers = [n for n in graph.values() if n["class_type"] == "KSampler"]
        assert len(samplers) == 1
        node = graph[samplers[0]["inputs"]["model"][0]]
        assert node["class_type"] == "ModelAttentionBackend"
        assert node["inputs"]["attention"] == "pytorch attention"
