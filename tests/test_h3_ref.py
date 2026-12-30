"""The h3_ref package (MiniMax H3 from references): a clip made from the pictures of the
elements its prompt names (@Name), with no start image: which pictures go in, the prompt the
model reads, the graph, the record, and what is refused."""
from __future__ import annotations

import json
import re

import httpx
import pytest
import yaml

from arthouse import elements as elements_mod
from arthouse import elements_server, finishing, modelpkg, server
from arthouse.modelpkg import Forms, PackageError, load_package
from arthouse.render import generate as gen_mod
from arthouse.render import workflow as workflow_mod
from arthouse.render.client import ComfyClient
from arthouse.settings import PROJECT_ROOT
from tests.test_run_workflow import URL, Comfy

MODELS = PROJECT_ROOT / "models"
WORKFLOW = "h3_ref.elements_to_video"
OWN = "minimax_h3_ref2va_pruned_w6a8.safetensors"

LIA = "a young adult woman with straight dark brown hair"
NINA = "a young adult woman with green eyes and freckles"
CAFE = "a small sunlit cafe with a large window"
PROMPT = """summary: @Lia hands a letter to @Nina inside @Cafe, in a single shot.

detailed_description:
2D-animated anime, warm afternoon sunlight.
[Shot 1] A medium shot inside @Cafe. @Lia offers the envelope. @Nina takes it.

overall_soundscape: Quiet cafe murmur. Nobody speaks.

non_diegetic_music: N/A"""
_PERSON = ("fully_preserved - the face, hair, distinguishing marks, clothes and drawing or "
           "photographic style are kept from every angle; the pose and the background of the "
           "reference picture are not copied.")
#: The form the clips a person approved were made with (24/12/2026).
SENT = f"""subject_definitions:
<Subject 1> is {LIA}, shown in <Picture 1>.
<Subject 2> is {NINA}, shown in <Picture 2>.
<Subject 3> is {CAFE}, shown in <Picture 3>.

summary:
[reference generation] <Subject 1> hands a letter to <Subject 2> inside <Subject 3>, in a single shot.

retention_analysis:
<Subject 1> (appears in [Shot 1]): {_PERSON}
<Subject 2> (appears in [Shot 1]): {_PERSON}
<Subject 3> (appears in [Shot 1]): fully_preserved - the architecture, furniture, materials, colours and light are kept; the point of view changes with the camera.

detailed_description:
2D-animated anime, warm afternoon sunlight.
[Shot 1] A medium shot inside <Subject 3>. <Subject 1> offers the envelope. <Subject 2> takes it.

overall_soundscape: Quiet cafe murmur. Nobody speaks.

non_diegetic_music: N/A"""


def _refs():
    return load_package(MODELS / "h3_ref").workflows()["elements_to_video"].references


@pytest.fixture
def world(monkeypatch, tmp_path):
    monkeypatch.setenv("ARTHOUSE_MODELS_DIR", str(MODELS))
    monkeypatch.setenv("ARTHOUSE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("ARTHOUSE_RENDER_WAIT", "0.2")
    monkeypatch.setattr(server, "_settings", None)
    monkeypatch.setattr(server, "_packages", None)
    fake = Comfy()
    graph = json.loads((MODELS / "h3_ref" / "elements_to_video.json").read_text("utf-8"))
    fake.nodes = {**{node["class_type"]: {} for node in graph.values()},
                  "LoadImage": {"image": [["a.png"], {"image_upload": True}]}}

    def client(*_):
        return ComfyClient(URL, transport=httpx.MockTransport(_with_output(fake)))
    monkeypatch.setattr(server, "_client", client)
    monkeypatch.setattr(server, "_client_of", client)
    return fake


def _with_output(fake):
    """The run ends in this package's own save node."""
    def answer(request):
        response = fake(request)
        if not request.url.path.startswith("/api/history/"):
            return response
        body = response.json()
        for entry in body.values():
            entry["outputs"] = {"20": entry["outputs"]["9"]}
        return httpx.Response(200, json=body)
    return answer


def _picture(gen_id: str, model: str = "anima") -> str:
    cfg = server.settings()
    cfg.images_dir.mkdir(parents=True, exist_ok=True)
    file = cfg.images_dir / f"{gen_id}.png"
    from PIL import Image
    Image.new("RGB", (8, 8)).save(file)
    gen_mod.save_generation(cfg.generations_dir, gen_mod.Generation(
        id=gen_id, model=model, status="done", prompt_id="p", prompt="x", seed=1, size="",
        width=8, height=8, images=[str(file)]))
    return gen_id


def _add(name, kind, look, n=None, model="anima"):
    out = elements_server.elements(
        "add", name=name, kind=kind, traits=look,
        generation_id=_picture(f"20260101-000000-{n:04x}", model) if n else None)
    assert "error" not in json.loads(out[0]), out


def _cast(model="anima"):
    _add("Cafe", "place", CAFE, 1, model)
    _add("Lia", "character", LIA, 2, model)
    _add("Nina", "character", NINA, 3, model)


def _read(prompt):
    return elements_server.for_references(
        prompt, _refs(), load_package(MODELS / "h3_ref").prompt_fields)


async def _run(prompt, **inputs):
    return json.loads((await server.run_workflow(WORKFLOW, {"prompt": prompt, **inputs}))[0])


# --- the package --------------------------------------------------------------------------

def test_the_inputs_ask_for_no_image():
    pkg = load_package(MODELS / "h3_ref")
    specs = workflow_mod.inputs_of(pkg, "elements_to_video")
    assert list(specs) == ["prompt", "seed", "model", "megapixels", "steps", "sampler",
                           "speed_lora", "aspect", "seconds", "speech"]
    assert not any(spec.type == "image" for spec in specs.values())
    assert pkg.timeline is None and "lora" not in pkg.library


def test_it_shares_every_file_but_the_model_with_h3():
    def files(name):
        config = json.loads((MODELS / name / "comfyforge.json").read_text("utf-8"))
        return {(m["category"], m["url"], m["sha256"]) for m in config["models"]}
    [only] = files("h3_ref") - files("h3")
    assert only[0] == "diffusion_models" and only[1].endswith(OWN)


def test_the_graph_is_h3s_but_for_the_model_and_the_node_that_follows():
    mine, theirs = (json.loads((MODELS / a / b).read_text("utf-8")) for a, b in (
        ("h3_ref", "elements_to_video.json"), ("h3", "text_to_video.json")))
    assert mine.keys() == theirs.keys()
    assert {k for k in mine if mine[k] != theirs[k]} == {"1", "15"}
    assert mine["15"]["inputs"]["audio_vae"] == ["4", 0]


def test_the_guides_example_is_in_the_form_the_server_takes(world):
    _cast()
    guide = (MODELS / "h3_ref" / "guide.md").read_text("utf-8")
    example = re.search(r"```\n(summary:.*?)```", guide, re.DOTALL).group(1)
    pkg = load_package(MODELS / "h3_ref")
    assert all(f"{field}:" in example for field in pkg.prompt_fields)
    assert len(_read(example).pictures) == 3


@pytest.mark.parametrize("change,says", [
    ({"into": {"class_type": "Nope", "input": "x_{i}"}}, "one node of type Nope"),
    ({"into": {"class_type": "MiniMaxH3ReferenceToVideo", "input": "x"}}, "{i}"),
    ({"name": "<Subject>"}, "{n}"),
    ({"text": [{"put": "x"}]}, "before"),
])
def test_a_declaration_that_cannot_work_is_refused_at_load(tmp_path, change, says):
    import shutil
    root = tmp_path / "h3_ref"
    shutil.copytree(MODELS / "h3_ref", root)
    raw = yaml.safe_load((root / "model.yaml").read_text("utf-8"))
    raw["operations"]["elements_to_video"]["references"].update(change)
    (root / "model.yaml").write_text(yaml.safe_dump(raw), "utf-8")
    with pytest.raises(PackageError, match=re.escape(says)):
        load_package(root)


# --- the prompt and the pictures ------------------------------------------------------------

def test_the_prompt_is_in_the_form_that_was_tested(world):
    _cast()
    found = _read(PROMPT)
    assert found.prompt == SENT
    # people first, though the place may be named before them
    assert [about["name"] for _, about in found.pictures] == ["@Lia", "@Nina", "@Cafe"]
    assert found.notes == ["by their pictures: @Lia, @Nina, @Cafe"]
    assert all(path.is_file() for path, _ in found.pictures)


def test_the_form_is_the_same_with_the_text_on_the_next_line(world):
    _cast()
    assert _read(PROMPT.replace("summary: ", "summary:\n")).prompt == SENT


def test_three_pictures_go_in_and_the_rest_go_by_their_words(world):
    _cast()
    _add("Cup", "object", "a chipped blue cup", 4)
    _add("Ink", "style", "loose ink lines", 5)
    _add("Max", "character", "an old man in a grey coat")
    found = _read(PROMPT.replace("@Nina takes it.", "@Nina takes it, @Cup beside @Max, in @Ink."))
    assert [about["name"] for _, about in found.pictures] == ["@Lia", "@Nina", "@Cafe"]
    assert "@" not in found.prompt
    assert "the object beside Max, in this style." in found.prompt
    before = found.prompt.split("\n\noverall_soundscape:")[0]
    for words in ("the object: a chipped blue cup", "Max: an old man in a grey coat",
                  "style: loose ink lines"):
        assert words in before
    assert found.notes[1] == ("by their words: @Cup (only 3 pictures fit), @Max (no picture), "
                              "@Ink (a style)")


def test_an_object_with_a_picture_is_followed(world):
    _add("Cup", "object", "a chipped blue cup", 4)
    text = _read(PROMPT.replace("@Lia", "@Cup").replace("@Nina", "a woman")
                 .replace("@Cafe", "a cafe")).prompt
    assert "<Subject 1> is a chipped blue cup, shown in <Picture 1>." in text
    assert "<Subject 1> (appears in [Shot 1]): fully_preserved - the shape" in text


def test_a_name_with_spaces_and_an_element_without_words(world):
    _add("Mira Sol", "character", "", 6)
    text = _read(PROMPT.replace("@Lia", "@[Mira Sol]").replace("@Nina", "a man")
                 .replace("@Cafe", "a cafe")).prompt
    assert "<Subject 1> is the character, shown in <Picture 1>." in text
    assert "Mira" not in text


def test_who_is_only_spoken_of_keeps_the_name_and_brings_no_picture(world):
    _cast()
    line = "@Lia (S1) says: <d>[English] @Nina, come to the @Cafe</d>"
    found = _read(PROMPT.replace("@Lia offers the envelope. @Nina takes it.", line)
                  .replace("to @Nina inside @Cafe", "away").replace("inside @Cafe", "outside"))
    assert "<Subject 1> (S1) says: <d>[English] Nina, come to the Cafe</d>" in found.prompt
    assert [about["name"] for _, about in found.pictures] == ["@Lia"]


def test_a_view_of_a_place_without_a_picture_goes_by_its_words(world):
    _cast()
    elements_server.elements("add", name="Cafe", variant="counter", look="the wooden counter")
    found = _read(PROMPT.replace("@Cafe", "@Cafe:counter"))
    assert [about["name"] for _, about in found.pictures] == ["@Lia", "@Nina"]
    assert "the wooden counter" in found.prompt


def test_a_list_of_traits_reads_as_a_sentence(world):
    elements_server.elements("add", name="Mira", traits="amber eyes, silver hair",
                             look="black trench coat",
                             generation_id=_picture("20260101-000000-0007"))
    text = _read(PROMPT.replace("@Lia", "@Mira").replace("@Nina", "a man")
                 .replace("@Cafe", "a cafe")).prompt
    assert ("<Subject 1> is a character with amber eyes, silver hair, black trench coat, "
            "shown in <Picture 1>.") in text


@pytest.mark.parametrize("bold", ["**{}:**", "## {}:", "**{}:"])
def test_a_field_written_as_a_title_is_the_field(world, bold):
    _cast()
    text = PROMPT
    for field in load_package(MODELS / "h3_ref").prompt_fields:
        text = text.replace(f"{field}:", bold.format(field))
    assert _read(text).prompt == SENT


@pytest.mark.parametrize("change,says", [
    (("@Lia offers", "@Lia:winter offers"), "Lia is named with two looks"),
    (("@Lia", "@Lia:winter"), "@Lia:winter has no picture of its own"),
    (("@Lia offers", "<subject 4> offers"), "Write each element as its @Name"),
    (("@Nina takes it.", "[Shot 2] @Nina takes it."), "one shot"),
    (("summary:", "subject_definitions: x\n\nsummary:"), "has `subject_definitions:`"),
    (("@Nina takes it.", "Nina takes it."), "Nina is written without @"),
    (("@Nina", "@Zuleika"), "no one called @Zuleika"),
    (("[Shot 1] ", ""), "lacks `[Shot 1]`"),
    (("@Lia offers", "@Liaa offers"), "no one called @Liaa"),
])
def test_what_is_wrong_in_the_prompt_is_refused(world, change, says):
    _cast()
    elements_server.elements("add", name="Lia", variant="winter", look="a red coat")
    with pytest.raises(elements_mod.ElementError, match=re.escape(says)):
        _read(PROMPT.replace(*change))


def test_what_a_sign_says_is_the_texts_own(world):
    _cast()
    sign = 'takes it under a sign reading "@lua_nova, by Nina".'
    found = _read(PROMPT.replace("takes it.", sign))
    assert sign in found.prompt and len(found.notes) == 1


def test_fields_in_another_order_are_refused(world):
    _cast()
    first, *rest = PROMPT.split("\n\n")
    with pytest.raises(elements_mod.ElementError, match="in this order: `summary:`"):
        _read("\n\n".join([*rest, first]))


# --- the run --------------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_a_run_sends_the_pictures_and_keeps_what_was_written(world):
    _cast()
    out = await _run(PROMPT, seed=7)
    assert out["status"] == "done", out
    graph = world.graphs[0]
    node = graph["15"]["inputs"]
    assert node["prompt"] == SENT
    loaded = [graph[node[f"ref_images.ref_image_{i}"][0]] for i in range(3)]
    assert [n["class_type"] for n in loaded] == ["LoadImage"] * 3
    assert [n["inputs"]["image"] for n in loaded] == world.uploads and len(world.uploads) == 3
    assert "ref_images.ref_image_3" not in node
    # nothing of the recorded line is sent when there is none
    assert not {"70", "79"} & graph.keys()
    gen = gen_mod.load_generation(server.settings().generations_dir, out["generation_id"])
    assert gen.prompt == PROMPT and gen.prompt_sent == SENT
    assert gen.elements == ["@Lia", "@Nina", "@Cafe"]
    assert [r["from_generation"] for r in gen.references] == [
        "20260101-000000-0002", "20260101-000000-0003", "20260101-000000-0001"]
    # the call to send again has the names, not the subjects
    assert workflow_mod.call_of(gen)["arguments"]["inputs"]["prompt"] == PROMPT
    # what the person is shown as read is what was sent
    assert server._model_read(gen)[0]["text"] == SENT
    assert "h3.extend" in out["draft"] and "not the elements' pictures" in out["draft"]
    assert "; or continuing it." not in out["draft"]


@pytest.mark.asyncio
@pytest.mark.parametrize("model,look", [("anima", "anime"), ("krea2", "realistic")])
async def test_the_upscaler_goes_by_the_look_of_the_pictures(world, model, look):
    _cast(model)
    out = await _run(PROMPT)
    gen = gen_mod.load_generation(server.settings().generations_dir, out["generation_id"])
    assert finishing._look(gen, set(), 0) == look


@pytest.mark.asyncio
async def test_a_prompt_that_names_no_one_with_a_picture_runs_nothing(world):
    _cast()
    _add("Max", "character", "an old man in a grey coat")
    for prompt in (re.sub("@(Lia|Nina|Cafe)", "someone", PROMPT),
                   re.sub("@(Lia|Nina|Cafe)", "@Max", PROMPT)):
        out = await _run(prompt)
        assert out["status"] == "error" and "names none with a picture" in out["problems"][0]
        assert "@Lia" in out["problems"][0] and "Nothing was run" in out["problems"][0]
    assert not world.graphs and not world.uploads


@pytest.mark.asyncio
async def test_a_prompt_without_the_fields_is_sent_back_to_the_guide(world):
    _cast()
    out = await _run("@Lia waves")
    assert "`detailed_description:`" in out["problems"][0] and not world.graphs


@pytest.mark.asyncio
async def test_a_call_sent_again_after_a_rename_is_refused_with_the_name(world):
    _cast()
    first = await _run(PROMPT)
    gen = gen_mod.load_generation(server.settings().generations_dir, first["generation_id"])
    elements_server.elements("update", name="Nina", new_name="Zuleika")
    again = workflow_mod.call_of(gen)["arguments"]
    out = json.loads((await server.run_workflow(again["workflow"], again["inputs"]))[0])
    assert out["status"] == "error" and "@Nina" in out["problems"][0]
    assert len(world.graphs) == 1


def test_a_recorded_line_and_the_pictures_go_in_together():
    pkg = load_package(MODELS / "h3_ref")
    values = {k: s.default for k, s in workflow_mod.inputs_of(pkg, "elements_to_video").items()
              if s.default is not None}
    graph = workflow_mod.build(pkg, "elements_to_video",
                               {**values, "prompt": "x", "seed": 1, "speech": "g1"},
                               {"speech": "line.flac"}, pictures=["a.png", "b.png"])
    assert graph["70"]["inputs"]["audio"] == "line.flac"
    assert graph["10"]["inputs"]["latent_image"] == ["79", 0]
    assert graph["18"]["inputs"]["audio"] == ["75", 0]
    links = [graph["15"]["inputs"][f"ref_images.ref_image_{i}"][0] for i in range(2)]
    assert [graph[i]["inputs"]["image"] for i in links] == ["a.png", "b.png"]


# --- what the chat reads ----------------------------------------------------------------------

@pytest.mark.asyncio
async def test_the_chat_is_told_when_to_use_it(monkeypatch, world):
    async def ready():
        return {f"{n}.{w}": [] for n, p in server.packages().items() for w in p.workflows()}
    monkeypatch.setattr(server, "_workflow_states", ready)
    text = "\n".join(await server._video_lines())
    line = next(x for x in text.splitlines() if x.startswith("- `h3_ref`"))
    assert "up to 3 elements named in the prompt (@Name)" in line and "10 s a call" in line
    assert f"no image given to start from: `{WORKFLOW}`" in text
    assert text.index(WORKFLOW) < text.index("Choose the video model")

    async def alone():
        return {name: [] if name == WORKFLOW else ["x"] for name in await ready()}
    monkeypatch.setattr(server, "_workflow_states", alone)
    monkeypatch.setattr(server, "_lacks_package_files", lambda *_: False)
    assert "one of the others" not in "\n".join(await server._video_lines())

    async def without():
        return {name: ["x"] if name == WORKFLOW else [] for name in await ready()}
    monkeypatch.setattr(server, "_workflow_states", without)
    monkeypatch.setattr(server, "_lacks_package_files", lambda *_: False)
    assert "no image given to start from" not in "\n".join(await server._video_lines())


def test_an_element_kept_with_a_picture_leads_here(world):
    _cast()
    out = elements_server.elements("update", name="Lia", look=LIA + " in a coat")
    entry = elements_mod.find(server.settings().data_dir, "Lia")
    assert WORKFLOW in elements_server._cast_next(entry, None), out


def test_a_hybrid_is_of_both_forms():
    h3 = load_package(MODELS / "h3").library["model"].forms
    ref = load_package(MODELS / "h3_ref").library["model"].forms
    hybrid = "minimax_h3_ref2va_v3_pruned_hybrid_int8.safetensors"
    assert h3.other_in(hybrid) is None and ref.other_in(hybrid) is None
    assert ref.other_in(hybrid.replace("ref2va", "fl2va")) is None
    assert h3.other_in(OWN) == "ref2va" and ref.other_in(OWN) is None
    assert ref.other_in("minimax_h3_fl2va_bf16.safetensors") == "fl2va"
    # the page may be the only one to say it
    assert h3.other_in("dasiwa_ref2va.safetensors", "DaSiWa v4 Hybrid") is None
    assert (h3.both_in, ref.both_in) == ("h3_ref", "h3")
    plain = Forms(own=["a"], other=["b"], help="x")
    assert plain.other_in("b_hybrid") == "b" and not plain.both_forms("b_hybrid")


def test_references_take_only_a_known_kind():
    with pytest.raises(ValueError):
        modelpkg.References.model_validate({**_refs().model_dump(), "keep": {"style": "x"}})


def test_the_catalog_says_the_words_of_each_form():
    """comfyforge tells by them which of the two packages a workflow's file is for."""
    from arthouse import catalog
    mains = {p["name"]: p["main"][0] for p in catalog.build_index(MODELS)["packages"] if p.get("main")}
    assert mains["h3"]["forms"] == {"own": ["fl2va", "fl2v"], "other": ["ref2va", "ref2v"],
                                    "both": ["hybrid"]}
    assert mains["h3_ref"]["forms"]["own"] == mains["h3"]["forms"]["other"]
    assert "forms" not in mains["anima"]
