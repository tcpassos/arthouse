"""A style kept as a recipe: taken from a picture (its model file, LoRAs, values and
negative), used by @Name in a render, and what is said when a file is gone."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from arthouse import elements as elements_mod
from arthouse import elements_page, elements_server, recipes, server
from arthouse.render import generate as gen_mod
from tests.test_edit import world  # noqa: F401  (a fixture)

ROLE_REF = "anima-role-ref-kv-v2.0.safetensors"
SNAPREF = "snapref_v2s_pre1_fp8.safetensors"
NOVA, TURBO = "nova.safetensors", "anima-turbo-v1.2b.safetensors"
WASH, MIRA = "wash.safetensors", "mira-v1.safetensors"


def _told(result) -> dict:
    return json.loads(result[0])


def _sampler(fake) -> dict:
    return next(n["inputs"] for n in fake.submitted[-1].values() if n["class_type"] == "KSampler")


def _files(fake) -> dict[str, float]:
    """The LoRAs the last graph loads, and its model file at None."""
    nodes = fake.submitted[-1].values()
    return {**{n["inputs"]["lora_name"]: n["inputs"]["strength_model"] for n in nodes
               if n["class_type"] == "LoraLoaderModelOnly"},
            None: next(n["inputs"]["unet_name"] for n in nodes if n["class_type"] == "UNETLoader")}


async def _good_one(fake, prompt="1girl, watercolor, wet paper", **more) -> str:
    """A picture made with a file, values, a negative and a LoRA of its own."""
    fake.files += [ROLE_REF, SNAPREF, NOVA, WASH, MIRA]
    args = {"negative_prompt": "blurry", "size": "wide", "seed": 7, "params": {
        "model": NOVA, "steps": 28, "cfg": 5.0, "loras": [{"name": WASH, "strength": 0.7}]}}
    out = _told(await server.render(prompt, package="anima", **{**args, **more}))
    assert out["status"] == "done", out
    return out["generation_id"]


def _keep(gen_id: str, name="Night Wash", **more) -> dict:
    return _told(elements_server.elements("add", name=name, traits="watercolor, wet paper",
                                          recipe_from=gen_id, **more))


def _entry(cfg, name="Night Wash") -> elements_mod.Entry:
    return elements_mod.find(cfg.data_dir, name)


@pytest.mark.asyncio
async def test_a_recipe_is_taken_from_a_picture_and_used_by_name(world):  # noqa: F811
    fake, cfg, _ = world
    out = _keep(await _good_one(fake))
    assert out["status"] == "done", out
    entry = _entry(cfg)
    assert entry.kind == "style" and entry.recipe.file == NOVA
    assert entry.recipe.params == {"steps": 28, "cfg": 5.0, "sampler": "euler",
                                   "scheduler": "simple"}
    assert entry.recipe.negative == "blurry"
    assert [(lo.name, lo.strength) for lo in entry.loras] == [(WASH, 0.7)]

    made = _told(await server.render("a fox in a forest, @[Night Wash]"))
    assert made["status"] == "done", made
    assert _files(fake) == {None: NOVA, WASH: 0.7}
    assert (_sampler(fake)["steps"], _sampler(fake)["cfg"]) == (28, 5.0)
    graph = json.dumps(fake.submitted[-1])
    assert "watercolor, wet paper" in graph and "blurry" in graph
    # The size and the seed are the picture's, not the recipe's; the cover is not followed.
    assert made["size"] != "wide" and made["seed"] != 7
    assert "control" not in made and "SnapRef" not in graph


@pytest.mark.asyncio
async def test_what_the_call_gives_wins(world):  # noqa: F811
    fake, _, _ = world
    _keep(await _good_one(fake))
    await server.render("a fox, @[Night Wash]", "text", params={
        "steps": 20, "loras": [{"name": WASH, "strength": 0.3}]})
    assert _files(fake) == {None: NOVA, WASH: 0.3}
    assert (_sampler(fake)["steps"], _sampler(fake)["cfg"]) == (20, 5.0)
    assert "blurry" not in json.dumps(fake.submitted[-1])
    # The values are for the recipe's file: another file runs with its own.
    out = _told(await server.render("a fox, @[Night Wash]", params={"model": TURBO}))
    assert _files(fake) == {None: TURBO, WASH: 0.7}
    assert (_sampler(fake)["steps"], _sampler(fake)["cfg"]) == (8, 1.0)
    assert any("stay out" in n for n in out["notes"])


@pytest.mark.asyncio
@pytest.mark.parametrize("noted", [True, False])
async def test_a_characters_lora_stays_with_the_character(world, noted):  # noqa: F811
    fake, cfg, source = world
    elements_server.elements("add", name="Mira", traits="green eyes", generation_id=source.id)
    elements_server.elements("update", name="Mira", lora={"name": MIRA, "strength": 0.8})
    gen_id = await _good_one(fake, "@Mira, watercolor")
    gen = gen_mod.load_generation(cfg.generations_dir, gen_id)
    assert {lo["name"] for lo in gen.params["loras"]} == {WASH, MIRA}
    assert gen.brought == [{"name": "Mira", "kind": "character", "loras": [MIRA]}]
    if noted:  # her LoRA is known to be hers even once she is gone
        elements_server.elements("remove", name="Mira")
    else:      # and in a picture made before renders noted it
        gen.brought = None
        gen_mod.save_generation(cfg.generations_dir, gen)
    out = _keep(gen_id)
    assert [lo.name for lo in _entry(cfg).loras] == [WASH]
    assert any(MIRA in s and "Mira's" in s for s in out["changed"])


@pytest.mark.asyncio
async def test_the_recipes_file_wins_over_the_characters(world):  # noqa: F811
    fake, _, source = world
    _keep(await _good_one(fake))
    fake.files.append("other.safetensors")
    elements_server.elements("add", name="Mira", traits="green eyes", generation_id=source.id)
    elements_server.elements("update", name="Mira", model={
        "file": "other.safetensors", "params": {"steps": 40}})
    out = _told(await server.render("@Mira waves, @[Night Wash]", package="anima"))
    assert _files(fake)[None] == NOVA and _sampler(fake)["steps"] == 28
    assert any("other.safetensors" in n and "not used" in n for n in out["notes"])


@pytest.mark.asyncio
async def test_a_file_that_is_gone_is_told_and_nothing_is_rendered(world):  # noqa: F811
    fake, cfg, _ = world
    _keep(await _good_one(fake))
    entry = _entry(cfg)
    entry.recipe.links[WASH] = "https://civitai.com/api/download/models/1"
    elements_mod.save(cfg.data_dir, entry)
    fake.files = [f for f in fake.files if f not in (NOVA, WASH)]
    sent = len(fake.submitted)
    out = _told(await server.render("a fox, @[Night Wash]"))
    assert out["status"] == "error" and len(fake.submitted) == sent
    assert NOVA in out["error"] and "models/1" in out["error"]
    assert "no download link is known" in out["error"]
    assert '[{"name": "wash.safetensors", "strength": 0}] in params.loras' in out["error"]
    # The usual file is offered only when it is there.
    assert f'params.model "{TURBO}"' in out["error"]
    fake.files.remove(TURBO)
    other = _told(await server.render("a fox, @[Night Wash]", package="anima"))["error"]
    assert "an installed file (list_library)" in other and TURBO not in other
    fake.files.append(TURBO)
    # Without them this once, as the message says.
    out = _told(await server.render("a fox, @[Night Wash]", params={
        "model": TURBO, "loras": [{"name": WASH, "strength": 0}]}))
    assert out["status"] == "done", out
    assert _files(fake) == {None: TURBO} and _sampler(fake)["steps"] == 8


@pytest.mark.asyncio
async def test_an_edited_picture_gives_the_recipe_of_the_first_one(world):  # noqa: F811
    fake, cfg, _ = world
    gen_id = await _good_one(fake)
    first = gen_mod.load_generation(cfg.generations_dir, gen_id)
    bigger = first.model_copy(update={"id": "20260101-000000-aaaa", "operation": "upscale",
                                      "source_id": gen_id, "params": {}})
    gen_mod.save_generation(cfg.generations_dir, bigger)
    out = _keep(bigger.id)
    entry = _entry(cfg)
    assert entry.recipe.params["steps"] == 28
    assert entry.pictures[0].from_generation == bigger.id
    assert any("changed after" in s for s in out["changed"])


def test_a_picture_arthouse_did_not_make_has_no_recipe(world):  # noqa: F811
    _, cfg, source = world
    brought = source.model_copy(update={"id": "20260101-000000-bbbb", "operation": server.IMPORT})
    gen_mod.save_generation(cfg.generations_dir, brought)
    assert "no recipe to keep" in _keep(brought.id)["error"]
    assert _entry(cfg) is None
    assert "only a style" in _told(elements_server.elements(
        "add", name="Mira", kind="character", recipe_from=source.id))["error"]


@pytest.mark.asyncio
async def test_the_same_picture_can_be_made_again(world):  # noqa: F811
    fake, _, _ = world
    _keep(await _good_one(fake))
    first = fake.submitted[-1]
    repeat = _told(elements_server.elements("list", name="Night Wash"))["entry"]["recipe"]["repeat"]
    out = _told(await server.render(**repeat))
    assert out["status"] == "done", out
    assert fake.submitted[-1] == first


@pytest.mark.asyncio
async def test_a_recipe_is_replaced_by_another_picture_s(world):  # noqa: F811
    fake, cfg, _ = world
    _keep(await _good_one(fake))
    old = _entry(cfg).pictures[0]
    gen_id = await _good_one(fake, params={"steps": 9, "cfg": 1.0})
    out = _told(elements_server.elements("update", name="Night Wash", recipe_from=gen_id))
    assert out["status"] == "done", out
    entry = _entry(cfg)
    assert entry.recipe.params["steps"] == 9 and entry.loras == []
    assert entry.recipe.negative == ""          # at cfg 1 the model does not read it
    assert entry.traits == "watercolor, wet paper"
    assert len(entry.pictures) == 1 and entry.pictures[0].file != old.file
    assert entry.pictures[0].view == elements_mod.COVER


@pytest.mark.asyncio
async def test_on_another_model_only_the_words_go_in(world):  # noqa: F811
    fake, cfg, _ = world
    _keep(await _good_one(fake))
    wanted = [(_entry(cfg), None)]
    used = recipes.use(wanted, server.image_packages()["krea2"], {"steps": 5})
    assert used.params == {"steps": 5} and used.negative is None
    assert "only its words" in used.notes[0]


@pytest.mark.asyncio
async def test_two_recipes_take_the_files_of_the_first(world):  # noqa: F811
    fake, _, _ = world
    _keep(await _good_one(fake))
    _keep(await _good_one(fake, params={"model": TURBO, "steps": 9}), name="Plain")
    out = _told(await server.render("a fox, @[Night Wash], @Plain"))
    assert _files(fake)[None] == NOVA and _sampler(fake)["steps"] == 28
    assert any(n.startswith("Plain brings its words") for n in out["notes"])


@pytest.mark.asyncio
async def test_a_style_that_follows_its_picture_still_does(world):  # noqa: F811
    fake, cfg, source = world
    elements_server.elements("add", name="Ink", kind="style", traits="ink", generation_id=source.id)
    gen_id = await _good_one(fake)
    _told(elements_server.elements("update", name="Ink", recipe_from=gen_id))
    entry = _entry(cfg, "Ink")
    assert entry.pictures[0].from_generation == source.id
    assert elements_server.own_anchor(entry, None) is not None


@pytest.mark.asyncio
async def test_the_page_keeps_the_recipe_and_the_file_says_who_uses_it(world):  # noqa: F811
    fake, cfg, source = world
    _keep(await _good_one(fake))
    entry = _entry(cfg)
    assert elements_page._entry_view(cfg.data_dir, entry, [])["photo"]
    old = entry.pictures[0].file
    elements_page._save(cfg.data_dir, entry.id, entry.version, {"look": "soft"}, {},
                        {"generation_id": source.id}, set())
    entry = _entry(cfg)
    assert entry.look == "soft" and entry.recipe.file == NOVA and entry.pictures[0].file != old
    assert entry.pictures[0].view == elements_mod.COVER
    model = server.image_packages()["anima"].library["model"]
    assert server._elements_with(model, NOVA) == ["Night Wash"]
    listed = _told(elements_server.elements("list"))["elements"][0]
    assert listed["recipe"] == f"anima, {NOVA}"


@pytest.mark.asyncio
async def test_a_lora_given_by_hand_stays_though_a_character_has_it(world):  # noqa: F811
    fake, cfg, source = world
    elements_server.elements("add", name="Mira", traits="green eyes", generation_id=source.id)
    elements_server.elements("update", name="Mira", lora={"name": WASH, "strength": 0.8})
    out = _keep(await _good_one(fake))
    assert [lo.name for lo in _entry(cfg).loras] == [WASH]
    assert any("also Mira's" in s and "Ask the user" in s for s in out["changed"])


@pytest.mark.asyncio
async def test_a_file_of_the_same_name_in_another_folder_is_another_file(world):  # noqa: F811
    fake, cfg, source = world
    hers, wash = "mira\\v1.safetensors", "wash\\v1.safetensors"
    fake.files += [hers, wash]
    elements_server.elements("add", name="Mira", traits="green eyes", generation_id=source.id)
    elements_server.elements("update", name="Mira", lora={"name": hers, "strength": 0.8})
    gen = gen_mod.load_generation(cfg.generations_dir, await _good_one(fake, "@Mira, watercolor"))
    gen.params["loras"] = [{"name": wash, "strength": 0.7}, {"name": hers, "strength": 0.8}]
    gen_mod.save_generation(cfg.generations_dir, gen)
    _keep(gen.id)
    assert [lo.name for lo in _entry(cfg).loras] == [wash]


@pytest.mark.asyncio
async def test_an_image_that_is_gone_changes_nothing(world):  # noqa: F811
    fake, cfg, _ = world
    first, second = await _good_one(fake), await _good_one(fake, params={"steps": 9})
    Path(gen_mod.load_generation(cfg.generations_dir, second).images[0]).unlink()
    assert _keep(second)["status"] == "error" and _entry(cfg) is None
    _keep(first)
    out = _told(elements_server.elements("update", name="Night Wash", recipe_from=second))
    assert out["status"] == "error" and _entry(cfg).recipe.params["steps"] == 28


def test_an_old_image_with_no_model_file_is_refused(world):  # noqa: F811
    _, cfg, source = world
    assert "which model file" in _keep(source.id)["error"] and _entry(cfg) is None


@pytest.mark.asyncio
async def test_the_file_the_call_names_picks_the_recipe(world):  # noqa: F811
    fake, _, _ = world
    _keep(await _good_one(fake))
    _keep(await _good_one(fake, params={"model": TURBO, "steps": 9}), name="Plain")
    out = _told(await server.render("a fox, @[Night Wash], @Plain", params={"model": TURBO}))
    assert _files(fake)[None] == TURBO and _sampler(fake)["steps"] == 9
    assert any("are Plain's" in n for n in out["notes"])


@pytest.mark.asyncio
async def test_a_variant_keeps_no_lora_of_the_recipe_before(world):  # noqa: F811
    fake, cfg, _ = world
    _keep(await _good_one(fake))
    elements_server.elements("add", name="Night Wash", variant="soft", look="pale")
    elements_server.elements("update", name="Night Wash", variant="soft",
                             lora={"name": WASH, "strength": 0.2})
    used = elements_mod.used_hash(cfg.data_dir, _entry(cfg), None, "krea2")
    gen_id = await _good_one(fake, params={"steps": 9})
    elements_server.elements("update", name="Night Wash", recipe_from=gen_id)
    entry = _entry(cfg)
    assert elements_mod.loras_for(entry, "anima", "soft") == []
    # Another cover does not make a scene's picture out of date.
    assert elements_mod.used_hash(cfg.data_dir, entry, None, "krea2") == used


@pytest.mark.asyncio
async def test_a_trigger_goes_in_once_and_leaves_with_its_lora(world):  # noqa: F811
    fake, cfg, _ = world
    _keep(await _good_one(fake))
    lora = {"name": WASH, "strength": 0.7, "trigger": "wash_v1"}
    elements_server.elements("update", name="Night Wash", lora=lora)

    async def made(**more):
        out = _told(await server.render("a fox, @[Night Wash]", **more))
        return gen_mod.load_generation(cfg.generations_dir, out["generation_id"])

    assert (await made()).prompt.count("wash_v1") == 1
    gen = await made(params={"loras": [{"name": WASH, "strength": 0}]})
    assert "wash_v1" not in gen.prompt and gen.brought == []
    assert [lo.trigger for lo in _entry(cfg).loras] == ["wash_v1"]   # only for that render
    elements_server.elements("update", name="Night Wash", traits="wash_v1, watercolor")
    assert (await made()).prompt.count("wash_v1") == 1


@pytest.mark.asyncio
async def test_a_lora_two_styles_share_is_loaded_once(world):  # noqa: F811
    fake, cfg, _ = world
    gen_id = await _good_one(fake)
    for name, strength in (("Night Wash", 0.7), ("Dawn", 0.4)):
        _keep(gen_id, name=name)
        elements_server.elements("update", name=name, lora={
            "name": WASH, "strength": strength, "trigger": "wash_v1"})
    out = _told(await server.render("a fox, @[Night Wash], @Dawn"))
    loads = [n for n in fake.submitted[-1].values() if n["class_type"] == "LoraLoaderModelOnly"]
    assert [n["inputs"]["strength_model"] for n in loads] == [0.7]
    gen = gen_mod.load_generation(cfg.generations_dir, out["generation_id"])
    assert gen.prompt.count("wash_v1") == 1
