"""`render` with elements named in its prompt (@Name): put together as a scene's picture
is, against a fake ComfyUI; and what a finished image offers to keep in the elements."""
from __future__ import annotations

import json

import pytest

from arthouse import elements as elements_mod
from arthouse import elements_server, pages, server
from arthouse.render import generate as gen_mod
from tests.test_edit import world  # noqa: F401  (a fixture)

ROLE_REF = "anima-role-ref-kv-v2.0.safetensors"


def _told(result) -> dict:
    return json.loads(result[0])


def _mira(source_id: str) -> None:
    elements_server.elements("add", name="Mira", traits="green eyes, freckles",
                             look="yellow raincoat", generation_id=source_id)


@pytest.mark.asyncio
async def test_a_render_that_names_an_element_brings_its_words_image_and_loras(world):  # noqa: F811
    fake, cfg, source = world
    fake.files += [ROLE_REF, "mira-v1.safetensors"]
    _mira(source.id)
    elements_server.elements("update", name="Mira",
                             lora={"name": "mira-v1.safetensors", "strength": 0.8,
                                   "trigger": "m1ra"})
    out = _told(await server.render("@Mira on a beach at sunset", package="anima"))
    assert out["status"] == "done", out
    sent = json.dumps(fake.submitted[-1])
    assert "the character on a beach at sunset" in sent and "green eyes, freckles" in sent
    assert "m1ra" in sent and "mira-v1.safetensors" in sent and "@Mira" not in sent
    assert "AnimaRoleRefKVApply" in sent
    assert "Mira by its image" in out["notes"]
    gen = gen_mod.load_generation(cfg.generations_dir, out["generation_id"])
    assert gen.elements == ["@Mira"] and gen.scene == "@Mira on a beach at sunset"
    assert gen.control["kind"] == "character"
    ref = gen_mod.load_generation(cfg.generations_dir, gen.control["generation_id"])
    assert ref.operation == elements_server.CAST_REF
    # A character kept in the elements is not offered to be kept again.
    assert "offer" not in out.get("next", "")


@pytest.mark.asyncio
async def test_an_at_sign_that_names_no_one_is_the_prompts_own(world):  # noqa: F811
    fake, _, source = world
    _mira(source.id)
    out = _told(await server.render("a sign reading @cafe_lua, 1girl", package="anima"))
    assert out["status"] == "done" and "@cafe_lua" in json.dumps(fake.submitted[-1])
    # Near a name: a slip, said before anything is sent.
    sent = len(fake.submitted)
    slip = _told(await server.render("@Mria waves", package="anima"))
    assert "no one called @Mria" in slip["error"] and len(fake.submitted) == sent
    elements_server.elements("add", name="Mira", variant="rain", look="wet hair")
    wrong = _told(await server.render("@Mira:winter waves", package="anima"))
    assert "no variant" in wrong["error"]


@pytest.mark.asyncio
async def test_without_elements_a_prompt_goes_as_written(world):  # noqa: F811
    fake, _, _ = world
    out = _told(await server.render("@Mira waves", package="anima"))
    assert out["status"] == "done" and "@Mira waves" in json.dumps(fake.submitted[-1])
    assert out.get("notes") is None


@pytest.mark.asyncio
async def test_a_control_given_keeps_the_picture_when_the_package_takes_both(world):  # noqa: F811
    fake, cfg, source = world
    fake.files += [ROLE_REF]
    _mira(source.id)
    # lines + character: a pair the package takes.
    out = _told(await server.render("@Mira waves", package="anima",
                                    control={"generation_id": source.id, "kind": "lines"}))
    assert out["status"] == "done", out
    gen = gen_mod.load_generation(cfg.generations_dir, out["generation_id"])
    assert [c["kind"] for c in gen.control] == ["lines", "character"]
    assert out["size"] == source.size          # the followed image decides the size
    # A control given without its kind (the usual way) still joins the entry's.
    bare = _told(await server.render("@Mira waves", package="anima",
                                     control={"generation_id": source.id}))
    assert bare["status"] == "done", bare
    # pose + character: not a pair, so Mira goes by her words, and it says so.
    found = await elements_server.for_render(
        "@Mira waves", package="anima", size=None, params=None, scene=None,
        control={"generation_id": source.id, "kind": "pose"})
    assert found.control == {"generation_id": source.id, "kind": "pose"}
    assert any("pose control given" in n for n in found.notes)
    assert "green eyes" in found.prompt


@pytest.mark.asyncio
async def test_a_characters_own_model_file_and_the_callers_loras_win(world):  # noqa: F811
    fake, _, source = world
    fake.files += [ROLE_REF, "nova.safetensors", "mira-v1.safetensors"]
    _mira(source.id)
    elements_server.elements("update", name="Mira", model={"file": "nova.safetensors",
                                    "params": {"steps": 30, "cfg": 4.0}})
    elements_server.elements("update", name="Mira",
                             lora={"name": "mira-v1.safetensors", "strength": 0.8})
    found = await elements_server.for_render(
        "@Mira waves", package="anima", size="square", scene=None, control=None,
        params={"loras": [{"name": "loras/mira-v1.safetensors", "strength": 0.3}]})
    assert found.params["model"] == "nova.safetensors"
    assert found.params["loras"] == [{"name": "loras/mira-v1.safetensors", "strength": 0.3}]
    assert found.size == "square"
    # The file asked for wins over the character's.
    asked = await elements_server.for_render(
        "@Mira waves", package="anima", size=None, scene=None, control=None,
        params={"model": "anima-turbo-v1.2b.safetensors"})
    assert asked.params["model"] == "anima-turbo-v1.2b.safetensors"


@pytest.mark.asyncio
async def test_versions_of_a_render_with_elements_carry_its_notes(world):  # noqa: F811
    fake, _, source = world
    fake.files += [ROLE_REF]
    _mira(source.id)
    out = _told(await server.render("@Mira waves", package="anima", count=2))
    assert all("Mira by its image" in v["notes"] for v in out["versions"])


@pytest.mark.asyncio
async def test_a_character_followed_from_an_earlier_picture_is_offered_to_keep(world):  # noqa: F811
    fake, _, source = world
    fake.files += [ROLE_REF]
    out = _told(await server.render("1girl, beach", package="anima",
                                    control={"generation_id": source.id, "kind": "character"}))
    assert "keep them in the elements" in out["next"]
    plain = _told(await server.render("1girl, beach", package="anima"))
    assert "elements" not in plain.get("next", "")
    # Once an entry is made from that picture, it is kept: nothing to offer.
    _mira(source.id)
    # Following a picture made from the elements offers nothing either.
    made = _told(await server.render("@Mira waves", package="anima"))
    from_entry = _told(await server.render(
        "1girl, beach", package="anima",
        control={"generation_id": made["generation_id"], "kind": "character"}))
    assert "elements" not in from_entry.get("next", "")
    kept = _told(await server.render("1girl, beach", package="anima",
                                     control={"generation_id": source.id, "kind": "character"}))
    assert "elements" not in kept.get("next", "")


@pytest.mark.asyncio
async def test_a_character_lora_no_entry_holds_is_offered_to_keep(world, monkeypatch):  # noqa: F811
    fake, cfg, source = world
    fake.files += ["frieren-v2.safetensors"]
    key = "civitai:1234"
    monkeypatch.setattr(server, "_page_key", lambda folder, name: key)
    pages_seen = {key: {"source": "civitai", "origin": None, "tags": ["Character", "anime"],
                        "trained_words": []}}
    monkeypatch.setattr(pages, "kept", lambda data_dir, k: pages_seen.get(k))
    params = {"loras": [{"name": "frieren-v2.safetensors", "strength": 1.0}]}
    out = _told(await server.render("1girl, library", package="anima", params=params))
    assert "frieren-v2.safetensors" in out["next"] and "elements" in out["next"]
    # Once an entry holds it, nothing is offered.
    elements_server.elements("add", name="Frieren", traits="elf, white hair",
                             generation_id=source.id)
    elements_server.elements("update", name="Frieren",
                             lora={"name": "loras/Frieren-V2.safetensors", "strength": 1.0})
    assert elements_mod.find(cfg.data_dir, "Frieren").loras
    again = _told(await server.render("1girl, library", package="anima", params=params))
    assert "elements" not in again.get("next", "")
    # A LoRA whose page calls it a style is not a character.
    pages_seen[key]["tags"] = ["style"]
    elements_server.elements("remove", name="Frieren")
    style = _told(await server.render("1girl, library", package="anima", params=params))
    assert "elements" not in style.get("next", "")


def test_lora_names_compare_without_folder_case_or_extension_only():
    assert server.lora_stem("loras/Char-V2.safetensors") == "char-v2"
    assert server.lora_stem("char.v2") != server.lora_stem("char.v3")


def test_civitai_pages_keep_the_models_tags():
    record = pages._civitai_record({"id": 1, "modelId": 2, "trainedWords": []},
                                   {"tags": ["character", 3, "anime"]})
    assert record["tags"] == ["character", "anime"]
