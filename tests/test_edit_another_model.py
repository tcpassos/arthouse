"""`edit` with `package`: an image one model made, changed by another."""
from __future__ import annotations

import json

import pytest

from arthouse import server
from arthouse.render import edit
from arthouse.render import generate as gen_mod
from tests.test_edit import KREA2_UPSCALER, _summary, world  # noqa: F401

KREA2_FILE = "krea2_turbo_fp8_scaled.safetensors"


@pytest.mark.asyncio
async def test_another_model_changes_an_image_with_all_its_own_files(world):
    fake, cfg, source = world
    fake.files = [*fake.files, KREA2_FILE]
    source.params = {"steps": 10, "model": "anima-turbo-v1.2b.safetensors",
                     "loras": [{"name": "a.safetensors"}]}
    gen_mod.save_generation(cfg.generations_dir, source)

    swapped = _summary(await server.edit(source.id, "redraw", prompt="A girl.",
                                         params={"model": KREA2_FILE}))
    assert swapped["status"] == "error" and 'package: "krea2"' in swapped["error"]
    tags = _summary(await server.edit(source.id, "redraw", package="krea2"))
    assert tags["status"] == "error" and "no prompt for `krea2`" in tags["error"]
    assert not fake.submitted

    done = _summary(await server.edit(source.id, "redraw", prompt="A girl in a hat.",
                                      package="krea2"))
    assert done["status"] == "done" and done["model"] == "krea2"
    assert done["source_generation_id"] == source.id
    graph = fake.submitted[0]
    assert "anima" not in json.dumps(graph) and "a.safetensors" not in json.dumps(graph)
    by_type = {node["class_type"]: node["inputs"] for node in graph.values()}
    assert by_type["UNETLoader"]["unet_name"] == KREA2_FILE
    assert by_type["KSampler"]["steps"] == 8
    stored = gen_mod.load_generation(cfg.generations_dir, done["generation_id"])
    assert stored.negative_prompt is None and not stored.params["loras"]


@pytest.mark.asyncio
async def test_a_plain_upscale_by_another_model_keeps_what_made_the_image(world):
    fake, _, source = world
    fake.files = [*fake.files, KREA2_UPSCALER]
    fake.types = list(edit.UPSCALER_NODES)
    done = _summary(await server.edit(source.id, "upscale", package="krea2",
                                      prompt="A girl in a hat."))
    assert done["status"] == "done", done
    assert done["model"] == "anima" and done["params"] == source.params
    stored = gen_mod.load_generation(server.settings().generations_dir, done["generation_id"])
    assert stored.prompt == source.prompt                    # Anima's words stay Anima's


@pytest.mark.asyncio
async def test_an_empty_package_is_the_images_own(world):
    done = _summary(await server.edit(world[2].id, "redraw", package=""))
    assert done["status"] == "done" and done["params"]["steps"] == 10


@pytest.mark.asyncio
async def test_render_refuses_another_models_file(world):
    fake, _, _ = world
    told = _summary(await server.render(prompt="1girl", package="anima",
                                        params={"model": f"sub/{KREA2_FILE}"}))
    assert told["status"] == "error" and 'package: "krea2"' in told["error"]
    assert not fake.submitted
