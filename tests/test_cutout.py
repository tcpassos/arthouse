"""`cutout`: the subject of an earlier image cut out of its background, by a graph of
ComfyUI's own nodes that the image model takes no part in."""
from __future__ import annotations

import io
import shutil

import pytest
import yaml
from PIL import Image

from arthouse import server
from arthouse.modelpkg import PackageError, load_package
from arthouse.render import edit
from arthouse.render import generate as gen_mod
from tests.test_edit import MODELS, _summary, world  # noqa: F401  (a fixture)

FILE = "birefnet.safetensors"


def _ready(fake):
    fake.files, fake.types = [FILE], list(edit.CUTOUT_NODES)


@pytest.mark.parametrize("name", ["anima", "krea2"])
def test_the_package_names_the_file(name):
    spec = load_package(MODELS / name).cutout()
    assert spec.files() == [("background_removal", FILE)]


def test_cutout_is_the_operation_with_only_a_file(tmp_path):
    root = tmp_path / "anima"
    shutil.copytree(MODELS / "anima", root)
    manifest = yaml.safe_load((root / "model.yaml").read_text(encoding="utf-8"))
    manifest["operations"]["trim"] = manifest["operations"].pop("cutout")
    (root / "model.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    with pytest.raises(PackageError, match="'cutout' is the operation"):
        load_package(root)


@pytest.mark.asyncio
async def test_cutout_runs_its_own_graph_and_keeps_what_the_picture_is(world):  # noqa: F811
    fake, cfg, source = world
    _ready(fake)
    done = _summary(await server.edit(source.id, "cutout"))
    assert done["status"] == "done" and done["operation"] == "cutout"
    assert done["source_generation_id"] == source.id and "strength" not in done
    assert (done["width"], done["height"], done["seed"]) == (896, 1152, 5)
    graph = fake.submitted[-1]
    types = [node["class_type"] for node in graph.values()]
    assert "KSampler" not in types and set(edit.CUTOUT_NODES) <= set(types)
    by_type = {node["class_type"]: node["inputs"] for node in graph.values()}
    assert by_type["LoadBackgroundRemovalModel"]["bg_removal_name"] == FILE
    assert fake.uploaded[-1].size == (896, 1152)
    kept = gen_mod.load_generation(cfg.generations_dir, done["generation_id"])
    assert kept.prompt == "1girl, hat" and kept.params == {}


@pytest.mark.asyncio
async def test_cutout_refuses_what_it_cannot_do(world):  # noqa: F811
    fake, _, source = world
    fake.files, fake.types = [], list(edit.CUTOUT_NODES)
    assert "needs the file" in _summary(await server.edit(source.id, "cutout"))["error"]
    fake.files, fake.types = [FILE], ["InvertMask"]
    assert "update it" in _summary(await server.edit(source.id, "cutout"))["error"]
    _ready(fake)
    assert "no strength" in _summary(await server.edit(source.id, "cutout", strength=0.5))["error"]


@pytest.mark.asyncio
async def test_a_cut_out_is_the_last_step(world):  # noqa: F811
    fake, _, source = world
    _ready(fake)
    cut = _summary(await server.edit(source.id, "cutout"))["generation_id"]
    for operation in ("redraw", "upscale", "cutout"):
        refused = _summary(await server.edit(cut, operation))
        assert "cut-out" in refused["error"] and source.id in refused["error"]


@pytest.mark.asyncio
async def test_an_imported_picture_is_cut_out_without_a_prompt(world):  # noqa: F811
    fake, cfg, source = world
    _ready(fake)
    brought = source.model_copy(update={"id": "20260101-000000-impo", "operation": server.IMPORT,
                                        "prompt": ""})
    gen_mod.save_generation(cfg.generations_dir, brought)
    assert _summary(await server.edit(brought.id, "cutout"))["status"] == "done"


def test_a_preview_shows_what_was_cut_away(tmp_path):
    picture = Image.new("RGBA", (64, 64), (255, 0, 0, 0))
    picture.paste((0, 0, 255, 255), (0, 0, 32, 64))
    path = tmp_path / "cut.png"
    picture.save(path)
    shown = Image.open(io.BytesIO(server._preview(str(path)).data)).convert("RGB")
    left, right = shown.getpixel((8, 8)), {shown.getpixel((40, 8)), shown.getpixel((56, 8))}
    assert left[2] > 200 and left[0] < 60
    assert all(abs(r - g) < 12 and abs(g - b) < 12 and r > 180 for r, g, b in right)
    assert len(right) == 2  # the two greys of the squares, not the red under the alpha


@pytest.mark.asyncio
async def test_the_guide_lists_cutout():
    guide = await server.get_guide(package="anima")
    assert "- `cutout`:" in guide and "transparent" in guide
