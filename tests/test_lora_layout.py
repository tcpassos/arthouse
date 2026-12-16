"""LoRAs of a model with fewer blocks, on one with more: renumbered copies, refusals."""
from __future__ import annotations

import json
import struct

import pytest

from arthouse import lora_layout, server, weights
from arthouse.modelpkg import BlockMap

ONLY_PACKAGE = "anima"

MAP = [0, 1, 3, 4, 6, 7, 9, 10, 12, 13, 15, 16, 18, 19, 20, 22, 23, 25, 26,
       28, 29, 31, 32, 34, 35, 37, 38, 39]
BM = BlockMap.model_validate({"from": 28, "to": 40, "map": MAP})
DEFAULT_MODEL = "anima-turbo-v1.2b.safetensors"


def _file(shapes: dict[str, list[int]], meta: dict | None = None) -> bytes:
    """A safetensors file whose tensor i holds the bytes i, i (two bytes each)."""
    tensors, data = {}, b""
    for i, (name, shape) in enumerate(shapes.items()):
        tensors[name] = {"dtype": "F16", "shape": shape,
                         "data_offsets": [len(data), len(data) + 2]}
        data += bytes([i % 256, i % 256])
    header = json.dumps({**({"__metadata__": meta} if meta else {}), **tensors}).encode()
    return struct.pack("<Q", len(header)) + header + data


def _model(blocks: int) -> dict[str, list[int]]:
    return {**{f"net.blocks.{i}.self_attn.q_proj.weight": [8, 8] for i in range(blocks)},
            **{f"net.llm_adapter.blocks.{i}.cross_attn.q_proj.weight": [8, 8]
               for i in range(6)}}


def _kohya(blocks: range) -> dict[str, list[int]]:
    found = {}
    for i in blocks:
        found[f"lora_unet_blocks_{i}_self_attn_q_proj.lora_down.weight"] = [4, 8]
        found[f"lora_unet_blocks_{i}_self_attn_q_proj.lora_up.weight"] = [8, 4]
        found[f"lora_unet_blocks_{i}_self_attn_q_proj.alpha"] = []
    return found


def _read(data: bytes) -> tuple[dict, bytes]:
    (length,) = struct.unpack("<Q", data[:8])
    return json.loads(data[8:8 + length]), data[8 + length:]


# ----- reading and renaming ----------------------------------------------------------

def test_blocks_are_counted_at_the_top_level_only():
    assert weights.model_blocks(_model(28)) == 28
    assert weights.model_blocks({f"model.diffusion_model.blocks.{i}.x.weight": [1]
                                 for i in range(40)}) == 40
    assert weights.model_blocks({"down.0.weight": [1]}) is None
    assert weights.lora_last_block(_kohya(range(28))) == 27
    assert weights.lora_last_block(_kohya(range(3, 10))) == 9
    # A LoRA of the text encoder or of the adapter inside the model counts no block.
    assert weights.lora_last_block({
        "lora_te_blocks_50_q.lora_down.weight": [4, 8],
        "diffusion_model.llm_adapter.blocks.30.q.lora_down.weight": [4, 8]}) is None


@pytest.mark.parametrize("key, new", [
    ("lora_unet_blocks_2_self_attn_q_proj.lora_down.weight",
     "lora_unet_blocks_3_self_attn_q_proj.lora_down.weight"),
    ("diffusion_model.blocks.27.mlp.layer1.lora_A.weight",
     "diffusion_model.blocks.39.mlp.layer1.lora_A.weight"),
    ("net.blocks.5.cross_attn.k_proj.dora_scale", "net.blocks.7.cross_attn.k_proj.dora_scale"),
    ("lycoris_blocks_10_mlp_layer2.lokr_w1", "lycoris_blocks_15_mlp_layer2.lokr_w1"),
    ("lora_unet_blocks_1_x.alpha", "lora_unet_blocks_1_x.alpha"),
    ("diffusion_model.llm_adapter.blocks.2.q.lora_A.weight",
     "diffusion_model.llm_adapter.blocks.2.q.lora_A.weight"),
    ("lora_te_blocks_2_q.lora_down.weight", "lora_te_blocks_2_q.lora_down.weight"),
    ("lora_unet_blocks_30_x.alpha", "lora_unet_blocks_30_x.alpha"),  # past the map
])
def test_a_key_is_renumbered_by_its_top_level_block(key, new):
    assert weights.renumbered(key, MAP) == new


def test_the_copy_has_new_names_and_the_same_bytes(tmp_path):
    src = tmp_path / "style.safetensors"
    src.write_bytes(_file(_kohya(range(28)), meta={"ss_network_dim": "4"}))
    dst = tmp_path / "copy.safetensors"
    changed = weights.write_renumbered(src, dst, MAP, note={"from": "style"})
    assert changed == 26 * 3        # blocks 0 and 1 keep their numbers
    before, data_before = _read(src.read_bytes())
    after, data_after = _read(dst.read_bytes())
    assert data_after == data_before
    assert (struct.unpack("<Q", dst.read_bytes()[:8])[0]) % 8 == 0
    assert after["__metadata__"] == {"ss_network_dim": "4", "from": "style"}
    for key, value in before.items():
        if key != "__metadata__":
            assert after[weights.renumbered(key, MAP)] == value
    assert weights.lora_last_block(weights.shapes(dst)) == 39


# ----- verdicts --------------------------------------------------------------------

def test_a_lora_fits_by_the_range_of_its_blocks():
    assert lora_layout.fit(40, 27, [BM]) == ("remap", BM)
    assert lora_layout.fit(40, 12, [BM]) == ("remap", BM)     # one that skips the last
    assert lora_layout.fit(28, 39, [BM]) == ("larger", BM)
    assert lora_layout.fit(28, 30, [BM]) == ("larger", BM)
    assert lora_layout.fit(28, 27, [BM])[0] == "same"
    assert lora_layout.fit(40, 39, [BM])[0] == "same"
    assert lora_layout.fit(None, 27, [BM])[0] == "unknown"
    assert lora_layout.fit(40, None, [BM])[0] == "unknown"
    assert lora_layout.fit(60, 50, [BM])[0] == "same"         # no map: nothing to say
    assert lora_layout.fit(28, 45, [BM])[0] == "unknown"
    assert lora_layout.layout_of(27, [BM]) == 28
    assert lora_layout.layout_of(35, [BM]) == 40
    assert lora_layout.layout_of(45, [BM]) is None


@pytest.mark.parametrize("bad", [
    {"from": 28, "to": 28, "map": list(range(28))},
    {"from": 3, "to": 5, "map": [0, 1]},
    {"from": 3, "to": 5, "map": [0, 2, 2]},
    {"from": 3, "to": 5, "map": [0, 2, 5]},
])
def test_a_block_map_must_be_a_map_of_the_blocks(bad):
    with pytest.raises(ValueError):
        BlockMap.model_validate(bad)


def test_the_copy_is_made_once_and_an_old_one_goes(tmp_path, monkeypatch):
    monkeypatch.setattr(lora_layout, "KEEP_OLD_SECONDS", -1)
    place = tmp_path / "loras"
    (place / "ANIMA").mkdir(parents=True)
    src = place / "ANIMA" / "niji.v5.safetensors"
    src.write_bytes(_file(_kohya(range(28))))
    rel = lora_layout.ensure_copy(place, "ANIMA/niji.v5.safetensors", src, BM)
    assert rel.startswith(".arthouse-remap/40/ANIMA/niji.v5.") and lora_layout.is_copy(rel)
    made = (place / rel).stat().st_mtime_ns
    assert lora_layout.ensure_copy(place, "ANIMA/niji.v5.safetensors", src, BM) == rel
    assert (place / rel).stat().st_mtime_ns == made
    # Another LoRA whose name starts the same is not this one's old copy.
    other = place / ".arthouse-remap/40/ANIMA/niji.v5.extra.1-2-abcdef01.safetensors"
    other.write_bytes(b"x")
    src.write_bytes(_file(_kohya(range(27))))      # the original changed
    newer = lora_layout.ensure_copy(place, "ANIMA/niji.v5.safetensors", src, BM)
    assert newer != rel and (place / newer).is_file()
    assert not (place / rel).exists() and other.exists()
    assert not list((place / ".arthouse-remap").rglob("*.part"))


# ----- through a render ------------------------------------------------------------

@pytest.fixture
def disk(monkeypatch, tmp_path):
    """anima with ComfyUI's disk shared: the default 28-block model, a 40-block
    fine-tune, a LoRA for each, and a fake ComfyUI that takes the render."""
    models = tmp_path / "models"
    (models / "diffusion_models").mkdir(parents=True)
    (models / "loras" / "styles").mkdir(parents=True)
    (models / "diffusion_models" / DEFAULT_MODEL).write_bytes(_file(_model(28)))
    (models / "diffusion_models" / "nova-29b.safetensors").write_bytes(_file(_model(40)))
    (models / "loras" / "styles" / "niji.safetensors").write_bytes(_file(_kohya(range(28))))
    (models / "loras" / "for-29b.safetensors").write_bytes(_file(_kohya(range(40))))
    monkeypatch.setenv("ARTHOUSE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("ARTHOUSE_COMFYUI_MODELS_DIR", str(models))
    monkeypatch.setattr(server, "_settings", None)
    monkeypatch.setattr(server, "_packages", None)
    server._fit_cache.clear()
    server._shape_cache.clear()
    sent: list[dict] = []

    class Client:
        async def model_files(self, folder):
            root = models / folder
            return sorted(str(p.relative_to(root)) for p in root.rglob("*.safetensors"))

        async def submit(self, graph, extra_pnginfo=None):
            sent.append(graph)
            raise server.ComfyError("stop after submit")

    monkeypatch.setattr(server, "_client", lambda: Client())
    return models, sent


def _loaded(graph: dict) -> list[str]:
    return [node["inputs"]["lora_name"] for node in graph.values()
            if node.get("class_type") == "LoraLoaderModelOnly"]


@pytest.mark.asyncio
async def test_a_lora_of_the_smaller_model_is_renumbered_for_the_larger(disk):
    models, sent = disk
    lora = [{"name": "styles/niji.safetensors", "strength": 0.7}]
    await server.render("a fox", params={"model": "nova-29b.safetensors", "loras": lora})
    [name] = _loaded(sent[-1])
    assert name.startswith(".arthouse-remap/40/styles/niji.")
    assert weights.lora_last_block(weights.shapes(models / "loras" / name)) == 39
    # On the model it was made for, the LoRA is loaded as it is.
    await server.render("a fox", params={"loras": lora})
    assert _loaded(sent[-1]) == ["styles/niji.safetensors"]
    # The copies are not offered as LoRAs.
    listed = json.loads(await server.list_library("lora"))
    assert not any(".arthouse-remap" in json.dumps(f) for f in listed.get("files", []))


@pytest.mark.asyncio
async def test_a_lora_of_the_larger_model_is_refused_on_the_smaller(disk):
    _, sent = disk
    result = await server.render("a fox", params={
        "loras": [{"name": "for-29b.safetensors", "strength": 1.0}]})
    text = "".join(r if isinstance(r, str) else getattr(r, "text", "") for r in result)
    assert "40 blocks" in text and not sent
    # On a 40-block model it is used as it is.
    await server.render("a fox", params={"model": "nova-29b.safetensors",
                                         "loras": [{"name": "for-29b.safetensors"}]})
    assert _loaded(sent[-1]) == ["for-29b.safetensors"]


@pytest.mark.asyncio
async def test_a_copy_cannot_be_named_by_the_caller(disk):
    _, sent = disk
    result = await server.render("a fox", params={
        "loras": [{"name": ".arthouse-remap/40/x.safetensors"}]})
    text = "".join(r if isinstance(r, str) else getattr(r, "text", "") for r in result)
    assert "copy arthouse made" in text and not sent


@pytest.mark.asyncio
async def test_list_library_says_what_a_lora_and_a_model_were_made_for(disk):
    detail = json.loads(await server.list_library("lora", query="for-29b"))
    assert detail["detail"]["blocks"] == 40 and "40 blocks" in detail["detail"]["blocks_note"]
    detail = json.loads(await server.list_library("lora", query="niji"))
    assert detail["detail"]["blocks"] == 28 and "blocks_note" not in detail["detail"]
    detail = json.loads(await server.list_library("model", query="nova"))
    assert detail["detail"]["blocks"] == 40 and "renumbered" in detail["detail"]["blocks_note"]


def test_the_graph_loads_the_copy_and_the_record_keeps_the_name():
    from arthouse.modelpkg import load_package
    from arthouse.render import generate as gen_mod
    from arthouse.settings import PROJECT_ROOT

    pkg = load_package(PROJECT_ROOT / "models" / "anima")
    graph, resolved = gen_mod.build_graph(
        pkg, prompt="a fox", seed=1, params={"loras": [{"name": "a.safetensors"}]},
        swap={"a.safetensors": ".arthouse-remap/40/a.1-2-abcdef01.safetensors"})
    assert _loaded(graph) == [".arthouse-remap/40/a.1-2-abcdef01.safetensors"]
    assert resolved["params"]["loras"] == [{"name": "a.safetensors", "strength": 1.0}]


def test_renders_at_once_make_one_good_copy(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    place = tmp_path / "loras"
    place.mkdir()
    src = place / "niji.safetensors"
    src.write_bytes(_file(_kohya(range(28))))
    with ThreadPoolExecutor(8) as pool:
        names = set(pool.map(lambda _: lora_layout.ensure_copy(
            place, "niji.safetensors", src, BM), range(16)))
    [rel] = names
    assert weights.lora_last_block(weights.shapes(place / rel)) == 39
    assert not list(place.rglob("*.part"))


def test_an_old_copy_is_kept_a_while_for_a_queued_render(tmp_path):
    place = tmp_path / "loras"
    place.mkdir()
    src = place / "niji.safetensors"
    src.write_bytes(_file(_kohya(range(28))))
    first = lora_layout.ensure_copy(place, "niji.safetensors", src, BM)
    src.write_bytes(_file(_kohya(range(27))))
    lora_layout.ensure_copy(place, "niji.safetensors", src, BM)
    assert (place / first).is_file()


@pytest.mark.asyncio
async def test_a_copy_that_cannot_be_written_leaves_the_lora_as_it_is(disk, monkeypatch):
    _, sent = disk

    def full(*_args, **_kw):
        raise OSError("no space left on device")

    monkeypatch.setattr(lora_layout, "ensure_copy", full)
    lora = [{"name": "styles/niji.safetensors", "strength": 0.7}]
    await server.render("a fox", params={"model": "nova-29b.safetensors", "loras": lora})
    assert _loaded(sent[-1]) == ["styles/niji.safetensors"]
