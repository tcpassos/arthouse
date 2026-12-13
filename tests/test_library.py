"""Library catalog and generation index. Neither one names a model family."""
from __future__ import annotations

import json

import pytest

from arthouse import server
from arthouse.modelpkg import PackageError, load_package
from arthouse.render import generate as gen_mod
from arthouse.render import library
from arthouse.settings import PROJECT_ROOT

ONLY_PACKAGE = "anima"


def test_a_stack_is_spliced_only_when_a_render_passes_one():
    pkg = load_package(PROJECT_ROOT / "models" / "anima")
    plain, resolved = gen_mod.build_graph(pkg, prompt="p", seed=1)
    assert resolved["params"]["loras"] == []
    assert set(plain) == set(pkg.graphs["generate"])

    stacked, resolved = gen_mod.build_graph(pkg, prompt="p", seed=1, params={"loras": [
        {"name": "ANIMA/a.safetensors"},
        {"name": "ANIMA/b.safetensors", "strength": 0.4},
    ]})
    sampler = next(node for node in stacked.values() if node.get("class_type") == "KSampler")
    second = stacked[sampler["inputs"]["model"][0]]
    first = stacked[second["inputs"]["model"][0]]
    unet = next(node_id for node_id, node in stacked.items()
                if node.get("class_type") == "UNETLoader")
    assert first["class_type"] == second["class_type"] == "LoraLoaderModelOnly"
    assert first["inputs"]["lora_name"] == "ANIMA/a.safetensors"
    assert first["inputs"]["strength_model"] == 1.0
    assert first["inputs"]["model"] == [unet, 0]
    assert second["inputs"]["lora_name"] == "ANIMA/b.safetensors"
    assert second["inputs"]["strength_model"] == 0.4
    assert set(pkg.graphs["generate"]) == set(plain)
    assert resolved["params"]["loras"][1]["strength"] == 0.4


@pytest.mark.parametrize("loras, fragment", [
    ("nope", "list"),
    ([{"strength": 1}], "name"),
    ([{"name": "../x.safetensors"}], "not a path"),
    ([{"name": "a.safetensors", "clip": 1}], "unknown field"),
])
def test_a_stack_rejects_a_value_the_package_did_not_declare(loras, fragment):
    pkg = load_package(PROJECT_ROOT / "models" / "anima")
    with pytest.raises(gen_mod.RenderInputError, match=fragment):
        gen_mod.build_graph(pkg, prompt="p", seed=1, params={"loras": loras})


def test_query_matches_across_slash_direction_and_reports_the_total():
    files = [r"ANIMA\hassakuAnima_v13.safetensors", "anima-base-v1.0.safetensors",
             r"FLUX2\klein.safetensors"]
    page, total = library.narrow(files, "hassaku v13", limit=10)
    assert page == [r"ANIMA\hassakuAnima_v13.safetensors"] and total == 1
    page, total = library.narrow(files, None, limit=1)
    assert total == 3 and len(page) == 1
    assert library.file_installed(files, "anima-base-v1.0.safetensors")
    assert not library.file_installed(files, "missing.safetensors")


def test_generations_are_newest_first_and_keep_the_prompt_out_of_the_page(tmp_path):
    older = gen_mod.Generation(
        id="20260101-000000-aaaa", model="anima", status="done", prompt_id="p",
        prompt="secret prompt about frieren", scene="Summary: first", seed=1,
        size="portrait", width=8, height=8, params={"model": "base.safetensors"},
        images=["/tmp/a.png"], created_at=1)
    newer = gen_mod.Generation(
        id="20260102-000000-bbbb", model="anima", status="done", prompt_id="p",
        prompt="other", scene="Summary: second", seed=2, size="portrait", width=8, height=8,
        params={"model": "hassaku.safetensors"}, images=["/tmp/b.png"], created_at=2)
    gen_mod.save_generation(tmp_path, older)
    gen_mod.save_generation(tmp_path, newer)
    (tmp_path / "note.json").write_text("{", encoding="utf-8")

    page, total = gen_mod.list_generations(tmp_path, limit=10)
    assert total == 2 and [row["generation_id"] for row in page] == [newer.id, older.id]
    assert "prompt" not in page[0] and page[0]["scene"] == "Summary: second"

    found, _ = gen_mod.list_generations(tmp_path, query="frieren")
    assert [row["generation_id"] for row in found] == [older.id]
    assert "secret prompt" not in json.dumps(found)


@pytest.mark.asyncio
async def test_list_library_uses_the_folder_the_package_declares(monkeypatch, tmp_path):
    monkeypatch.setenv("ARTHOUSE_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(server, "_settings", None)
    monkeypatch.setattr(server, "_packages", None)

    class Client:
        async def model_files(self, folder):
            assert folder == "loras"
            return [r"ANIMA\hassaku.safetensors", "other.safetensors"]

    monkeypatch.setattr(server, "_client", lambda: Client())
    report = json.loads(await server.list_library("lora", query="hassaku"))
    assert report["files"] == [r"ANIMA\hassaku.safetensors"]
    assert report["param"] == "loras" and report["shape"]["strength"] == 1.0
    unknown = json.loads(await server.list_library("checkpoint"))
    assert unknown["status"] == "error" and "lora" in unknown["error"]


def test_a_stack_aimed_at_a_literal_input_fails_at_load(tmp_path):
    root = tmp_path / "demo"
    root.mkdir()
    (root / "guide.md").write_text("# Guide text long enough.", encoding="utf-8")
    (root / "wf.json").write_text(json.dumps({
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "a.safetensors"}},
        "7": {"class_type": "KSampler", "inputs": {"model": "not-a-wire"}},
    }), encoding="utf-8")
    (root / "model.yaml").write_text("""
name: demo
operations:
  generate:
    workflow: wf.json
    slots:
      positive: "1.unet_name"
      seed: "1.unet_name"
      width: "1.unet_name"
      height: "1.unet_name"
    params:
      model: {slot: "1.unet_name", default: a.safetensors}
    sizes:
      square: [64, 64]
library:
  lora:
    folder: loras
    param: loras
    insert:
      class_type: LoraLoaderModelOnly
      name_input: lora_name
      strength_input: strength_model
      model_input: model
      into: {class_type: KSampler, input: model}
""", encoding="utf-8")
    with pytest.raises(PackageError, match="not a wire"):
        load_package(root)
