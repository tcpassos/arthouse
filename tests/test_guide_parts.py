"""Guides in parts: what the chat always reads, what it asks for, what a tool sends."""
import json
import shutil

import pytest

from arthouse import guide_parts
from arthouse import server as srv
from arthouse.modelpkg import PackageError, load_package
from tests.test_install import ANIMA, FakeHost, _model, _use, shared, with_default_model  # noqa: F401  (fixtures)
from tests.test_run_workflow import comfy  # noqa: F401  (a fixture)

MODELS = srv.PROJECT_ROOT / "models"

#: Bytes `get_guide` gives with a package before any part is asked for. It stays in the
#: chat's context for good; what only some requests need goes in a part.
DELIVERED_MAX = {"video": 16_500, "image": 22_000}


def _folder(root, guide: str, **parts: str):
    (root / "references").mkdir(parents=True)
    (root / "guide.md").write_text(guide, encoding="utf-8")
    for name, text in parts.items():
        (root / "references" / f"{name}.md").write_text(text, encoding="utf-8")
    return root


@pytest.fixture
def no_comfyui(monkeypatch):
    async def unknown():
        return None

    async def nothing():
        return {}, {}

    monkeypatch.setattr(srv, "_workflow_states", unknown)
    monkeypatch.setattr(srv, "_area_readiness", nothing)


def test_a_link_goes_out_as_the_call_that_returns_the_part(tmp_path):
    root = _folder(tmp_path / "a", "- [speech](references/speech.md): two voices.", speech="Say.")
    guide = guide_parts.load(root)
    assert guide.parts == {"speech": "Say."}
    assert guide_parts.shown(guide.text, "h3") == \
        '- `get_guide(package="h3", topic="speech")`: two voices.'


@pytest.mark.parametrize("guide, parts, problem", [
    ("[a](references/a.md)", {}, "a.md is named and is not there"),
    ("No link.", {"a": "x"}, "a.md is never used"),
    ("[a](references/a.md)", {"a": " "}, "a.md is empty"),
    ("[a](./references/a.md)", {"a": "x"}, "is not of the form"),
    ("[a](references/a.txt)", {}, "is not of the form"),
    ("[a](references/a.md)", {"a": "x", "B c": "x"}, "lowercase"),
    ("  ", {}, "missing or empty"),
])
def test_a_guide_that_leads_nowhere_does_not_load(tmp_path, guide, parts, problem):
    with pytest.raises(guide_parts.GuideError, match=problem):
        guide_parts.load(_folder(tmp_path / "a", guide, **parts))


def test_a_link_elsewhere_is_not_a_part_and_bytes_that_are_not_text_say_so(tmp_path):
    root = _folder(tmp_path / "a", "[paper](https://x.org/references/a.html)")
    assert guide_parts.load(root).parts == {}
    (root / "references" / "a.md").write_bytes(b"\xff\xfe\x00")
    with pytest.raises(guide_parts.GuideError, match="a.md cannot be read"):
        guide_parts.load(root)


def test_a_part_a_library_kind_sends_needs_no_link(tmp_path):
    root = shutil.copytree(MODELS / "krea2", tmp_path / "krea2")
    assert "loras" in load_package(root).guide.parts
    (root / "references" / "loras.md").unlink()
    with pytest.raises(PackageError, match="loras.md is named and is not there"):
        load_package(root)


@pytest.mark.asyncio
async def test_what_is_always_read_stays_small_and_names_every_part(no_comfyui):
    for name, pkg in srv.packages().items():
        text = await srv.get_guide(name)
        kind = "image" if "generate" in pkg.operations else "video"
        assert len(text.encode()) <= DELIVERED_MAX[kind], (name, len(text.encode()))
        assert "](references/" not in text, name
        for topic in {*pkg.guide.parts, *srv._shared_guide(pkg).parts}:
            if not pkg.library and topic == srv.SHARED_FILES_PART:
                continue
            assert f'`get_guide(package="{name}", topic="{topic}")`' in text, (name, topic)
            assert await srv.get_guide(name, topic) == srv._part(pkg, topic)


@pytest.mark.asyncio
async def test_a_part_both_have_comes_whole_the_packages_last(no_comfyui):
    text = await srv.get_guide("ltx25", "files")
    both, own = "# Other files for a video model", "# Other files for LTX 2.5"
    assert text.index(both) < text.index("For `ltx25`. Where it differs") < text.index(own)
    # Alone, without the note on which one holds.
    assert await srv.get_guide("wan22", "files") == srv._making_video().parts["files"]
    # An image model and an extra have only their own.
    assert "has no part 'files'" in await srv.get_guide("krea2", "files")
    assert "It has no parts" in await srv.get_guide("angles", "files")


@pytest.mark.asyncio
async def test_a_part_that_is_not_there_says_which_are(no_comfyui, monkeypatch):
    assert await srv.get_guide("h3", "") == await srv.get_guide("h3")
    assert await srv.get_guide("h3", "references/speech.md") == await srv.get_guide("h3", "speech")
    problem = json.loads(await srv.get_guide("h3", "camera"))["problems"][0]
    assert "no part 'camera'" in problem and "elements, files, speech" in problem

    async def krea(**_):
        return srv.packages()["krea2"], None

    monkeypatch.setattr(srv, "active_package", krea)
    problem = json.loads(await srv.get_guide(topic="cuts"))["problems"][0]
    assert problem.endswith("These have it, with `package`: ltx25.")


def test_the_notes_on_files_go_with_the_tools_that_bring_them():
    pkgs = srv.packages()
    h3, wan, krea = (pkgs[n] for n in ("h3", "wan22", "krea2"))
    text = srv._notes_on_files(h3, h3.library["lora"])["guide"]
    assert "# Other files for a video model" in text and "made for MiniMax H3" in text
    assert "# Other files for a video model" in srv._notes_on_files(wan, wan.library["model"])["guide"]
    assert "krea2_darkbrush" in srv._notes_on_files(krea, krea.library["lora"])["guide"]
    assert srv._notes_on_files(krea, krea.library["model"]) == {}


@pytest.mark.asyncio
async def test_list_library_sends_the_notes_on_loras_and_only_those(monkeypatch):
    class Client:
        async def model_files(self, folder):
            return ["krea2_darkbrush.safetensors"] if folder == "loras" else ["a.safetensors"]

    monkeypatch.setattr(srv, "_client", lambda: Client())
    listed = json.loads(await srv.list_library("lora", package="krea2"))
    assert "monochrome ink wash style" in listed["guide"]
    assert "guide" not in json.loads(await srv.list_library("lora", query="zzz", package="krea2"))
    assert "guide" not in json.loads(await srv.list_library("model", package="krea2"))


@pytest.mark.asyncio
@pytest.mark.parametrize("use", [False, True])
async def test_an_install_sends_them_once(with_default_model, monkeypatch, use):  # noqa: F811
    _use(monkeypatch, FakeHost(_model({**ANIMA, "extra.bias": [64]}), name="v2.safetensors"))
    report = await srv.install_file(
        "https://huggingface.co/u/r/resolve/main/v2.safetensors", kind="model",
        package="anima", use=use)
    assert json.loads(report)["status"] == "installed", report
    assert report.count("# Anima 2.9B fine-tunes") == 1
    assert ("guide" in json.loads(report)) != use


@pytest.mark.asyncio
async def test_a_prompt_without_the_models_fields_is_refused_before_it_runs(comfy):  # noqa: F811
    pkg = srv.packages()["clips"]
    pkg.prompt_fields = ["description", "music"]
    image = await _run_clip("A fox runs. description: x")
    assert image["status"] == "error" and "it lacks `music:`" in image["problems"][0]
    assert 'get_guide(package="clips")' in image["problems"][0] and not comfy.graphs
    ran = await _run_clip("description: a fox runs\n\nmusic: N/A")
    assert ran["status"] != "error" and len(comfy.graphs) == 1


async def _run_clip(prompt: str) -> dict:
    from tests.test_run_workflow import _media
    out = await srv.run_workflow("clips.image_to_video", {"image": _media(), "prompt": prompt})
    return json.loads(out[0])


def test_prompt_fields_need_a_workflow_with_a_prompt(tmp_path):
    root = shutil.copytree(MODELS / "video", tmp_path / "video")
    manifest = root / "model.yaml"
    manifest.write_text(manifest.read_text(encoding="utf-8") + "\nprompt_fields: [a]\n",
                        encoding="utf-8")
    with pytest.raises(PackageError, match="prompt_fields"):
        load_package(root)
