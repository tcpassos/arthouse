"""Art direction: what a picture shows, one file a subject, the same for every image model."""
import json
import re
from typing import get_args

import pytest

from arthouse import direction, guide_parts
from arthouse import server as srv
from tests.test_guide_parts import no_comfyui  # noqa: F401  (a fixture)

FILES = sorted(direction.FOLDER.glob("*.md"))
TEXT_MAX = 3_000
SKILL = srv.PROJECT_ROOT / "skills" / "generate-image" / "SKILL.md"

HEAD = "---\nwhen: A mood\nsheet: [Light]\nstatus: {status}\n---\nText of it.\n"


def _image_packages():
    return [p for p in srv.packages().values() if "generate" in p.operations]


@pytest.fixture
def folder(tmp_path, monkeypatch):
    """A folder of directions in place of arthouse's own, and a way to start arthouse
    with ARTHOUSE_DIRECTION."""
    def forget():
        direction.shipped.cache_clear()
        direction.turned_on.cache_clear()

    def start(named: str = "", **files: str):
        for name, text in files.items():
            (tmp_path / f"{name}.md").write_text(text, encoding="utf-8")
        monkeypatch.setenv("ARTHOUSE_DIRECTION", named)
        monkeypatch.setattr(srv, "_settings", None)
        forget()

    monkeypatch.setattr(direction, "FOLDER", tmp_path)
    forget()
    yield start
    forget()


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_what_ships_loads_is_short_and_names_no_model(path):
    it = direction.read(path)
    assert re.fullmatch(guide_parts._PART, path.stem)
    assert len(path.read_bytes()) <= TEXT_MAX
    # `files` goes out with every file installed.
    assert path.stem != srv.SHARED_FILES_PART
    assert not it.when.endswith(".") and "\n" not in it.when
    said = f"{it.when}\n{it.text}".lower()
    for pkg in srv.packages().values():
        if pkg.works_on or "generate" not in pkg.operations:
            continue
        for name in (pkg.name, pkg.title or pkg.name):
            assert not re.search(rf"\b{re.escape(name.lower())}\b", said), name
        # Its part would come first and then the package's, as if one corrected the other.
        assert path.stem not in pkg.guide.parts, pkg.name


def test_the_sheet_lines_are_those_of_the_skill():
    sheet = SKILL.read_text(encoding="utf-8").split("## 3.", 1)[1].split("```")[1]
    assert tuple(re.findall(r"^(\w+):", sheet, re.MULTILINE)) == get_args(direction.SheetLine)


@pytest.mark.asyncio
async def test_an_experimental_one_shows_only_when_named(folder, no_comfyui):  # noqa: F811
    folder(light=HEAD.format(status="experimental"))
    for pkg in _image_packages():
        assert (await srv.get_guide(pkg.name)).endswith(
            guide_parts.shown(pkg.guide.text, pkg.name) + "\n")
        assert "has no part 'light'" in await srv.get_guide(pkg.name, "light")
    folder("other, light")
    for pkg in _image_packages():
        text = await srv.get_guide(pkg.name)
        assert text.rstrip().endswith(
            f'- A mood: `get_guide(package="{pkg.name}", topic="light")`.')
        part = await srv.get_guide(pkg.name, "light")
        assert part.startswith(direction.RULES) and part.endswith("Text of it.")
        assert "Lines of the sheet it is about: Light." in part


@pytest.mark.asyncio
async def test_a_tested_one_shows_on_image_models_and_nowhere_else(folder, no_comfyui):  # noqa: F811
    folder(light=HEAD.format(status="tested"))
    for name, pkg in srv.packages().items():
        image = "generate" in pkg.operations
        assert ('topic="light"' in await srv.get_guide(name)) == image, name
    problem = json.loads(await srv.get_guide("krea2", "camera"))["problems"][0]
    assert "light" in problem


def test_a_package_that_also_makes_video_keeps_what_those_share(folder):
    folder(light=HEAD.format(status="tested"))
    both = srv.packages()["wan22"].model_copy(
        update={"operations": {**srv.packages()["wan22"].operations,
                               "generate": srv.packages()["krea2"].operations["generate"]}})
    assert set(srv._shared_guide(both).parts) == {*srv._making_video().parts, "light"}
    assert srv._shared_guide(both).text == srv._making_video().text


def test_a_file_that_does_not_load_leaves_the_others(folder, caplog):
    folder("light, lihgt", good=HEAD.format(status="tested"), light="No front matter.")
    assert list(srv._directions()) == ["good"]
    assert "light.md" in caplog.text and "lihgt" in caplog.text


@pytest.mark.parametrize("text, problem", [
    ("No front matter.", "front matter"),
    (HEAD.format(status="ready"), "status"),
    (HEAD.format(status="tested").replace("Light", "Mood"), "sheet"),
    (HEAD.format(status="tested").replace("when: A mood\n", ""), "when"),
    (HEAD.format(status="tested").replace("Text of it.", ""), "text"),
    (HEAD.format(status="tested").replace("sheet", "sheets"), "sheets"),
    ("---\n- a\n---\nText", "list of fields"),
])
def test_a_wrong_file_says_what_is_wrong(tmp_path, text, problem):
    path = tmp_path / "a.md"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(guide_parts.GuideError, match=problem):
        direction.read(path)
