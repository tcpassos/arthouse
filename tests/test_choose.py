"""How the chat chooses among image models, and how much text it reads every time."""
import re
from pathlib import Path

import pytest

from arthouse import server as srv
from arthouse.modelpkg import Choose, list_packages, load_package

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"

#: Bytes the chat reads before any image: the image skill, and the skill with the
#: largest image guide. Text added to either takes out as much or goes into a guide or
#: a tool's `next`.
SKILL_MAX = 28_500
SKILL_AND_GUIDE_MAX = 48_000


def _image_packages():
    return [load_package(MODELS / n) for n in list_packages(MODELS)
            if "generate" in load_package(MODELS / n).operations]


def test_every_image_model_says_how_to_choose_it():
    for pkg in _image_packages():
        assert pkg.choose is not None, pkg.name
        assert pkg.choose.good_at and pkg.choose.weak_at, pkg.name


def test_a_model_that_reads_tags_knows_characters_by_name():
    for pkg in _image_packages():
        if pkg.vocabulary:
            assert pkg.choose.knows_by_name, pkg.name


def test_choose_takes_only_its_own_fields():
    with pytest.raises(ValueError):
        Choose(good_at="photos", best=True)


def test_choose_line_names_who_the_model_knows():
    anima = load_package(MODELS / "anima")
    krea = load_package(MODELS / "krea2")
    assert "Knows by name: anime" in srv._choose_line(anima)
    assert srv._choose_line(krea).endswith("Knows nobody by name.")
    bare = krea.model_copy(update={"choose": None})
    assert srv._choose_line(bare) == krea.description


def test_skills_name_no_model():
    """What differs by model comes from its guide, so a new model needs no skill change.
    The one exception is the image skill's example of model families."""
    words = set()
    for name in list_packages(MODELS):
        pkg = load_package(MODELS / name)
        if "generate" in pkg.operations or pkg.workflows():
            words.add(pkg.name)
            if not pkg.works_on:  # an extra's title opens with an ordinary word ("New")
                words.add((pkg.title or pkg.name).split()[0])
    words -= {"video", "Video"}  # the video tools package; "video" is an ordinary word
    for where in (ROOT / "skills" / "generate-image" / "SKILL.md",
                  ROOT / "skills" / "generate-video" / "SKILL.md",
                  *srv.VIDEO_GUIDE.rglob("*.md")):
        skill = where.name
        text = where.read_text(encoding="utf-8")
        text = re.sub(r"\(SDXL, Flux, Illustrious\s+next\s+to\s+Anima, say\)", "", text)
        for word in words:
            assert not re.search(rf"\b{re.escape(word)}\b", text, re.IGNORECASE), (skill, word)


def test_what_the_chat_reads_stays_small():
    skill = (ROOT / "skills" / "generate-image" / "SKILL.md").stat().st_size
    guide = max((MODELS / p.name / "guide.md").stat().st_size for p in _image_packages())
    assert skill <= SKILL_MAX, skill
    assert skill + guide <= SKILL_AND_GUIDE_MAX, skill + guide


async def _no_states():
    return None


@pytest.mark.asyncio
async def test_two_video_models_get_their_facts_and_the_order_to_choose_by(monkeypatch):
    monkeypatch.setattr(srv, "_workflow_states", _no_states)
    text = "\n".join(await srv._video_lines())
    assert "Choose the video model by the first of these that decides:" in text
    assert "one through an image longer than its longest call" in text
    lines = text.splitlines()
    for name, pkg in srv.packages().items():
        if not pkg.workflows():  # an image model: not in the video part
            continue
        line = next(x for x in lines if x.startswith(f"- `{name}`"))
        if pkg.timeline is None:  # the video tools: listed, but they make no clips
            assert "Sound:" not in line
            continue
        tl = pkg.timeline
        assert ("Sound: always" if tl.audio else "Sound: none.") in line
        assert f"Up to {srv._number(tl.max_seconds)} s a call" in line
        assert ("Also from a prompt alone." in line) == bool(tl.ops.text)
        assert ("No image at a moment inside the clip here." in line) == (tl.image_at is None)
        if tl.draft_minutes is not None:
            assert f"about {srv._number(tl.draft_minutes)} min" in line


def _states_without(*packages: str):
    async def states():
        return {f"{n}.{w}": (["missing"] if n in packages else [])
                for n, p in srv.packages().items() for w in p.workflows()}
    return states


@pytest.mark.asyncio
async def test_a_video_model_that_cannot_run_is_not_one_to_choose(monkeypatch):
    monkeypatch.setattr(srv, "_workflow_states", _states_without("ltx25", "h3"))
    monkeypatch.setattr(srv, "_lacks_package_files", lambda pkg, missing: False)
    text = "\n".join(await srv._video_lines())
    assert "- `wan22`" in text and "Choose the video model" not in text


@pytest.mark.asyncio
async def test_what_is_not_ready_is_not_offered(monkeypatch):
    async def states():
        return {f"{n}.{w}": (["missing"] if w in ("text_to_video", "loop", "image_at") else [])
                for n, p in srv.packages().items() for w in p.workflows()}
    monkeypatch.setattr(srv, "_workflow_states", states)
    monkeypatch.setattr(srv, "_lacks_package_files", lambda pkg, missing: False)
    text = "\n".join(await srv._video_lines())
    ltx = next(x for x in text.splitlines() if x.startswith("- `ltx25`"))
    assert "Also from a prompt alone." not in ltx and "No loop here." in ltx
    assert "No image at a moment inside the clip here." in ltx


def test_the_video_skill_stays_small():
    # The chat pastes the skill into every message; what is about making a clip or a
    # scene is in src/arthouse/guides/video, read with a video package's guide.
    skill = (ROOT / "skills" / "generate-video" / "SKILL.md").stat().st_size
    assert skill <= 4_500, skill
    assert (srv.VIDEO_GUIDE / "guide.md").stat().st_size <= 9_000


@pytest.mark.asyncio
async def test_a_compared_video_model_says_what_it_is_good_at(monkeypatch):
    monkeypatch.setattr(srv, "_workflow_states", _no_states)
    lines = await srv._video_lines()
    for name, pkg in srv.packages().items():
        if pkg.timeline is None:
            continue
        line = next(x for x in lines if x.startswith(f"- `{name}`"))
        if pkg.choose is None:
            assert "Good at:" not in line
        else:
            assert f"Good at: {pkg.choose.good_at}." in line
    text = "\n".join(lines)
    # what a model cannot do comes before what it is good at
    assert text.index("leaving out each model") < text.index("Among those left")


async def _guide_tool():
    return next(t for t in await srv.mcp.list_tools() if t.name == "get_guide").description


@pytest.mark.asyncio
async def test_the_chat_knows_every_model_by_name_before_any_list(monkeypatch):
    # Without it, a chat asked for "h3" opened the picture first and used its model.
    text = await _guide_tool()
    for name, pkg in srv.packages().items():
        group = ("Extras, not models" if pkg.works_on else
                 "Image models" if "generate" in pkg.operations else "Video models")
        listed = re.search(rf"{group}: ([^:]*)\.(?: |$)", text).group(1)
        assert f"`{name}` ({pkg.title})" in listed, name
    # The same whatever is installed: it is read at the start of every message.
    monkeypatch.setattr(srv, "_ready", frozenset())
    monkeypatch.setattr(srv, "_last_available", [])
    assert await _guide_tool() == text


@pytest.mark.asyncio
async def test_a_named_model_that_is_not_installed_says_so_in_its_guide(monkeypatch):
    async def installed():
        return ["krea2"]
    monkeypatch.setattr(srv, "available", installed)
    guide = await srv.get_guide("anima")
    assert "Its own model file is not installed" in guide and "Installed here: krea2;" in guide
    assert srv._package_remedy(srv.packages()["anima"]) in guide
    assert "Its own model file is not installed" not in await srv.get_guide("krea2")

    async def unknown():
        return None
    monkeypatch.setattr(srv, "available", unknown)  # ComfyUI did not answer
    assert "Its own model file is not installed" not in await srv.get_guide("anima")


@pytest.mark.asyncio
async def test_every_place_the_chat_reads_puts_the_named_model_first():
    # Said in one place only, the chat went to the model that suited the request better.
    def flat(text):
        return " ".join(text.split())
    skills = {name: flat((ROOT / "skills" / name / "SKILL.md").read_text(encoding="utf-8"))
              for name in ("generate-image", "generate-video")}
    assert "Use the model the user names, even when another suits better" in \
        skills["generate-image"]
    assert "The user named a video model: go to 2 with it" in skills["generate-video"]
    assert "When the user names a model, use it for what it makes" in flat(srv.INSTRUCTIONS)
    assert "The model the user named, also when another" in flat(await _guide_tool())
    assert "even when another suits" in srv.VIDEO_CHOICE[2]
