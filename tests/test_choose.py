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
SKILL_AND_GUIDE_MAX = 52_500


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
            words |= {pkg.name, (pkg.title or pkg.name).split()[0]}
    words -= {"video", "Video"}  # the video tools package; "video" is an ordinary word
    for skill in ("generate-image", "generate-video"):
        text = (ROOT / "skills" / skill / "SKILL.md").read_text(encoding="utf-8")
        text = re.sub(r"\(SDXL, Flux, Illustrious\s+next\s+to\s+Anima, say\)", "", text)
        for word in words:
            assert not re.search(rf"\b{re.escape(word)}\b", text, re.IGNORECASE), (skill, word)


def test_what_the_chat_reads_stays_small():
    skill = (ROOT / "skills" / "generate-image" / "SKILL.md").stat().st_size
    guide = max((MODELS / p.name / "guide.md").stat().st_size for p in _image_packages())
    assert skill <= SKILL_MAX, skill
    assert skill + guide <= SKILL_AND_GUIDE_MAX, skill + guide
