"""What the model read for a generation (arthouse.render.readtext)."""
from arthouse import modelpkg
from arthouse.render.generate import Generation
from arthouse.render.readtext import read_texts


def gen(gid: str, **kw) -> Generation:
    base = dict(id=gid, model="anima", status="done", prompt_id="p", prompt="", seed=1, size="1:1",
                width=8, height=8)
    base.update(kw)
    return Generation(**base)


def texts(g: Generation, *known: Generation):
    found = {k.id: k for k in known}
    return [(t.title, t.text, "from the source" if t.source else None) for t in read_texts(g, found.get, presets)]


presets = None


def test_a_render_read_its_prompt_and_negative():
    g = gen("a", prompt=" a cat ", negative_prompt="blurry")
    assert texts(g) == [("Prompt", "a cat", None), ("Negative prompt", "blurry", None)]


def test_a_render_at_cfg_1_ignores_the_negative():
    g = gen("a", prompt="a cat", negative_prompt="blurry", params={"cfg": 1.0, "steps": 8})
    assert texts(g) == [("Prompt", "a cat", None)]


def test_a_workflow_at_cfg_1_ignores_the_negative_unless_nag_is_on():
    g = gen("a", prompt="walks", negative_prompt="static", workflow="image_to_video", model="wan22",
            params={"cfg": 1.0, "nag": 0})
    assert texts(g) == [("Prompt", "walks", None)]
    g.params = {"nag": 11}
    assert [t[0] for t in texts(g)] == ["Prompt", "Negative prompt"]
    g.params = {"cfg": 3.5}
    assert [t[0] for t in texts(g)] == ["Prompt", "Negative prompt"]


def test_a_preset_that_raises_the_cfg_puts_the_negative_to_work():
    g = gen("a", prompt="walks", negative_prompt="static", workflow="image_to_video", model="wan22",
            params={"cfg": 1.0, "nag": 0, "motion": "natural"})
    found = read_texts(g, lambda _: None, lambda _: {"17.cfg": 2.0, "22.value": 10})
    assert [t.kind for t in found] == ["prompt", "negative"]
    assert [t.kind for t in read_texts(g, lambda _: None, lambda _: {"22.value": 10})] == ["prompt"]


def test_instruct_read_its_instruction_not_the_description():
    g = gen("b", prompt="1girl, red dress", operation=modelpkg.INSTRUCT, instruction="Make the dress blue.",
            source_id="a")
    assert texts(g) == [("Instruction", "Make the dress blue.", None)]


def test_what_read_nothing_shows_its_source_as_such():
    source = gen("a", prompt="a cat on a mat")
    cut = gen("c", prompt="a cat on a mat", operation=modelpkg.CUTOUT, source_id="a")
    clip = gen("d", prompt="a cat on a mat", prompt_id="", operation="clip", source_id="c")
    assert texts(cut, source) == [("Prompt", "a cat on a mat", "from the source")]
    assert texts(clip, source, cut) == [("Prompt", "a cat on a mat", "from the source")]


def test_nothing_read_and_nothing_to_go_back_to():
    imported = gen("i", prompt_id="", operation="import")
    interpolated = gen("v", prompt="", workflow="interpolate", model="video")
    loop = gen("x", prompt_id="", source_id="y")
    other = gen("y", prompt_id="", source_id="x")
    assert texts(imported) == []
    assert texts(interpolated) == []
    assert texts(loop, other) == []
    assert texts(gen("z", prompt_id="", source_id="gone")) == []
