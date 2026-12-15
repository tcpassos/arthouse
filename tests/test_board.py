"""`make_board`: several finished images laid out in one numbered picture."""
from __future__ import annotations

import json

import pytest
from PIL import Image

from arthouse import boards, server
from tests.test_compare import _image
from tests.test_run_workflow import comfy  # noqa: F401  (a fixture)

def _png(tmp_path, name, size, colour=(200, 0, 0)):
    path = tmp_path / name
    Image.new("RGB", size, colour).save(path)
    return path


def test_columns_by_count():
    assert [boards.columns_for(n) for n in (2, 3, 4, 5, 6, 8, 9, 10, 24)] == [2, 3, 4, 3, 3, 4, 3, 4, 4]


def test_rows_share_a_height_and_fit(tmp_path):
    paths = [_png(tmp_path, "a.png", (896, 1152)), _png(tmp_path, "b.png", (1152, 896)),
             _png(tmp_path, "c.png", (1024, 1024))]
    board = boards.compose(paths, ["Cozinha", None, "Café"])
    assert max(board.size) <= boards.MAX_SIDE
    # One row: as tall as a row may be plus the caption and the edges.
    assert board.height == boards.MAX_ROW_HEIGHT + 44 + 2 * boards.GAP
    # The first picture sits at the edge, scaled to the row's height.
    assert board.getpixel((boards.GAP + 5, boards.GAP + 5)) == (200, 0, 0)


def test_many_images_stay_within_the_longest_side(tmp_path):
    paths = [_png(tmp_path, f"{n}.png", (768, 1344)) for n in range(24)]
    board = boards.compose(paths, columns=2)
    assert max(board.size) <= boards.MAX_SIDE


def test_wide_images_and_odd_labels_stay_within_the_board(tmp_path):
    paths = [_png(tmp_path, f"{n}.png", (1344, 768)) for n in range(4)]
    board = boards.compose(paths, ["Café\nà noite", "   ", None, "x" * 200])
    assert max(board.size) <= boards.MAX_SIDE
    paths = [_png(tmp_path, f"w{n}.png", (997, 211)) for n in range(4)]
    assert boards.compose(paths).width <= boards.MAX_SIDE


def test_a_cut_out_shows_the_board_behind_it(tmp_path):
    clear = Image.new("RGBA", (64, 64), (255, 0, 0, 0))
    clear.save(tmp_path / "cut.png")
    board = boards.compose([tmp_path / "cut.png", _png(tmp_path, "b.png", (64, 64))])
    assert board.getpixel((boards.GAP + 5, boards.GAP + 5)) == boards.BACKGROUND


def test_accents_are_drawn_or_dropped_never_boxes():
    font, wide = boards._font(22)
    if not wide:
        assert boards._ascii("Café à noite 東京") == "Cafe a noite ??"


def test_refusals(tmp_path):
    one = _png(tmp_path, "a.png", (64, 64))
    with pytest.raises(boards.BoardError):
        boards.compose([one])
    with pytest.raises(boards.BoardError):
        boards.compose([one, one], ["x"])
    with pytest.raises(boards.BoardError):
        boards.compose([one, one], columns=3)
    (tmp_path / "bad.png").write_bytes(b"not a picture")
    with pytest.raises(boards.BoardError, match="could not be read"):
        boards.compose([one, tmp_path / "bad.png"])


@pytest.mark.asyncio
async def test_the_tool_makes_a_generation_that_cannot_be_followed(comfy):  # noqa: F811
    ids = [_image(64, seed=n) for n in range(3)]
    result = server.make_board(ids, labels=["1", "2", "3"])
    assert not result.is_error
    told = json.loads(result.content[0].text)
    assert told["operation"] == "board" and told["width"] > told["height"]
    assert told["notes"] == [f"made from: {', '.join(ids)}"] and "finished picture" in told["next"]
    assert result.content[1].type == "image"
    gen = server.gen_mod.load_generation(server.settings().generations_dir, told["generation_id"])
    assert gen.operation == "board" and gen.model == "anima"
    with pytest.raises(server.canvas.MaskError, match="board"):
        server._done_generation(gen.id, editable=True)


@pytest.mark.asyncio
async def test_the_tool_refuses(comfy):  # noqa: F811
    one = _image(64)
    assert server.make_board([one]).is_error
    assert server.make_board([one, _image(64, seed=2)], labels=["a"]).is_error
    assert server.make_board([one, "nope"]).is_error
    assert server.make_board([one, one]).is_error, "the same image twice is one image"
    board = json.loads(server.make_board([one, _image(64, seed=3)]).content[0].text)["generation_id"]
    assert server.make_board([one, board]).is_error, "a board inside a board"
