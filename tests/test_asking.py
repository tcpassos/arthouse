"""The draft rule: what runs without the person's yes, per request."""
from __future__ import annotations

import time
from types import SimpleNamespace

from arthouse import asking
from arthouse.modelpkg import Draft

HEADERS = {"x-arthouse-chat-id": "chat-1", "x-arthouse-user-message-id": "msg-1"}


def _pkg(**draft):
    return SimpleNamespace(draft=Draft(size_param="resolution", **draft))


def _judge(values, already=0.0, entry=None, workflow="image_to_video", pkg=None):
    return asking.judge(pkg or _pkg(), workflow, values, default_size=480, already=already,
                        draft_seconds=10, entry=entry)


def test_a_draft_runs_and_more_asks():
    assert not _judge({"resolution": 480, "seconds": 5}).asks
    assert not _judge({"resolution": 480, "add_seconds": 5}, already=5).asks
    v = _judge({"resolution": 480, "seconds": 5}, already=10)
    assert v.asks and v.total == 15 and "15 s" in v.reasons[0]
    v = _judge({"resolution": 720, "seconds": 5})
    assert v.asks and v.size == 720 and "720" in v.reasons[0]
    final = SimpleNamespace(draft=Draft(seconds_params=[], final=["upscale"]))
    assert _judge({"video": "x"}, pkg=final, workflow="upscale").final
    assert not _judge({"video": "x"}, pkg=final, workflow="trim").asks


def test_what_the_person_agreed_to_holds_in_the_request():
    entry = {"allowed_seconds": 15, "allowed_size": 720}
    assert not _judge({"resolution": 720, "seconds": 5}, already=10, entry=entry).asks
    assert _judge({"resolution": 720, "seconds": 5}, already=15, entry=entry).asks


def test_no_draft_or_zero_seconds_never_asks():
    assert not asking.judge(SimpleNamespace(draft=None), "x", {"seconds": 50},
                            default_size=None, already=0, draft_seconds=10).asks
    assert not asking.judge(_pkg(), "x", {"resolution": 720, "seconds": 50},
                            default_size=480, already=0, draft_seconds=0).asks


def test_a_request_is_the_message_or_a_chain(tmp_path):
    req = asking.request_for(HEADERS, "g1")
    assert req.key == "msg:chat-1:msg-1" and req.message == "msg-1"
    assert asking.request_for({}, "g1").key == "chain:g1"
    asking.record(tmp_path, req, 5)
    asking.record(tmp_path, req, 5)
    assert asking.made(tmp_path, req) == 10
    other = asking.request_for({**HEADERS, "x-arthouse-user-message-id": "msg-2"}, "g1")
    assert asking.made(tmp_path, other) == 0


def test_a_chain_ends_after_a_while(tmp_path, monkeypatch):
    req = asking.request_for(None, "g1")
    asking.record(tmp_path, req, 5)
    later = time.time() + asking.CHAIN_SECONDS + 1
    monkeypatch.setattr(asking.time, "time", lambda: later)
    assert asking.made(tmp_path, req) == 0


def test_the_chain_root_follows_the_videos_back():
    gens = {"a": SimpleNamespace(params={}), "b": SimpleNamespace(params={"video": "a"}),
            "c": SimpleNamespace(params={"video": "b"})}
    assert asking.chain_root("c", gens.get) == "a"
    loop = {"x": SimpleNamespace(params={"video": "y"}), "y": SimpleNamespace(params={"video": "x"})}
    assert asking.chain_root("x", loop.get) in ("x", "y")


def test_a_yes_in_words_answers_the_question_asked_before(tmp_path):
    asked = {"what": "run_workflow:wan22.image_to_video:", "size": 720, "seconds": 5,
             "final": False}
    first = asking.request_for(HEADERS, "g")
    assert not asking.answered(tmp_path, first, asked)  # never asked
    asking.note_refusal(tmp_path, first, asked)
    assert not asking.answered(tmp_path, first, asked)  # the same message
    later = asking.request_for({**HEADERS, "x-arthouse-user-message-id": "msg-2"}, "g")
    assert asking.answered(tmp_path, later, asked)
    assert asking.answered(tmp_path, later, {**asked, "seconds": 4})
    assert not asking.answered(tmp_path, later, {**asked, "seconds": 10})
    assert not asking.answered(tmp_path, later, {**asked, "what": "render_scene:s1"})
    assert not asking.answered(tmp_path, later, {**asked, "final": True})
    # Answered once: the same yes answers nothing else.
    asking.approve(tmp_path, later, _judge({"resolution": 720, "seconds": 5}), "words",
                   asked["what"])
    assert not asking.answered(tmp_path, later, asked)


def test_a_question_left_unanswered_is_dropped_by_the_next_message(tmp_path):
    asked = {"what": "run_workflow:x:", "size": 720, "seconds": 5}
    first = asking.request_for(HEADERS, "g")
    asking.note_refusal(tmp_path, first, asked)
    asking.forget_unanswered(tmp_path, first)  # the same message: kept
    later = asking.request_for({**HEADERS, "x-arthouse-user-message-id": "msg-2"}, "g")
    asking.forget_unanswered(tmp_path, later)  # a draft in a later message
    third = asking.request_for({**HEADERS, "x-arthouse-user-message-id": "msg-3"}, "g")
    assert not asking.answered(tmp_path, third, asked)


def test_a_yes_in_words_over_stdio_also_needs_the_question(tmp_path, monkeypatch):
    asked = {"what": "run_workflow:x:", "size": 720, "seconds": 5}
    local = asking.request_for(None, "g")
    assert not asking.answered(tmp_path, local, asked)
    asking.note_refusal(tmp_path, local, asked)
    assert asking.answered(tmp_path, local, asked)
    later = time.time() + asking.REFUSAL_SECONDS + 1
    monkeypatch.setattr(asking.time, "time", lambda: later)
    assert not asking.answered(tmp_path, local, asked)


def test_a_reservation_is_taken_back_and_moved(tmp_path):
    new = asking.request_for(None, "new:x")
    asking.record(tmp_path, new, 5)
    asking.record(tmp_path, new, -5)
    assert asking.made(tmp_path, new) == 0
    asking.record(tmp_path, new, 5)
    asking.move(tmp_path, new, asking.Request("chain:g1"))
    assert asking.made(tmp_path, asking.Request("chain:g1")) == 5
    assert asking.made(tmp_path, new) == 0


def test_approve_widens_what_the_request_may_make(tmp_path):
    req = asking.request_for(HEADERS, "g")
    v = _judge({"resolution": 720, "seconds": 5}, already=10)
    asking.approve(tmp_path, req, v, "form")
    entry = asking.entry_of(tmp_path, req)
    assert entry["allowed_seconds"] == 15 and entry["allowed_size"] == 720
    assert entry["by"] == "form"
