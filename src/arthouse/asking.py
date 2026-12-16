"""When a video waits for the person's yes before it starts.

A draft runs without asking: the package's own size, up to `draft_seconds` of video
in one request of the person's. Anything past it (a larger size, more seconds in the
same request, a finishing workflow) waits until the person says yes: in a form, in
the scene editor, or in words. The rule goes by what is asked for, never by how long
it is guessed to take, so a new graphics card or an empty history does not change it.

"One request" is the person's message in an Open WebUI chat (the chat sends its id
with every call). Over stdio, where there is no such id, it is a chain of videos
continued one from the other, or one scene, within the last half hour.

What each request has made so far, and what the person agreed to, is kept in a small
file in the data directory, written whole under a lock.
"""
from __future__ import annotations

import json
import math
import os
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from arthouse import attachments
from arthouse.modelpkg import ModelPackage

FILE_NAME = "requests.json"
#: A request without a message id ends this many seconds after its last call.
CHAIN_SECONDS = 30 * 60
#: Entries older than this are dropped when the file is written.
KEEP_SECONDS = 24 * 3600

_lock = threading.RLock()


def lock() -> threading.RLock:
    """Held from judging a call to recording it, so two calls of one request cannot
    both pass as the first."""
    return _lock


# ----- which request a call belongs to ------------------------------------------------

@dataclass(frozen=True)
class Request:
    """The request a call belongs to. `message` is the person's message id, when the
    chat sends one; `key` names the request in the file."""
    key: str
    message: str | None = None
    chat: str | None = None


def message_of(headers: Mapping[str, str] | None) -> tuple[str, str] | None:
    """(chat id, message id) of the person's message a call answers, from the headers
    Open WebUI sends. None from another client or a page."""
    if not headers:
        return None
    chat = (headers.get(attachments.CHAT_HEADER) or "").strip()
    message = (headers.get(attachments.MESSAGE_HEADER) or "").strip()
    if attachments._ID.match(chat) and attachments._ID.match(message):
        return chat, message
    return None


def request_for(headers: Mapping[str, str] | None, fallback: str) -> Request:
    """The request of a call: the person's message, or `fallback` (a chain's first
    video, a scene) when the call carries none."""
    found = message_of(headers)
    if found is not None:
        return Request(f"msg:{found[0]}:{found[1]}", message=found[1], chat=found[0])
    return Request(f"chain:{fallback}")


def chain_root(gen_id: str, lookup: Callable[[str], Any], video_keys: tuple[str, ...]
               = ("video",)) -> str:
    """The first video of a chain of continued ones: follows each video's own video
    input back, while there is one."""
    seen: set[str] = set()
    current = gen_id
    while current not in seen and len(seen) < 100:
        seen.add(current)
        gen = lookup(current)
        params = getattr(gen, "params", None) or {}
        before = next((params[k] for k in video_keys if isinstance(params.get(k), str)), None)
        if before is None or lookup(before) is None:
            return current
        current = before
    return current


# ----- the file -----------------------------------------------------------------------

def _path(data_dir: Path) -> Path:
    return data_dir / FILE_NAME


def _read(data_dir: Path) -> dict[str, Any]:
    path = _path(data_dir)
    try:
        data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _write(data_dir: Path, data: dict[str, Any]) -> None:
    now = time.time()
    data = {k: v for k, v in data.items()
            if isinstance(v, dict) and now - (_number(v.get("at")) or 0) < KEEP_SECONDS}
    data_dir.mkdir(parents=True, exist_ok=True)
    tmp = _path(data_dir).with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
    os.replace(tmp, _path(data_dir))


def _entry(data: dict[str, Any], request: Request) -> dict[str, Any]:
    entry = data.get(request.key)
    if not isinstance(entry, dict):
        return {}
    if request.message is None and time.time() - (_number(entry.get("at")) or 0) > CHAIN_SECONDS:
        return {}
    return entry


def made(data_dir: Path, request: Request) -> float:
    """Seconds of video this request has made so far."""
    with _lock:
        return float(_entry(_read(data_dir), request).get("seconds", 0))


def record(data_dir: Path, request: Request, seconds: float) -> None:
    """Add `seconds` of video to what this request has made."""
    with _lock:
        data = _read(data_dir)
        entry = dict(_entry(data, request))
        # Negative takes back what a call that did not start had reserved.
        entry["seconds"] = max(0.0, float(entry.get("seconds", 0)) + float(seconds))
        entry["at"] = time.time()
        data[request.key] = entry
        _write(data_dir, data)


def approve(data_dir: Path, request: Request, verdict: Verdict, by: str,
            what: str = "") -> None:
    """The person agreed to what `verdict` asked about (the call `what`), for this
    request."""
    with _lock:
        data = _read(data_dir)
        entry = dict(_entry(data, request))
        entry["allowed_seconds"] = max(float(entry.get("allowed_seconds", 0)), verdict.total)
        if verdict.size is not None:
            entry["allowed_size"] = max(float(entry.get("allowed_size", 0)), verdict.size)
        if verdict.final:
            entry["allowed_final"] = True
        entry["by"] = by
        entry["at"] = time.time()
        data[request.key] = entry
        # The question is answered: the same yes does not answer another one.
        data.pop(_refusal_key(request, what), None)
        _write(data_dir, data)


#: A yes in words is taken for this long after the question was asked.
REFUSAL_SECONDS = 30 * 60


def _refusal_key(request: Request, what: str) -> str:
    return f"refused:{request.chat or 'local'}:{what}"


def _what(asked: Mapping[str, Any]) -> str:
    return str(asked.get("what") or asked.get("tool") or "")


def note_refusal(data_dir: Path, request: Request, asked: Mapping[str, Any]) -> None:
    """Remember the question a call was refused with (`asked`: what it was for, e.g.
    the tool, the size, the seconds), and in which message, so a yes in words is
    taken only for that, or less, and only from a later message."""
    with _lock:
        data = _read(data_dir)
        data[_refusal_key(request, _what(asked))] = {
            "message": request.message, "asked": dict(asked), "at": time.time()}
        _write(data_dir, data)


def forget_refusal(data_dir: Path, request: Request, asked: Mapping[str, Any]) -> None:
    """A question answered and acted on: a yes later on needs it asked again."""
    with _lock:
        data = _read(data_dir)
        if data.pop(_refusal_key(request, _what(asked)), None) is not None:
            _write(data_dir, data)


def forget_unanswered(data_dir: Path, request: Request) -> None:
    """A call from a later message that does not say yes: the questions asked before
    in this chat went unanswered, and a yes later on is not for them."""
    if request.message is None or request.chat is None:
        return
    prefix = f"refused:{request.chat}:"
    with _lock:
        data = _read(data_dir)
        stale = [k for k, v in data.items() if k.startswith(prefix) and isinstance(v, dict)
                 and v.get("message") != request.message]
        if stale:
            for key in stale:
                data.pop(key)
            _write(data_dir, data)


def _covers(asked: Mapping[str, Any], now: Mapping[str, Any]) -> bool:
    """Whether what a call asks for now is what was asked about, or less."""
    if _what(asked) != _what(now):
        return False
    for key in ("size", "seconds"):
        before, after = _number(asked.get(key)), _number(now.get(key))
        if after is not None and (before is None or after > before + 1e-9):
            return False
    return not (now.get("final") and not asked.get("final"))


def answered(data_dir: Path, request: Request, now: Mapping[str, Any]) -> bool:
    """Whether a yes in words can be taken for a call asking `now`: the user was asked
    about it (or more) a little while ago, and, where the chat sends message ids, in
    an earlier message than this one."""
    with _lock:
        refused = _read(data_dir).get(_refusal_key(request, _what(now)))
    if not isinstance(refused, dict):
        return False
    if time.time() - (_number(refused.get("at")) or 0) > REFUSAL_SECONDS:
        return False
    if request.message is not None and refused.get("message") in (None, request.message):
        return False
    asked = refused.get("asked")
    return isinstance(asked, dict) and _covers(asked, now)


def asked_of(what: str, verdict: Verdict) -> dict[str, Any]:
    """What a refusal asked about, to match a later yes against: `what` names the
    call (the tool, the workflow, the video or scene it works on)."""
    return {"what": what, "size": verdict.size, "seconds": verdict.total,
            "final": verdict.final}


def move(data_dir: Path, old: Request, new: Request) -> None:
    """Carry what a request made and was allowed over to another key (a new video's
    own id, once it has one)."""
    with _lock:
        data = _read(data_dir)
        entry = data.pop(old.key, None)
        if isinstance(entry, dict):
            data[new.key] = entry
            _write(data_dir, data)


# ----- the rule -----------------------------------------------------------------------

@dataclass
class Verdict:
    """What a call asks for, against the draft. `reasons` is empty for a draft."""
    seconds: float = 0.0
    total: float = 0.0
    size: float | None = None
    final: bool = False
    reasons: list[str] = field(default_factory=list)

    @property
    def asks(self) -> bool:
        return bool(self.reasons)


def _number(value: Any) -> float | None:
    try:
        found = float(value)
    except (TypeError, ValueError):
        return None
    return found if math.isfinite(found) else None


def seconds_of(pkg: ModelPackage, values: Mapping[str, Any]) -> float:
    """Seconds of new video one call of the package makes."""
    draft = pkg.draft
    keys = draft.seconds_params if draft is not None else ["seconds", "add_seconds"]
    for key in keys:
        found = _number(values.get(key))
        if found is not None:
            return found
    return 0.0


def judge(pkg: ModelPackage, workflow: str, values: Mapping[str, Any], *,
          default_size: Any, already: float, draft_seconds: float,
          entry: Mapping[str, Any] | None = None) -> Verdict:
    """Whether a call of `workflow` with `values`, in a request that has made
    `already` seconds, is a draft; `entry` holds what the person agreed to."""
    draft = pkg.draft
    seconds = seconds_of(pkg, values)
    verdict = Verdict(seconds=seconds, total=already + seconds)
    if draft is None or draft_seconds <= 0:
        return verdict
    entry = entry or {}
    if workflow in draft.final:
        verdict.final = True
        if not entry.get("allowed_final"):
            verdict.reasons.append("it improves the video (larger or smoother)")
    if draft.size_param:
        size, base = _number(values.get(draft.size_param)), _number(default_size)
        if size is not None and base is not None and size > base + 1e-9:
            verdict.size = size
            if size > float(entry.get("allowed_size", 0)) + 1e-9:
                verdict.reasons.append(f"{draft.size_param} {size:g} is above the draft's "
                                       f"{base:g}")
    if seconds > 0 and verdict.total > draft_seconds + 1e-9 \
            and verdict.total > float(entry.get("allowed_seconds", 0)) + 1e-9:
        verdict.reasons.append(f"it makes {verdict.total:g} s of video in this request, more "
                               f"than the {draft_seconds:g} s a draft runs without asking")
    return verdict


def entry_of(data_dir: Path, request: Request) -> dict[str, Any]:
    with _lock:
        return dict(_entry(_read(data_dir), request))
