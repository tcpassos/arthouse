"""Improving any finished video: a larger picture, more frames a second, or both.

Post-processing only, by the `video` package: `sharper` makes each side up to
FINAL_SCALE times larger (the longer side at most FINAL_LONGEST pixels), `smoother`
doubles the frames a second. A video longer than the upscaler takes at once is
upscaled in pieces cut on whole frames (one seed for all) and joined again. It keeps
the motion: nothing is generated anew.

Which upscaler depends on the video's look (`look_of`): a video made, anywhere up its
chain, from a picture of a package marked `look: anime` is upscaled by
`upscale_anime`, which keeps faces and lines as drawn; any other by `upscale`
(SeedVR2), which invents detail. The look is decided once, when it starts, and kept.

It never starts on the assistant's word alone (arthouse.asking): `improve_video`
asks the person first, and a page's control (the scene editor's quality) is their
yes. What is made, and from which video, goes in `finals.json` in the data folder,
so the chat and the scene editor see the same state.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import re
import secrets
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import Context
from mcp.types import CallToolResult

from arthouse import asking, jobs, montage
from arthouse import server as srv
from arthouse.modelpkg import ModelPackage
from arthouse.render import generate as gen_mod
from arthouse.render import workflow as workflow_mod
from arthouse.render.client import ComfyError
from arthouse.render.generate import Generation, RenderInputError

logger = logging.getLogger(__name__)
mcp = srv.mcp

PKG = "video"
FINAL_SCALE = 1.5
FINAL_LONGEST = 1920
#: At this frame rate or more a video is smooth already: doubling it (LTX's 24 to 48)
#: shows little and risks the interpolator's ghosts, so it is not offered.
SMOOTH_FPS = 24

#: Below this the picture is not made larger: only smoother.
MIN_SCALE = 1.02
#: A final version still marked as being made this long after it started, with no
#: job (arthouse restarted), is reported as stopped.
LOST_AFTER = 60.0
LOST_ELSEWHERE_AFTER = 12 * 3600.0
FILE_NAME = "finals.json"
#: What a video can be raised in: a larger picture, more frames a second.
QUALITIES = ("sharper", "smoother")
#: What the final version is registered as, and what it makes on the way.
FINAL, PIECE = "final", "clip"
#: How a video looks, and the upscaler of each (the realistic one is the default).
ANIME, REALISTIC = "anime", "realistic"
LOOKS = (ANIME, REALISTIC)
UPSCALERS = {ANIME: "upscale_anime", REALISTIC: "upscale"}
#: The param of a scene's joined video that names its scene.
SCENE_PARAM = "scene"
#: How far up a video's chain its look is looked for, and how many scenes back a
#: scene's joined video is looked for.
LOOK_DEPTH = 12
LOOK_SCENES = 50
#: What a generation id looks like (gen_mod.new_generation_id, with a suffix where
#: arthouse registered a file): other text in a generation's params is not one.
_GEN_ID = re.compile(r"\d{8}-\d{6}-[0-9a-f]{4,8}")

_lock = threading.RLock()


class FinalError(Exception):
    """A final version that cannot be made, or was stopped."""


class _Stopped(FinalError):
    pass


# --- the state, by the video it is made from ------------------------------------------

def _path() -> Path:
    return srv.settings().data_dir / FILE_NAME


def _read() -> dict[str, Any]:
    try:
        data = json.loads(_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _write(data: dict[str, Any]) -> None:
    path = _path()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".finals-", suffix=".json")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(data, f)
    os.replace(tmp, path)


def entry(source_id: str) -> dict[str, Any]:
    with _lock:
        found = _read().get(source_id)
    return dict(found) if isinstance(found, dict) else {}


def results() -> dict[str, str]:
    """The improved version of each video improved so far, by the video it came from."""
    with _lock:
        data = _read()
    return {source: found["result_id"] for source, found in data.items()
            if isinstance(found, dict) and isinstance(found.get("result_id"), str)
            and found["result_id"]}


def _update(source_id: str, **changes: Any) -> dict[str, Any]:
    with _lock:
        data = _read()
        found = data.get(source_id)
        found = dict(found) if isinstance(found, dict) else {}
        found.update(changes)
        data[source_id] = found
        _write(data)
        return found


def _gen(gen_id: str | None) -> Generation | None:
    if not gen_id:
        return None
    return gen_mod.load_generation(srv.settings().generations_dir, gen_id)


def _job_key(source_id: str, run: Any) -> str:
    # One key per run: a start right after a run ends never meets the old job.
    return f"final:{source_id}:{run}"


def _alive(source_id: str) -> bool:
    job = jobs.get(_job_key(source_id, entry(source_id).get("at")))
    return job is not None and job.status == "running"


# --- what can be made ------------------------------------------------------------------

def tools() -> ModelPackage | None:
    pkg = srv.profiled_package(PKG)
    ops = pkg.workflows() if pkg else {}
    return pkg if pkg and "upscale" in ops and "interpolate" in ops else None


# --- how a video looks ---------------------------------------------------------------

def _scene_of(gen: Generation) -> Any:
    """The scene whose joined video `gen` is (None when not found)."""
    from arthouse import scene_server, scenes

    if gen.operation != scene_server.SCENE:
        return None
    scene_id = (gen.params or {}).get(SCENE_PARAM)
    if isinstance(scene_id, str):
        try:
            return scenes.load(srv.settings().data_dir, scene_id)
        except (scenes.SceneError, OSError, ValueError):
            return None
    # Joined before the scene was noted on its video: one of the latest scenes.
    for scene in scenes.recent(srv.settings().data_dir, limit=LOOK_SCENES):
        if scene.result_id == gen.id:
            return scene
    return None


def scene_look(scene: Any) -> str:
    """How a scene's video looks: anime when its pictures are made by an anime
    package, or anything it is made from is anime."""
    if _anime_package(getattr(scene, "image_model", None)):
        return ANIME
    return _look_of_ids(_scene_ids(scene), set(), 0)


def _scene_ids(scene: Any) -> list[str]:
    ids: list[str] = []
    for b in scene.blocks:
        ids += [x for x in (b.media, b.start, b.end) if x]
        ids += [k.generation_id for k in b.keyframes]
    for takes in scene.takes.values():
        ids += [t.generation_id for t in takes]
    return ids


def _anime_package(name: str | None) -> bool:
    pkg = srv.packages().get(name) if name else None
    return getattr(pkg, "look", None) == ANIME


def _parents(gen: Generation) -> list[str]:
    """The generations `gen` was made from: its source and the media it was given."""
    ids = [gen.source_id] if gen.source_id else []
    for value in (gen.params or {}).values():
        values = value if isinstance(value, list) else [value]
        ids += [v for v in values if isinstance(v, str) and v]
    return ids


def _look_of_ids(ids: list[str], seen: set[str], depth: int) -> str:
    if depth > LOOK_DEPTH:
        return REALISTIC
    for gen_id in ids:
        if gen_id in seen or not _GEN_ID.fullmatch(gen_id):
            continue
        seen.add(gen_id)
        try:
            gen = _gen(gen_id)
        except (OSError, ValueError) as exc:  # a sidecar that cannot be read
            logger.warning("could not read %s: %s", gen_id, exc)
            continue
        if gen is not None and _look(gen, seen, depth + 1) == ANIME:
            return ANIME
    return REALISTIC


def _look(gen: Generation, seen: set[str], depth: int) -> str:
    if _anime_package(gen.model):
        return ANIME
    scene = _scene_of(gen)
    if scene is not None:
        if _anime_package(scene.image_model):
            return ANIME
        return _look_of_ids(_scene_ids(scene), seen, depth)
    return _look_of_ids(_parents(gen), seen, depth)


def look_of(gen: Generation) -> str:
    """How `gen` looks: anime when it, or anything up its chain (its source, the
    pictures and videos it was made from, a scene's blocks), was made by a package
    marked `look: anime`; realistic otherwise (an uploaded video too)."""
    return _look(gen, {gen.id}, 0)


def upscaler(pkg: Any, look: str | None) -> str:
    """The workflow that makes a video of `look` larger: the anime one where the
    package has it, else SeedVR2."""
    op = UPSCALERS.get(look or REALISTIC, UPSCALERS[REALISTIC])
    ops = pkg.workflows() if hasattr(pkg, "workflows") else {}
    return op if op in ops or not ops else UPSCALERS[REALISTIC]


def limit(pkg: Any, op: str) -> float | None:
    """The longest video one call of `op` takes, in seconds (None: no limit)."""
    try:
        spec = workflow_mod.inputs_of(pkg, op).get("video")
    except (AttributeError, KeyError, TypeError):
        return None
    found = getattr(spec, "max_seconds", None)
    return float(found) if found else None


def scale_of(width: int, height: int) -> float:
    """How many times larger each side gets: at most FINAL_SCALE, the longer side at
    most FINAL_LONGEST pixels (rounded down)."""
    k = max(1.0, min(FINAL_SCALE, FINAL_LONGEST / max(width, height, 1)))
    return math.floor(k * 1000) / 1000


def _can_be_sharper(source: Generation) -> bool:
    return scale_of(source.width or 0, source.height or 0) > MIN_SCALE


def _seconds_of(op: str, source: Generation) -> float:
    from arthouse import scene_server

    return scene_server._typical_seconds(PKG, op, float(source.duration_seconds or 5.0),
                                         history=False)


def _ops(source: Generation | None, want: dict[str, Any]) -> list[str]:
    """The workflows raising `source` to `want` runs (a video still to make: None). A
    sharper picture is made from the video as generated, so a smoother one already made
    is made again on top of it. The upscaler is the one of `want`'s look."""
    made = _made(source, want.get("look")) if source is not None else {}
    ops = []
    if want.get("sharper") and not made.get("sharper"):
        ops.append(UPSCALERS.get(want.get("look") or REALISTIC, UPSCALERS[REALISTIC]))
        if want.get("smoother") or made.get("smoother"):
            ops.append("interpolate")
    elif want.get("smoother") and not made.get("smoother"):
        ops.append("interpolate")
    return ops


def cost(source: Generation, want: dict[str, bool]) -> float:
    """What raising `source` to `want` takes, in seconds, from what is made already:
    a figure that stays put."""
    return sum(_seconds_of(op, source) for op in _ops(source, want))


async def lacking(source: Generation | None, want: dict[str, bool],
                  states: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """What to answer when this ComfyUI cannot run what raising `source` to `want`
    takes (a model file of the package not installed), before anything is promised;
    None when it can, or when ComfyUI cannot be asked (the run then says). `states`:
    what ComfyUI said of the workflows, when it was asked already."""
    if states is None:
        states = await srv._workflow_states()
    pkg = tools()
    if states is None or pkg is None:
        return None
    ops = _ops(source, want)
    # Without the anime upscaler's file the larger picture is made by SeedVR2 (_upscale).
    # A package from before the anime upscaler has no such workflow: SeedVR2 too.
    ops = [UPSCALERS[REALISTIC] if op != UPSCALERS[REALISTIC] and op in UPSCALERS.values()
           and (f"{PKG}.{op}" not in states or states[f"{PKG}.{op}"]) else op for op in ops]
    short = [op for op in ops if states.get(f"{PKG}.{op}")]
    if not short:
        return None
    what = {"upscale": "a sharper picture", "interpolate": "a smoother video"}
    out: dict[str, Any] = {
        "status": "error",
        "error": f"{' and '.join(what.get(op, op) for op in short)} cannot be made here yet: "
                 "this ComfyUI lacks what it needs. Nothing ran.",
    }
    if any(srv._lacks_package_files(pkg, states[f"{PKG}.{op}"]) for op in short):
        out["install_package"] = PKG
        out["next"] = srv._package_remedy(pkg)
    else:
        out["next"] = "`check_environment` says what is missing; tell the user."
    return out


def _made(source: Generation, look: str | None = None) -> dict[str, bool]:
    """What the improved version of `source` has. With `look`, a larger picture made
    by the other look's upscaler does not count: it is made again."""
    found = entry(source.id)
    best = _gen(found.get("result_id"))
    if best is None or best.status != "done" or not best.images:
        return {}
    made = found.get("made") or {}
    out = {k: bool(made.get(k)) for k in QUALITIES}
    # One made before looks were told apart counts for either.
    stored = _stored_look(found)
    if look and out["sharper"] and stored and stored != look:
        out["sharper"] = False
    return out


def _stored_look(found: dict[str, Any]) -> str | None:
    """The look the larger picture was asked for (made by SeedVR2 where the anime
    upscaler could not run: it still answers that ask)."""
    return found.get("made_for") or found.get("made_look") or None


def _best(source: Generation) -> Generation | None:
    best = _gen(entry(source.id).get("result_id"))
    return best if best and best.status == "done" and best.images else None


def labels(source: Generation) -> dict[str, list[str]]:
    """How the page names each quality, as it is and raised: 480p / 720p, 16 / 32 qps."""
    w, h = int(source.width or 0), int(source.height or 0)
    short = min(w, h) or 0
    fps = round(float(source.fps or 16))
    k = scale_of(w, h)
    out = {"sharper": [f"{short}p", f"{round(short * k)}p"]}
    if fps < SMOOTH_FPS:
        out["smoother"] = [f"{fps} fps", f"{fps * 2} fps"]
    return out


def planned(short: int | None, fps: float, seconds: float) -> dict[str, Any]:
    """Before a video exists (a scene not yet generated): what its quality is called
    and what each raise would take, from its planned size (shorter side, in pixels;
    None when not known), frames a second and length. Empty without the video package."""
    if tools() is None:
        return {}
    fps_n = round(float(fps or 16))
    if short:
        # The longer side as a 16:9 picture: what decides how much larger it can get.
        k = scale_of(round(short * 16 / 9), short)
        sharper = [f"{short}p", f"{round(short * k)}p"] if k > MIN_SCALE else None
    else:
        sharper = ["1x", f"{FINAL_SCALE:g}x"]
    out_labels = ({"smoother": [f"{fps_n} fps", f"{fps_n * 2} fps"]}
                  if fps_n < SMOOTH_FPS else {})
    if sharper:
        out_labels["sharper"] = sharper
    pkg = tools()
    longest = limit(pkg, "interpolate")
    if longest is not None and float(seconds or 0) > longest:
        return {}
    from arthouse import scene_server

    def took(op: str) -> float:
        return scene_server._typical_seconds(PKG, op, float(seconds or 5.0), history=False)

    rates = {"smoother": round(took("interpolate"))} if "smoother" in out_labels else {}
    if sharper:
        # Which upscaler is not known before the video exists: the slower one.
        rates["sharper"] = round(max(took(op) for op in UPSCALERS.values()))
    return {"quality_labels": out_labels, "improve_seconds": rates}


def problem(source: Generation | None, want: dict[str, bool] | None = None) -> str | None:
    """Why `source` cannot be raised to `want` now (with no `want`: at all); None when
    it can."""
    if source is None or source.status != "done" or not source.images:
        return "that is not a finished video"
    if Path(source.images[0]).suffix.lower() not in workflow_mod.VIDEO_TYPES:
        return "that is not a video"
    if source.operation == FINAL:
        return "that video is already improved: improve the one it was made from"
    if entry(source.id).get("finalizing"):
        return "it is being improved"
    pkg = tools()
    if pkg is None:
        return f"improving a video needs the {PKG} package"
    most = limit(pkg, "interpolate")
    if most and float(source.duration_seconds or 0) > most + 1e-6:
        return (f"a video is improved up to {most:g} s; this one is "
                f"{float(source.duration_seconds or 0):g} s")
    if want is not None:
        if want.get("sharper") and not _can_be_sharper(source):
            return "it is as large as it gets already"
        if want.get("smoother") and not _made(source).get("smoother") \
                and round(float(source.fps or 16)) >= SMOOTH_FPS:
            return f"it is smooth already ({round(float(source.fps or 16))} fps)"
        if not cost(source, want):
            return "it is so already"
    return None


def state(source: Generation | None, *, for_page: bool = False) -> dict[str, Any]:
    """How `source` is improved, as a caller shows it: `quality` (what is made:
    sharper, smoother), `improved` (the video that has it), `improving` (with
    `improving_to` and `improve_stopping`), `improve_error`, `quality_labels`, and
    `improve_seconds` (what each raise would take) while one can be made."""
    if source is None:
        return {}
    _check_lost(source.id)
    found = entry(source.id)
    made = _made(source)
    out: dict[str, Any] = {"quality": {k: made.get(k, False) for k in QUALITIES},
                           "quality_labels": labels(source)}
    best = _best(source)
    if best is not None:
        out["improved"] = {"generation_id": best.id,
                           **({"url": srv._image_url(best.images[0])} if for_page else {})}
    if found.get("finalizing"):
        out["improving"] = True
        out["improving_to"] = {k: bool((found.get("want") or {}).get(k)) for k in QUALITIES}
        if found.get("stopping"):
            out["improve_stopping"] = True
    elif found.get("error"):
        out["improve_error"] = found["error"]
    if found.get("note") and not found.get("finalizing"):
        out["improve_note"] = found["note"]
    if problem(source) is None:
        rates = {k: round(cost(source, {**made, k: True}))
                 for k in QUALITIES
                 if not made.get(k) and (k != "sharper" or _can_be_sharper(source))
                 and (k != "smoother" or round(float(source.fps or 16)) < SMOOTH_FPS)}
        if rates:
            out["improve_seconds"] = rates
    return out


def _running(pid: Any) -> bool:
    """Whether a process `pid` is alive here (unknown counts as alive)."""
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        return True
    return True


def _check_lost(source_id: str) -> None:
    """An improvement whose job is gone (arthouse restarted) is reported as stopped:
    what it made on the way is not picked up again."""
    found = entry(source_id)
    age = time.time() - float(found.get("at") or 0)
    # Another arthouse on the same data folder may be making it: a run is known lost
    # when it was this process's, or its process is gone (or after half a day).
    pid = found.get("pid")
    known = pid == os.getpid() or not _running(pid)
    if found.get("finalizing") and not _alive(source_id) \
            and age > (LOST_AFTER if known else LOST_ELSEWHERE_AFTER):
        with _lock:
            if entry(source_id).get("finalizing") and not _alive(source_id):
                _update(source_id, finalizing=False, stopping=False, running=None,
                        error="stopped when arthouse restarted; ask again")


def wanted(source: Generation, sharper: bool = False, smoother: bool = False,
           look: str | None = None) -> dict[str, Any]:
    """What `source` should end up as: what is made already, plus what is asked, and
    how it looks: `look` when given (a larger picture made for the other look is then
    made again), else the look it was made larger for, else `look_of`."""
    made = _made(source)
    if look not in LOOKS:
        look = (_stored_look(entry(source.id)) if made.get("sharper") else None) \
            or look_of(source)
    return {"sharper": bool(sharper or made.get("sharper")),
            "smoother": bool(smoother or made.get("smoother")), "look": look}


# --- starting and stopping --------------------------------------------------------------

def start_final(source: Generation, want: dict[str, bool]) -> None:
    """Raise `source` to `want` in the background. The caller has the person's yes.
    Raises FinalError when it cannot be made."""
    with _lock:
        look = want.get("look") if want.get("look") in LOOKS \
            else wanted(source, False, False)["look"]
        found = problem(source, {**want, "look": look})
        if found:
            raise FinalError(found)
        at = time.time()
        _update(source.id, finalizing=True, stopping=False, running=None, error=None,
                note=None, at=at, pid=os.getpid(),
                want={**{k: bool(want.get(k)) for k in QUALITIES}, "look": look})
        # Under the lock: a stop can never come between marking it and starting it.
        jobs.start(_job_key(source.id, at), f"improving {source.id}",
                   lambda job: asyncio.run(_make(source.id)))


def stop_final(source_id: str) -> bool:
    """Stop improving `source_id`. False when nothing is being made."""
    from arthouse import scene_server

    with _lock:
        found = entry(source_id)
        if not found.get("finalizing"):
            return False
        if not _alive(source_id):
            _update(source_id, finalizing=False, stopping=False, running=None)
            return True
        _update(source_id, stopping=True)
        gen = _gen(found.get("running"))
    if gen is not None:
        scene_server._cancelled.add(gen.id)
        _cancel_soon(gen)
    return True


def _cancel_soon(gen: Generation) -> None:
    def run() -> None:
        asyncio.run(_cancel([gen]))

    threading.Thread(target=run, daemon=True).start()


# --- making it ------------------------------------------------------------------------

async def _start_workflow(pkg: ModelPackage, name: str, inputs: dict[str, Any]) -> Generation:
    from arthouse import scene_server

    return await scene_server._start_workflow(pkg, name, inputs)


async def _wait(gen: Generation) -> Generation:
    from arthouse import scene_server

    return await scene_server._wait(gen)


async def _cancel(gens: list[Generation]) -> None:
    from arthouse import scene_server

    await scene_server._cancel(gens)


async def _step(source_id: str, pkg: ModelPackage, name: str, inputs: dict[str, Any],
                made: list[Generation]) -> Generation:
    """Run one workflow of the final version, kept in the state so it can be stopped;
    what it makes goes to `made` at once (to be let go of at the end)."""
    from arthouse import scene_server

    if entry(source_id).get("stopping"):
        raise _Stopped("stopped")
    gen = await _start_workflow(pkg, name, inputs)
    made.append(gen)
    found = _update(source_id, running=gen.id)
    if found.get("stopping"):
        scene_server._cancelled.add(gen.id)
        await _cancel([gen])
    gen = await _wait(gen)
    if gen.id in scene_server._cancelled:
        raise _Stopped("stopped")
    if gen.status != "done" or not gen.images:
        raise FinalError(f"{name} failed: {gen.error or gen.status}")
    return gen


def _register(path: Path, source: Generation, operation: str) -> Generation:
    from arthouse import scene_server

    try:
        return scene_server._register(path, operation=operation, model=source.model,
                                      source=source, prompt=source.prompt)
    except Exception:
        path.unlink(missing_ok=True)
        raise


def _discard(gen: Generation) -> None:
    """Let go of a generation made on the way, and its files."""
    try:
        for name in [*gen.images, *([gen.sheet] if gen.sheet else [])]:
            Path(name).unlink(missing_ok=True)
        gen_mod.forget_generation(srv.settings().generations_dir, gen.id)
    except OSError as exc:
        logger.warning("could not remove %s: %s", gen.id, exc)


async def _lacks(pkg: ModelPackage, name: str) -> str | None:
    """What this ComfyUI lacks to run `name` (an install from before it was added to
    the package lacks its file), in words; None when it has it all."""
    try:
        info = await srv._object_info(srv._client())
        lacking = workflow_mod.missing(pkg, name, info)
    except Exception as exc:  # noqa: BLE001  (unknown: the run itself will tell)
        logger.warning("could not check %s.%s: %s", PKG, name, exc)
        return None
    if not lacking:
        return None
    if lacking.get("node_types"):
        return "this ComfyUI lacks the nodes " + ", ".join(lacking["node_types"])
    files = sorted({str(v.get("value")) for v in lacking.get("values") or []})
    return "the file " + ", ".join(files) + " is not installed (install the video package again)"


async def _upscale(source_id: str, pkg: ModelPackage, source: Generation,
                   made: list[Generation], look: str) -> tuple[Generation, str, str | None]:
    """`source` with a larger picture, by the upscaler of `look` (SeedVR2 where the
    anime one cannot run here): in pieces cut on whole frames where it is longer than
    the upscaler takes at once (one seed for all), joined again. Also gives the look
    it was made with, and a note when that is not the look asked."""
    cfg = srv.settings()
    name = upscaler(pkg, look)
    note = None
    why = await _lacks(pkg, name) if name != UPSCALERS[REALISTIC] else None
    if why:
        note = f"made larger with SeedVR2, not the anime upscaler: {why}"
        name = UPSCALERS[REALISTIC]
    if name == UPSCALERS[REALISTIC]:
        look = REALISTIC
    path = Path(source.images[0])
    w, h, fps, frames = await asyncio.to_thread(montage.info, path)
    fps = fps or 16.0
    scale = scale_of(w, h)
    most = limit(pkg, name)
    per = max(1, math.floor(most * fps)) if most else max(frames, 1)
    n = max(1, math.ceil(frames / per))
    pieces = [source]
    if n > 1:
        pieces = []
        for i in range(n):
            if entry(source_id).get("stopping"):
                raise _Stopped("stopped")
            a, b = round(frames * i / n), round(frames * (i + 1) / n)
            out = cfg.images_dir / f"{gen_mod.new_generation_id()}_{i + 1}.mp4"
            await asyncio.to_thread(montage.cut, path, out, start=a / fps,
                                    end=b / fps if i < n - 1 else None)
            piece = _register(out, source, PIECE)
            made.append(piece)
            pieces.append(piece)
    # SeedVR2 takes a seed; the anime upscaler has none (an input it lacks is refused).
    extra = {"seed": secrets.randbelow(2**31)} if name == UPSCALERS[REALISTIC] else {}
    larger = [await _step(source_id, pkg, name, {"video": p.id, "scale": scale, **extra}, made)
              for p in pieces]
    if len(larger) == 1:
        return larger[0], look, note
    out = cfg.images_dir / f"{gen_mod.new_generation_id()}.mp4"
    # The pieces are one video cut on whole frames: its own sound goes back whole,
    # with no fade at the joins.
    await asyncio.to_thread(montage.join, [montage.Part(Path(g.images[0])) for g in larger],
                            out, fps=fps, sound_from=path)
    up = _register(out, source, PIECE)
    made.append(up)
    return up, look, note


async def _make(source_id: str) -> None:
    from arthouse import scene_server

    cfg = srv.settings()
    result: Generation | None = None
    error: str | None = None
    made: list[Generation] = []
    want: dict[str, Any] = {}
    made_look: str | None = None
    made_for: str | None = None
    note: str | None = None
    try:
        found = entry(source_id)
        if found.get("stopping"):
            raise _Stopped("stopped")
        want = found.get("want") or {}
        source = _gen(source_id)
        pkg = tools()
        if source is None or not source.images or pkg is None:
            raise FinalError("the video or the video package is gone")
        look = want.get("look") if want.get("look") in LOOKS else REALISTIC
        have = _made(source, look)
        best = _best(source)
        made_look, made_for = found.get("made_look"), found.get("made_for")
        if want.get("sharper") and not have.get("sharper"):
            # A larger picture is made from the video as generated; frames are added
            # after, as interpolating first would upscale twice the frames.
            result, made_look, note = await _upscale(source_id, pkg, source, made, look)
            made_for = look
            if want.get("smoother"):
                result = await _step(source_id, pkg, "interpolate", {"video": result.id}, made)
        else:
            base = best if best is not None and have.get("sharper") else source
            result = await _step(source_id, pkg, "interpolate", {"video": base.id}, made)
        if entry(source_id).get("stopping"):
            if all(g.id != result.id for g in made):
                made.append(result)  # stopped while the last pieces were put together
            raise _Stopped("stopped")
        result.operation, result.source_id = FINAL, source.id
        gen_mod.save_generation(cfg.generations_dir, result)
        made = [g for g in made if g.id != result.id]
    except Exception as exc:
        if not isinstance(exc, (FinalError, montage.MontageError, OSError, ComfyError,
                                RenderInputError, scene_server.SceneError)):
            logger.exception("improving %s", source_id)
        error = str(exc) or type(exc).__name__
        result = None
    for gen in made:
        scene_server._cancelled.discard(gen.id)
        _discard(gen)
    if result is not None:
        scene_server._cancelled.discard(result.id)
    try:
        changes: dict[str, Any] = {"finalizing": False, "stopping": False, "running": None,
                                   "error": None if result or error == "stopped"
                                   else (error or "failed")}
        if result is not None:
            changes.update(result_id=result.id, made={k: bool(want.get(k)) for k in QUALITIES},
                           made_look=made_look if want.get("sharper") else None,
                           made_for=made_for if want.get("sharper") else None,
                           **({"note": note} if note else {}))
        _update(source_id, **changes)
    except OSError:
        logger.exception("could not note how %s was improved", source_id)


# --- the tool ---------------------------------------------------------------------------

def _told(payload: dict[str, Any], *, error: bool = False) -> CallToolResult:
    from arthouse import scene_server

    return scene_server._told(payload, error=error)


@mcp.tool(structured_output=False)
async def improve_video(video: str, sharper: bool = False, smoother: bool = False,
                        look: str | None = None, stop: bool = False,
                        user_confirmed: str | None = None,
                        ctx: Context | None = None) -> CallToolResult:
    """Improve a finished video (a clip, a continued video, a scene's joined video),
    in the background: `sharper` makes the picture larger, `smoother` doubles the
    frames a second. Either or both. It keeps the motion: nothing is generated again.
    With neither, it gives the `options` to offer (each with its size and time) and
    says how the video is improved and how it is going; `stop` stops it. It always
    waits for the user's yes: the option they pick from that list, or an answer to
    `ask_user`, in their words in a later message, goes in `user_confirmed`.
    `look` (anime or realistic) picks how `sharper` redraws: leave it out and it
    follows what the video was made from (anime for a video from an anime picture).
    Give it only for an uploaded video, or when the user says the look is wrong: it
    asks for `sharper` too, and a larger picture made for the other look is made again."""
    source = _gen(video)
    if stop:
        stopped = source is not None and stop_final(source.id)
        if stopped:
            from arthouse import scene_server
            scene_server.stopped(source.id)
        return _told({"stopped": stopped, **_with_next(source, state(source))})
    found = problem(source)
    if found in ("that is not a finished video", "that is not a video"):
        return _told({"status": "error", "error": found}, error=True)
    assert source is not None
    if look is not None and look not in LOOKS:
        return _told({"status": "error", "error": "look is anime or realistic"}, error=True)
    # A look is how the larger picture is redrawn: giving one asks for it.
    sharper = sharper or look is not None
    if entry(source.id).get("finalizing"):
        return _told(_with_next(source, state(source)))
    if not (sharper or smoother):
        return _told(await _offer(source, ctx))
    want = wanted(source, sharper, smoother, look)
    found = problem(source, want)
    if found:
        return _told({"status": "error", "error": found}, error=True)
    short = await lacking(source, want)
    if short is not None:
        if short.get("install_package") and _picked(source, want, ctx, user_confirmed):
            # The user picked it: the question stands while the package is installed,
            # and their yes to installing it, in a later message, is the yes to this too.
            _note_question(source, want, ctx)
            short["next"] = (f"{short['next']} Once it is installed, call improve_video "
                             "again with the same sharper/smoother (and `look`, "
                             "if one was given) and, in "
                             "`user_confirmed`, the user's words that said yes to "
                             "installing: they cover this too.")
        return _told(short, error=True)
    out = _asks(source, want, ctx, user_confirmed)
    if out is not None:
        return _told(out, error=bool(out.pop("is_error", False)))
    out = _with_next(source, state(source))
    from arthouse import scene_server

    found_scene = scene_server.improving(source.id)
    if found_scene is not None and srv._page_seen(ctx, srv.TIMELINE) \
            and scene_server._editor_shown(ctx):
        scene_id, watched = found_scene
        if not watched:
            out["next"] = (f"The video is being improved. Call show_scene with scene_id "
                           f"{scene_id} (once): the scene editor below shows how it goes "
                           "and tells the chat when it is done. Tell the user in a sentence "
                           "and stop.")
        else:
            out["next"] = ("The video is being improved: the scene editor shows how it "
                           "goes and tells the chat when it is done. Tell the user in a "
                           "sentence and stop.")
    return _told(out)


#: The ways a video can be improved, in the order they are offered.
_CHOICES = ({"sharper": True, "smoother": True}, {"sharper": True, "smoother": False},
            {"sharper": False, "smoother": True})


async def _offer(source: Generation, ctx: Context | None) -> dict[str, Any]:
    """How `source` is improved, with the ways it can still be (`options`): what each
    makes and takes. The list is the question: a pick from it in a later message is
    the user's yes."""
    out = _with_next(source, state(source))
    request = asking.request_for(srv._request_headers(ctx), f"final:{source.id}")
    if srv._page_seen(ctx, srv.TIMELINE) and request.message is None:
        # A pick in words cannot be told from the assistant's own here: no list.
        if not out.get("next"):
            out["next"] = ("The user picks the quality in the scene editor (beside its "
                           "main button), for a scene's video. Tell them.")
        return out
    if found := problem(source):
        if found != "it is so already":
            out["cannot"] = found
        return out
    names = labels(source)
    options: list[dict[str, Any]] = []
    seen: set[tuple[bool, bool]] = set()
    states = await srv._workflow_states()
    for choice in _CHOICES:
        want = wanted(source, **choice)
        key = (want["sharper"], want["smoother"])
        if key in seen or problem(source, want) is not None \
                or {k: want[k] for k in QUALITIES} == _made_want(source):
            continue
        seen.add(key)
        to = ", ".join(names[k][1] for k in QUALITIES if choice[k])
        option = {"number": len(options) + 1, **choice,
                  "makes": f"{' and '.join(k for k in QUALITIES if choice[k])} ({to})",
                  "minutes": max(1, round(cost(source, want) / 60))}
        if states is not None and await lacking(source, want, states) is not None:
            option["needs"] = f"install_package {PKG} first"
        options.append(option)
        _note_question(source, want, ctx)
    if not options:
        return out
    out["options"] = options
    _update(source.id, offered=True)
    before = f"{out['next']} " if out.get("next") else ""
    tried = (f"The last improvement failed: {out['improve_error']}. "
             if out.get("improve_error") else "")
    out["next"] = (before + tried + "Show the user these options as a short numbered list, in their "
                   "language, each with what it makes and its minutes (and that it first "
                   "needs the video package, where it says so), and stop. The option they "
                   "pick, in their next message, is their yes: call improve_video with "
                   "its sharper and smoother and their words in `user_confirmed`.")
    return out


def _made_want(source: Generation) -> dict[str, bool]:
    made = _made(source)
    return {k: bool(made.get(k)) for k in QUALITIES}


def offered(source_id: str) -> bool:
    """Whether the ways to improve this video were offered already."""
    return bool(entry(source_id).get("offered"))


def _question(source: Generation, want: dict[str, bool]) -> tuple[str, dict[str, Any], str, int]:
    """The question improving `source` to `want` asks: (its key, what it asks, what it
    makes, its minutes)."""
    what = (f"improve_video:{source.id}:{int(want['sharper'])}{int(want['smoother'])}:"
            f"{want.get('look') or REALISTIC}:{entry(source.id).get('at', 0)}")
    minutes = max(1, round(cost(source, want) / 60))
    names = labels(source)
    to = " and ".join(names[k][1 if want.get(k) else 0] for k in QUALITIES if k in names)
    verdict = asking.Verdict(final=True, reasons=[f"improving it to {to} takes about {minutes} min"])
    return what, asking.asked_of(what, verdict), to, minutes


def _picked(source: Generation, want: dict[str, bool], ctx: Context | None,
            user_confirmed: str | None) -> bool:
    """Whether the user's words say yes to improving `source` to `want`: an answer, in a
    later message, to the question noted when it was offered or asked."""
    if not (user_confirmed or "").strip():
        return False
    request = asking.request_for(srv._request_headers(ctx), f"final:{source.id}")
    if srv._page_seen(ctx, srv.TIMELINE) and request.message is None:
        return False
    _, asked, _, _ = _question(source, want)
    return asking.answered(srv.settings().data_dir, request, asked)


def _note_question(source: Generation, want: dict[str, bool], ctx: Context | None) -> None:
    """Note that the user is asked about improving `source` to `want` in this message."""
    cfg = srv.settings()
    request = asking.request_for(srv._request_headers(ctx), f"final:{source.id}")
    _, asked, _, _ = _question(source, want)
    asking.note_refusal(cfg.data_dir, request, asked)


def _asks(source: Generation, want: dict[str, bool], ctx: Context | None,
          user_confirmed: str | None) -> dict[str, Any] | None:
    """None once started on the person's yes; else what to answer (the question)."""
    cfg = srv.settings()
    request = asking.request_for(srv._request_headers(ctx), f"final:{source.id}")
    words = (user_confirmed or "").strip()
    # The question is for this video, this result and this round: a yes said before
    # an earlier start (by a page's button) does not start it again.
    what, asked, to, minutes = _question(source, want)
    pages = srv._page_seen(ctx, srv.TIMELINE)
    # Where the chat does not say which message a call comes from, a yes in words
    # cannot be told from the assistant's own: with a page there, only its control.
    if not (pages and request.message is None) and words \
            and asking.answered(cfg.data_dir, request, asked):
        try:
            start_final(source, want)
        except FinalError as exc:
            return {"status": "error", "error": str(exc), "is_error": True}
        # The yes is for this video only: an empty verdict allows nothing else.
        asking.approve(cfg.data_dir, request, asking.Verdict(), "words", what)
        return None
    if not words:
        asking.forget_unanswered(cfg.data_dir, request)
    asking.note_refusal(cfg.data_dir, request, asked)
    out = {"status": "needs_yes", "video": source.id,
           "ask_user": f"Improve the video to {to}{_as_look(source, want)}? "
                       f"It takes about {minutes} min.",
           "next": srv._ASK_FIRST}
    if pages and request.message is None:
        out["next"] = ("Nothing ran. A yes in words cannot start it here: the user picks "
                       "the quality in the scene editor (beside its main button), for a "
                       "scene's video. Tell them, and do not call this again for it.")
    return out


def _as_look(source: Generation, want: dict[str, Any]) -> str:
    """How the question names the look, when a larger picture is made."""
    look = want.get("look")
    if not want.get("sharper") or _made(source, look).get("sharper") or look not in LOOKS:
        return ""
    return f", redrawn as {look}"


def described(now: dict[str, Any]) -> str:
    """What the improved video is, from `state`'s quality and labels, for the
    assistant: what it is now and what it was raised from ("" when not known)."""
    made, names = now.get("quality") or {}, now.get("quality_labels") or {}
    pairs = {k: names[k] for k in QUALITIES if len(names.get(k) or []) == 2}
    raised = [k for k in QUALITIES if made.get(k) and k in pairs]
    if not raised:
        return ""
    is_ = ", ".join(pairs[k][1 if made.get(k) else 0] for k in QUALITIES if k in pairs)
    was = ", ".join(pairs[k][0] for k in raised)
    out = f" It is {is_} (raised from {was})."
    if "sharper" in raised:
        out += (f" Its picture is {pairs['sharper'][1]} already: do not offer to make it "
                "again at a higher resolution.")
    return out


def _with_next(source: Generation | None, now: dict[str, Any]) -> dict[str, Any]:
    if source is None:
        return now
    out = {"video": source.id, **now}
    if now.get("improving"):
        out["next"] = ("The video is being improved. Tell the user and stop; call "
                       "improve_video again (no sharper or smoother) when they ask how it "
                       "is going.")
    elif "improved" in now:
        out["next"] = (f"The improved video is generation {now['improved']['generation_id']}."
                       f"{described(now)} To show it, call play_video with that id (once).")
    return out
