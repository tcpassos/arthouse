"""The scene editor: its tools, its page and the job that generates a scene's blocks.

`plan_scene` makes a scene and opens the editor page in the chat; the page reads the
scene through a resource (a chat program asks the user before every tool a page
calls, never before a read) and calls `render_scene` or `scene_update` only when the
user clicks. `get_scene` tells the assistant what the scene is now and what the user
changed. Generating runs as a job of the server, block after block, and goes on with
the page closed.

Imported at the end of `server`, which owns the MCP server these register on.
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
import re
import secrets
import time
from pathlib import Path
from typing import Any

import mcp_media
from mcp.server.mcpserver import Context
from mcp.types import CallToolResult, TextContent

from arthouse import finishing, images, imports, jobs, montage, scenes, video
from arthouse import elements as elements_mod
from arthouse import server as srv
from arthouse.modelpkg import MEDIA, ModelPackage
from arthouse.render import generate as gen_mod
from arthouse.render import library, videotag
from arthouse.render import workflow as workflow_mod
from arthouse.render.client import ComfyError
from arthouse.render.generate import Generation, RenderInputError
from arthouse.scenes import Scene, SceneError

logger = logging.getLogger(__name__)
mcp = srv.mcp

PAGE_URI = "ui://arthouse/timeline"
SCENE_URI = "arthouse://scenes/{scene_id}"
UPLOAD_URI = "arthouse://scenes/{scene_id}/upload"
#: `operation` of the generations a scene makes besides the workflows' own.
CLIP, FRAME, SCENE = "clip", "frame", "scene"
#: Seconds one wait on ComfyUI lasts inside the job, between looks at "stop".
WAIT_STEP = 20.0
#: What a block takes when nothing has run yet to compare with (A40, 640 px, 5 s).
TYPICAL = {"upscale": 150.0, "upscale_anime": 180.0, "interpolate": 35.0,
           "first_last": 246.0, "image_to_video": 165.0, "loop": 164.0, "extend_svi": 130.0,
           "extend": 182.0, "text_to_video": 152.0}
UPLOAD_MAX = 64 * 1024 * 1024
VIDEO_UPLOAD_SECONDS = 60


# --- helpers ---------------------------------------------------------------------------

def _cfg():
    return srv.settings()


def _pkg(scene: Scene) -> ModelPackage:
    pkg = srv.profiled_package(scene.model)
    if pkg is None or pkg.timeline is None:
        raise SceneError(f"the model '{scene.model}' makes no scenes here")
    return pkg


def _gen(gen_id: str | None) -> Generation | None:
    if not gen_id:
        return None
    try:
        return gen_mod.load_generation(_cfg().generations_dir, gen_id)
    except (ValueError, OSError):
        return None


def _media_seconds(scene: Scene) -> dict[str, float]:
    out = {}
    for b in scene.blocks:
        if b.kind == "video" and b.media:
            gen = _gen(b.media)
            if gen and gen.duration_seconds:
                out[b.media] = gen.duration_seconds
    return out


def _voices(scene: Scene) -> dict[str, scenes.Speaker]:
    """Who the scene's blocks have saying a line, and their voice."""
    found = {}
    for who in {b.speech.who for b in scene.blocks if b.speech is not None}:
        try:
            entry = elements_mod.load(_cfg().data_dir, who)
        except elements_mod.ElementError:
            continue
        found[who] = scenes.Speaker(entry.name, elements_mod.voice_mark(entry))
    return found


def _plans(scene: Scene) -> list[dict[str, Any]]:
    # A line whose audio is gone is one still to be made.
    there = {bid: [x for x in lines if _gen(x.generation_id) is not None]
             for bid, lines in scene.lines.items()}
    return scenes.plans(scene.model_copy(update={"lines": there}), _pkg(scene),
                        _media_seconds(scene), _voices(scene))


def _check_media(scene: Scene) -> list[str]:
    """Every image and video a block names is a finished generation of the right kind."""
    problems = []
    for n, b in enumerate(scene.blocks, 1):
        wanted = [("media", b.media, "video")] if b.kind == "video" else \
                 [("start", b.start, "image"), ("end", b.end, "image")]
        for field, gen_id, kind in wanted:
            if b.kind == "video" and not gen_id:
                problems.append(f"block {n} is a video and names none (`media`)")
                continue
            if not gen_id:
                continue
            gen = _gen(gen_id)
            if gen is None or gen.status != "done" or not gen.images:
                problems.append(f"block {n}: `{field}` names '{gen_id}', which is not a finished generation")
            elif workflow_mod.kind_of(gen) != kind:
                problems.append(f"block {n}: `{field}` must be {workflow_mod.A_KIND[kind]}; '{gen_id}' is not")
    return problems


def _check_values(scene: Scene, pkg: ModelPackage) -> list[str]:
    """The scene's pace, its blocks' and its LoRAs are values the package takes."""
    problems = []
    paces = scenes.motions(pkg)
    if scene.motion is not None and scene.motion not in paces:
        problems.append(f"motion is one of {paces}" if paces else
                        f"{pkg.name} has no pace to choose: leave motion out")
    for n, b in enumerate(scene.blocks, 1):
        if b.kind == "gen" and b.motion is not None and b.motion not in paces:
            problems.append(f"block {n}: motion is one of {paces}" if paces else
                            f"block {n}: {pkg.name} has no pace to choose")
    if scene.loras:
        stacks = workflow_mod.stacks_of(pkg)
        if "loras" not in stacks:
            problems.append(f"{pkg.name} takes no LoRAs")
        else:
            try:
                entry = stacks["loras"]
                items = library.parse_stack(scene.loras, paired=isinstance(entry.insert.into, list),
                                            strength_default=entry.strength_default)
                if len(items) > workflow_mod.MAX_STACK:
                    raise ValueError(f"at most {workflow_mod.MAX_STACK}")
            except ValueError as exc:
                problems.append(f"loras: {exc}")
    return problems


_runs_cache: tuple[float, str, list[Generation]] = (0.0, "", [])


def _finished_runs() -> list[Generation]:
    """The newest finished workflow runs, read at most every few seconds: the editor
    reads the scene often, and each read estimates every block."""
    global _runs_cache
    now = time.monotonic()
    cfg = _cfg()
    if now - _runs_cache[0] < RUNS_TTL and _runs_cache[1] == str(cfg.generations_dir):
        return _runs_cache[2]
    page, _ = gen_mod.list_generations(cfg.generations_dir, limit=srv.GENERATION_LIMIT)
    runs = [g for g in (_gen(row["generation_id"]) for row in page)
            if g is not None and g.workflow and g.status == "done" and g.finished_at]
    _runs_cache = (now, str(cfg.generations_dir), runs)
    return runs


RUNS_TTL = 5.0


#: How much longer than the recipe a block takes at the natural pace, when nothing like
#: it has run yet (15/12/2026, A40, 480). For a larger size, the package's `draft` says.
PACE_FACTOR = {"natural": 3.2}


def _typical_seconds(model: str, op: str, seconds: float, size: Any = None,
                     pace: str | None = None, *, history: bool = True) -> float:
    """What a block of `op` lasting `seconds` takes to make: the median of the last
    runs here of the same workflow, size and pace, per second of video; else (or with
    `history` False, for a figure that stays put) the typical time, scaled by size and
    pace."""
    try:
        size = float(size) if size is not None else None
    except (TypeError, ValueError):
        size = None
    pkg = srv.profiled_package(model)
    size_key = pkg.timeline.size_param if pkg and pkg.timeline else None
    spec = pkg.workflows()[op].params.get("motion") if pkg and op in pkg.workflows() else None
    pace_default = str(spec.default) if spec is not None and spec.default is not None else None
    rates: list[float] = []
    for gen in _finished_runs() if history else []:
        if not (gen.model == model and gen.workflow == op):
            continue
        made_size = gen.params.get(size_key) if size_key else None
        try:
            made_size = float(made_size) if made_size is not None else None
        except (TypeError, ValueError):
            made_size = None
        # A run from before the pace could be chosen ran at the recipe's own pace.
        made_pace = gen.params.get("motion") or pace_default
        if size is not None and made_size is not None and made_size != size:
            continue
        if pace is not None and made_pace is not None and made_pace != pace:
            continue
        made = gen.params.get("seconds") or gen.params.get("add_seconds") or 5
        rates.append((gen.finished_at - gen.created_at) / max(float(made), 1.0))
        if len(rates) >= 5:
            break
    if rates:
        rates.sort()
        return rates[len(rates) // 2] * seconds
    base = TYPICAL.get(op, 180.0) * seconds / 5.0
    draft = pkg.draft if pkg else None
    if draft and draft.larger and draft.larger_times and size and size >= draft.larger:
        base *= draft.larger_times
    return base * PACE_FACTOR.get(pace or "", 1.0)


def _thumb(gen: Generation | None) -> str | None:
    """A small still of a generation: the image itself, or a video's first frame."""
    if gen is None or not gen.images:
        return None
    path = Path(gen.images[0])
    kind = workflow_mod.kind_of(gen)
    if kind != "video":
        return srv._image_url(str(path)) if kind == "image" else None
    still = path.with_name(f"{gen.id}_first.jpg")
    if not still.exists():
        try:
            png = montage.frame_image(path, path.with_name(f"{gen.id}_first.png"))
            from PIL import Image
            with Image.open(png) as img:
                img.convert("RGB").save(still, format="JPEG", quality=82)
            png.unlink(missing_ok=True)
        except (montage.MontageError, OSError) as exc:
            logger.warning("no still for %s: %s", gen.id, exc)
            return None
    return srv._image_url(str(still))


def _media_entry(gen: Generation) -> dict[str, Any]:
    kind = workflow_mod.kind_of(gen)
    entry: dict[str, Any] = {"kind": kind,
                             "url": srv._image_url(gen.images[0]), "thumb": _thumb(gen),
                             "name": (gen.prompt or gen.operation or "")[:60]}
    if kind != "image":
        entry["seconds"] = gen.duration_seconds
    if gen.width and gen.height:
        entry["size"] = [gen.width, gen.height]
    return entry


def _kinds(tl: Any) -> tuple[tuple[str, str | None], ...]:
    """The kinds of block the editor tells apart, with the operation that makes each."""
    return (("image", tl.ops.image), ("image_end", tl.ops.image_end), ("loop", tl.ops.loop),
            ("continue", tl.ops.continue_), ("text", tl.ops.text))


def _rates(pkg: ModelPackage, size: Any) -> dict[str, dict[str, float]]:
    """Seconds it takes to make one second of each kind of block, by pace ("" for an
    operation that has none), at the scene's size: what the editor's estimate uses."""
    tl = pkg.timeline
    assert tl is not None
    out: dict[str, dict[str, float]] = {}
    for kind, name in _kinds(tl):
        if not name or name not in pkg.workflows():
            continue
        spec = pkg.workflows()[name].params.get("motion")
        paces = [str(v) for v in spec.allowed or []] if spec else [""]
        out[kind] = {pace: round(_typical_seconds(pkg.name, name, 1.0, size,
                                                  pace or None), 1) for pace in paces}
    return out


def _op_pace_default(pkg: ModelPackage) -> str | None:
    tl = pkg.timeline
    for name in (tl.ops.image, tl.ops.continue_) if tl else ():
        spec = pkg.workflows()[name].params.get("motion") if name in pkg.workflows() else None
        if spec is not None and spec.default is not None:
            return str(spec.default)
    return None


def _default_pace(model: str, tl: Any) -> str | None:
    """A new scene's pace: the timeline's, when the file in use can run it."""
    pkg = srv.profiled_package(model)
    runnable = scenes.runnable_motions(pkg) if pkg is not None else []
    if tl.motion_default and runnable and tl.motion_default not in runnable:
        return runnable[0]
    return tl.motion_default


def _pace_shown(scene: Scene, pkg: ModelPackage) -> str | None:
    """The scene's pace as the editor shows it: one that cannot run with the file in use
    (natural with a checkpoint that has the speed LoRA merged in) runs at the default."""
    pace = scene.motion or _op_pace_default(pkg)
    runnable = scenes.runnable_motions(pkg)
    if pace is not None and runnable and pace not in runnable:
        return _op_pace_default(pkg) if _op_pace_default(pkg) in runnable else runnable[0]
    return pace


def _caps(pkg: ModelPackage) -> dict[str, Any]:
    tl = pkg.timeline
    assert tl is not None
    return {"model": pkg.name, "label": pkg.title or pkg.name, "max_seconds": tl.max_seconds,
            "fps": tl.fps, "end_frame": tl.end_frame, "loop": bool(tl.ops.loop),
            "continue": bool(tl.ops.continue_), "carries": tl.carries,
            "text_start": bool(tl.ops.text), "audio": tl.audio,
            # Which kinds of block take a line of speech, when one can be made here.
            "speech": {kind: bool(tl.speech and srv.can_say_lines() and name
                                  and scenes.line_param(pkg.workflows()[name]))
                       for kind, name in _kinds(tl)},
            "size_param": tl.size_param, "size_allowed": tl.size_allowed,
            "size_default": tl.size_default, "motions": scenes.runnable_motions(pkg),
            "motion_default": tl.motion_default,
            # Which kinds of block take a pace, and whether a block can end near its
            # end image rather than on it.
            "pace": {kind: bool(name and "motion" in pkg.workflows()[name].params)
                     for kind, name in _kinds(tl)},
            "end_match": bool(tl.ops.image_end and "end" in pkg.workflows()[tl.ops.image_end].params)}


def _progress(scene: Scene, block_id: str) -> dict[str, Any] | None:
    gen = _gen(scene.running.get(block_id))
    if gen is None:
        return None
    expected = workflow_mod.expected_seconds(_cfg().generations_dir, gen) or TYPICAL.get(gen.workflow or "", 180.0)
    elapsed = time.time() - gen.created_at
    return {"elapsed": round(elapsed), "expected": round(expected),
            "percent": min(99, round(100 * elapsed / expected)) if expected else None,
            "line": srv.progress.text(gen.prompt_id)}


def _choose_image_file(scene: Scene, file: str | None) -> None:
    """The image model file of the scene's pictures, as the user picks it in the editor:
    one of its characters' own files, or "" (None) for the first one's again."""
    from arthouse import elements_server  # imports this module
    file = (file or "").strip() or None
    if file is not None:
        # The package the editor offered the files of: the scene's, or before its first
        # picture the one it would take.
        pkg = elements_server.shown_package(scene)
        choices = elements_server.scene_file(scene, pkg)["choices"] if pkg else []
        if all(c["file"] != file for c in choices):
            raise SceneError("the scene's pictures can use the image model file of one of "
                             "its characters")
    if scene.image_file != file:
        scene.image_file = file
        scenes.bump(scene, by_user=True)


def _job_alive(scene_id: str) -> bool:
    job = jobs.get(f"scene:{scene_id}")
    return job is not None and job.status == "running"


def view(scene: Scene, *, for_page: bool) -> dict[str, Any]:
    """The scene as the page and the assistant see it."""
    pkg = _pkg(scene)
    from arthouse import elements_server, scene_lines  # import this module
    pl = _plans(scene)
    drawing = set(elements_server.drawing(scene.id))
    saying = scene_lines.making(scene.id)
    everyone = elements_mod.entries(_cfg().data_dir) if for_page else []
    model_now = elements_server.scene_model(scene, everyone if for_page else None)
    blocks = []
    for n, (b, p) in enumerate(zip(scene.blocks, pl), 1):
        item: dict[str, Any] = {"n": n, **b.model_dump(exclude_defaults=False)}
        item["plan"] = {k: v for k, v in p.items() if k not in ("sig", "end_ref", "speech")}
        if b.kind == "gen":
            takes = scene.takes.get(b.id) or []
            cur = scenes.current_take(scene, b.id, p["sig"])
            item["takes"] = [{"index": k, "generation_id": t.generation_id,
                              "current": scenes.fits(scene, b.id, t, p["sig"]),
                              "chosen": cur is t, "seed": t.seed,
                              **({"made_with": t.workflow} if t.workflow and p["op"]
                                 and t.workflow != p["op"] else {}),
                              **({"url": srv._image_url(t.clip), "thumb": _thumb(_gen(t.clip_id)),
                                  # What the page reads its prompt and settings from: the
                                  # workflow's own video when the clip is all of it, else the
                                  # clip (its own length; its text is the video's).
                                  "details_id": t.clip_id if t.first_frame else t.generation_id}
                                 if for_page else {})}
                             for k, t in enumerate(takes)]
            if not cur and takes:
                # The last chosen one still shows, marked as made from older inputs.
                pick = scene.picks.get(b.id, len(takes) - 1)
                pick = pick if 0 <= pick < len(takes) else len(takes) - 1
                item["shown_take"] = pick
            elif cur:
                item["shown_take"] = takes.index(cur)
            if b.id in scene.errors:
                item["error"] = scene.errors[b.id]
            why = elements_server.stale_reasons(b, scene.elements, model_now)
            if why:
                item["keyframe_stale"] = "; ".join(text for _, _, text in why)
                if for_page:
                    item["keyframe_stale_why"] = [{"code": c, **({"name": n} if n else {})}
                                                  for c, n, _ in why]
            if for_page:
                where = _where(b, scene, everyone)
                if where:
                    item["where"] = where
            item.pop("keyframes", None)
            if for_page and b.keyframes:
                # The last pictures made for its start, oldest first: the editor shows
                # up to 4 to choose from.
                item["pictures"] = [k.generation_id for k in b.keyframes[-PICTURES_SHOWN:]]
            item.update(_line_view(scene, b, p, for_page=for_page))
            if b.id in saying:
                item["line_making"] = True
            if b.id in drawing:
                item["drawing"] = True
            failed = elements_server.picture_error(scene.id, b.id)
            if failed:
                item["picture_error"] = failed
            if b.id in scene.running:
                item["progress"] = _progress(scene, b.id)
        blocks.append(item)
    todo = scenes.to_render(scene, pl)
    cost = {b.id: _typical_seconds(scene.model, pl[i]["op"],
                                   max(b.seconds, pl[i]["min_seconds"]), scene.size,
                                   pl[i].get("pace"))
            for i, b in enumerate(scene.blocks)
            if pl[i].get("op") and pl[i]["state"] in ("none", "stale", "failed", "queued",
                                                       "running")}
    estimate = sum(v for k, v in cost.items() if k in todo)
    # What is left of a scene being generated: the queued blocks and the rest of the
    # running one.
    remaining = sum(v for k, v in cost.items() if k in scene.queue)
    for bid in scene.running:
        prog = _progress(scene, bid)
        left = cost.get(bid, 0.0) - (prog["elapsed"] if prog else 0)
        remaining += max(left, 30.0)
    out: dict[str, Any] = {
        "scene_id": scene.id, "version": scene.version, "title": scene.title,
        "model": scene.model, "style": scene.style, "size": scene.size,
        "motion": scene.motion, "loras": scene.loras,
        **({"elements": _cast_names(scene)} if scene.elements else {}),
        **({"image_model": scene.image_model} if scene.image_model else {}),
        **({"aspect": scene.aspect} if scene.aspect else {}),
        "blocks": blocks, "seconds": round(sum(p["seconds"] for p in pl), 2),
        "to_generate": [scene.blocks[i].id for i, b in enumerate(scene.blocks) if b.id in todo],
        "estimate_seconds": round(estimate),
        **({"remaining_seconds": round(remaining)} if scene.queue or scene.running else {}),
        # The pace of a block that sets none: the scene's, else its operation's own.
        "pace_default": _pace_shown(scene, pkg),
        "generating": bool(scene.queue or scene.running), "stopping": scene.stopping,
        "joining": scene.joining,
        **({"drawing": True} if drawing else {}),
        **({"saying": True} if saying else {}),
    }
    if scene.join_error:
        out["join_error"] = scene.join_error
    result = _gen(scene.result_id)
    if result and result.status == "done":
        out["result"] = {"generation_id": result.id,
                         "current": scene.result_key == scenes.result_key(scene, pl),
                         **({"url": srv._image_url(result.images[0])} if for_page else {})}
    # Improving a video is the video package's (arthouse.finishing): the scene only
    # says which video it is made from.
    source = _final_source(scene, pl)
    out.update(finishing.state(source, for_page=for_page))
    # A video still to make (blocks to generate): what it is called and what raising it
    # takes, from the plan, whatever the last video had.
    tl = pkg.timeline
    short = int(scene.size) if tl and tl.size_param == "resolution" and scene.size else None
    fresh = finishing.planned(short, float(tl.fps) if tl else 16.0, out["seconds"])
    if fresh:
        out["quality_new"] = fresh
    out["quality_wanted"] = {k: bool(scene.quality.get(k)) for k in finishing.QUALITIES}
    if scene.final_source and (source is None or source.id != scene.final_source):
        # Started from a video the scene no longer is: still shown while it is made.
        running = finishing.entry(scene.final_source)
        if running.get("finalizing"):
            out.pop("improve_seconds", None)
            out["improving"] = True
            out["improving_to"] = running.get("want") or {}
            if running.get("stopping"):
                out["improve_stopping"] = True
    if for_page:
        told = _to_tell(scene, out, pl)
        if told:
            out["tell"] = told
        out["caps"] = {**_caps(pkg), "rates": _rates(pkg, scene.size)}
        ids = {b.media for b in scene.blocks} | {b.start for b in scene.blocks} | \
              {b.end for b in scene.blocks} | \
              {k.generation_id for b in scene.blocks for k in b.keyframes[-PICTURES_SHOWN:]}
        recent = srv._recent_media("image")[:16] + srv._recent_media("video")[:12]
        media = {}
        # What the blocks use is always there, whatever made it.
        for gen_id in [*recent, *[i for i in ids if i]]:
            gen = _gen(gen_id)
            if gen and gen.status == "done" and gen.images:
                media[gen.id] = _media_entry(gen)
        out["media"] = media
        out["recent"] = [i for i in recent if i in media]
        out["element_entries"] = _cast_entries(scene)
        with_ = elements_server.picture_with(scene, everyone if for_page else None)
        if with_:
            out["picture_with"] = with_
        out["page_epoch"] = scene.page_epoch
    return out


def _line_view(scene: Scene, b: scenes.Block, p: dict[str, Any], *, for_page: bool
               ) -> dict[str, Any]:
    """The audio of what the block says now (`line`), and why it could not be made
    (again: the one it had stays)."""
    from arthouse import scene_lines  # imports this module
    speech = p.get("speech")
    if not speech or b.speech is None:
        return {}
    failed = scene_lines.error(scene.id, b.id, speech["key"])
    out: dict[str, Any] = {"line_error": failed} if failed else {}
    line = speech["line"]
    if line is None:
        return out
    told: dict[str, Any] = {"generation_id": line.generation_id, "seconds": line.seconds}
    gen = _gen(line.generation_id) if for_page else None
    if gen is not None and gen.images:
        told.update(b.speech.model_dump(), needs=speech.get("needs", 0),
                    url=srv._image_url(gen.images[0]))
    return {**out, "line": told}


def _to_tell(scene: Scene, out: dict[str, Any] | None = None,
             pl: list[dict[str, Any]] | None = None) -> str | None:
    """The finished video the live editor is to tell the chat about: the one a run
    started since the last telling made (the improved video, else the scene's video,
    also when its improvement failed), once nothing runs. None while something runs,
    after a stop or a failed join, or when it was told already. `out`: the scene's view,
    when there is one (else what it takes is read here)."""
    if not scene.tell_armed or scene.stopping or scene.join_error:
        return None
    if scene.queue or scene.running or scene.joining:
        return None
    from arthouse import elements_server  # imports this module
    if elements_server.drawing(scene.id):
        return None
    source = _final_source(scene, pl)
    now = out if out is not None else finishing.state(source)
    if now.get("improving") or (scene.final_source and
                                finishing.entry(scene.final_source).get("finalizing")):
        return None
    improved = now.get("improved") or {}
    if improved.get("generation_id"):
        current = improved["generation_id"]
    else:
        current = source.id if source is not None else None
    return current if current and current != scene.told else None


#: How many of a block's start pictures the editor shows to choose from.
PICTURES_SHOWN = 4


#: The most elements the editor lists (the scene's first, then the rest).
CAST_SHOWN = 40


def _where(b: scenes.Block, scene: Scene, everyone: list[elements_mod.Entry]
           ) -> dict[str, Any] | None:
    """The block's place as its picture takes it, for the editor's "Where" row: the
    first place in `who`, else the first its text names; how it goes in (`words`: free
    framing), whether only the text names it, and why the last picture took it by its
    words when the user did not choose so (`place_words`)."""
    from arthouse import elements_server  # imports this module
    text = scenes.picture_text(b) or b.prompt
    try:
        wanted, _, _ = elements_server.who_in(text, b, everyone, scene.elements)
    except elements_mod.ElementError:
        return None
    place = next(((e, v) for e, v in wanted if e.kind == "place"), None)
    if place is None:
        return None
    entry, variant = place
    out: dict[str, Any] = {"id": entry.id, "variant": variant,
                           "words": entry.id in elements_server.by_words(b),
                           "from_text": all(w.id != entry.id for w in b.who)}
    kf = next((k for k in reversed(b.keyframes) if k.generation_id == b.start), None)
    if kf is not None and kf.place_words:
        out["place_words"] = kf.place_words
    return out


def _cast_entries(scene: Scene) -> list[dict[str, Any]]:
    """The elements as the editor shows them: the scene's (`in_scene`), then the rest,
    which the user can put in a block too (it then joins the scene); who can be put in a
    block, with their looks. Read only: the elements are made and changed in the chat
    and on the Elements page."""
    data_dir = _cfg().data_dir
    everyone = {e.id: e for e in elements_mod.entries(data_dir)}
    order = [i for i in scene.elements if i in everyone]
    order += [i for i in everyone if i not in scene.elements]
    out = []
    for entry_id in order[:CAST_SHOWN]:
        entry = everyone[entry_id]
        looks = [{"id": key, "name": var.name or key.replace("-", " ").capitalize(),
                  "image": _cast_picture(entry, key)}
                 for key, var in entry.variants.items()]
        out.append({"id": entry.id, "name": entry.name, "kind": entry.kind,
                    "in_scene": entry.id in scene.elements,
                    "image": _cast_picture(entry, None), "looks": looks,
                    "voice": elements_mod.voice_mark(entry) is not None,
                    "blocks": [n for n, b in enumerate(scene.blocks, 1)
                               if any(w.id == entry.id for w in b.who)]})
    return out


def _cast_picture(entry: elements_mod.Entry, variant: str | None) -> dict[str, str] | None:
    """The url and thumb of the entry's picture (or its look's own), from the
    generation it was copied from: the editor loads media as it loads the blocks'."""
    if variant is not None and not entry.variants[variant].pictures:
        return None
    pic = elements_mod.anchor(entry, variant)
    gen = _gen(pic.from_generation) if pic is not None and pic.from_generation else None
    if gen is None or gen.status != "done" or not gen.images:
        return None
    media = _media_entry(gen)
    return {"url": media.get("url") or "", "thumb": media.get("thumb") or media.get("url") or ""}


def _for_agent(scene: Scene) -> dict[str, Any]:
    """The view for the assistant, with what the user changed since it last looked."""
    out = view(scene, for_page=False)
    if "quality" in out:
        # The video is made: what a plan of it would be called (480p) is not its size.
        out.pop("quality_new", None)
    for item in out["blocks"]:
        if item["kind"] == "video":
            for key in ("start", "end", "prompt", "seconds", "seed", "motion", "end_match"):
                item.pop(key, None)
        else:
            for key in ("media", "cut_in", "cut_out"):
                item.pop(key, None)
        # The scene's LoRAs are told once, not in every block's plan.
        item.get("plan", {}).get("params", {}).pop("loras", None)
    if scene.user_version > scene.agent_seen:
        out["changed_by_user"] = ("The user changed the scene in the editor since you last "
                                  "read it: go by the blocks here.")
    return out


def _cast_names(scene: Scene) -> list[str]:
    """The scene's elements as the text names it (@Name), skipping entries gone."""
    names = []
    for entry_id in scene.elements:
        try:
            names.append(elements_mod.mention(elements_mod.load(_cfg().data_dir, entry_id)))
        except elements_mod.ElementError:
            continue
    return names


def _editor_offered(ctx: Context | None) -> bool:
    """Whether the scene editor is sent to this chat: the client says it shows pages and
    arthouse has a public address the page loads media from."""
    return srv._offers_pages(ctx) and srv._has_public_url()


def _editor_shown(ctx: Context | None) -> bool:
    """Whether the scene editor works on the user's screen: it is sent, and one of
    arthouse's pages ran in this chat. Only then may the chat leave a step to it."""
    return _editor_offered(ctx) and srv._page_seen(ctx, srv.TIMELINE)


#: For a chat that says it shows pages before one is seen running there.
_EDITOR_MAYBE = (" If the person says no editor appeared, describe the blocks to them in "
                 "words and call render_scene when they agree.")


def _told(payload: dict[str, Any], *, error: bool = False, page: bool = False,
          epoch: int | None = None) -> CallToolResult:
    text = json.dumps(payload, ensure_ascii=False, indent=1)
    meta = {"arthouse/scene": {"scene_id": payload.get("scene_id"),
                               "resource": SCENE_URI.format(scene_id=payload.get("scene_id"))}} \
        if page and payload.get("scene_id") else None
    return CallToolResult(is_error=error, content=[TextContent(type="text", text=text)],
                          structured_content={"scene_id": payload.get("scene_id"),
                                              **({"page_epoch": epoch} if epoch else {})}
                          if page else None,
                          meta=meta)


def _seen(scene: Scene) -> None:
    scene.agent_seen = scene.version


# --- the page and the scene as resources ---------------------------------------------------

@mcp.resource(PAGE_URI, name="timeline", title="Scene editor",
              description="A page where the user puts videos, images and prompts on a "
                          "track and generates them as one scene.",
              mime_type=mcp_media.RESOURCE_MIME)
def timeline_page() -> str:
    from arthouse import i18n
    page = i18n.page("timeline.html", "timeline")
    # The details panel of the media page (prompt, settings), the same one the gallery shows.
    if page.count(DETAILS_SCRIPT) != 1:
        raise RuntimeError("timeline.html has no single place for the details panel")
    return page.replace(DETAILS_SCRIPT, mcp_media.details_script())


#: Where timeline.html takes the details panel's script.
DETAILS_SCRIPT = "<!-- mcp-media details panel -->"


#: When an editor last read each scene (in memory): one read lately is an editor that
#: watches it, and tells the chat when its video is done.
_read_at: dict[str, float] = {}
#: How long without a read before no editor counts as watching (it reads every 15 s;
#: a browser may slow a hidden tab to a read a minute).
WATCHED_SECONDS = 120.0


def improving(source_id: str) -> tuple[str, bool] | None:
    """An improvement of `source_id` started outside the editor (by the chat): the scene
    whose video it is takes it as its own (the editor shows it, and tells when it is
    done). Returns (scene id, whether an editor watches that scene now), or None when
    the video is no scene's."""
    cfg = _cfg()
    with scenes.lock():
        for scene in scenes.recent(cfg.data_dir, limit=SCENES_LOOKED_AT):
            source = _final_source(scene)
            if source is None or source.id != source_id:
                continue
            scene.final_source = source_id
            scene.tell_armed = True
            scenes.save(cfg.data_dir, scene)
            seen = _read_at.get(scene.id)
            return scene.id, seen is not None and time.monotonic() - seen < WATCHED_SECONDS
    return None


def stopped(source_id: str) -> None:
    """The improvement of `source_id` was stopped outside the editor: its scene has
    nothing new to tell of."""
    cfg = _cfg()
    with scenes.lock():
        for scene in scenes.recent(cfg.data_dir, limit=SCENES_LOOKED_AT):
            if scene.final_source == source_id and scene.tell_armed:
                scene.tell_armed = False
                scenes.save(cfg.data_dir, scene)


#: How many of the scenes changed last are looked at for a video's scene.
SCENES_LOOKED_AT = 10


@mcp.resource(SCENE_URI, name="scene", title="Scene", mime_type="application/json",
              description="For the scene editor page, not for the assistant: a scene as it is now.")
def scene_resource(scene_id: str, ctx: Context | None = None) -> str:
    srv.page_ran(ctx, srv.TIMELINE)
    cfg = _cfg()
    try:
        scene = scenes.load(cfg.data_dir, scene_id)
        _read_at[scene.id] = time.monotonic()
        _resume_if_lost(scene)
        return json.dumps(view(scene, for_page=True), ensure_ascii=False)
    except SceneError as exc:
        return json.dumps({"error": str(exc)})


@mcp.resource(UPLOAD_URI, name="scene-upload", title="Scene upload", mime_type="application/json",
              description="For the scene editor page, not for the assistant: where to send a "
                          "picture or video the user drops.")
def scene_upload(scene_id: str, ctx: Context | None = None) -> str:
    srv.page_ran(ctx, srv.TIMELINE)
    cfg = _cfg()
    try:
        scenes.safe_id(scene_id)
    except SceneError as exc:
        return json.dumps({"error": str(exc)})
    if not srv._has_public_url():
        return json.dumps({"error": "this arthouse has no public address to send files to"})
    name = f"{scene_id}--{secrets.token_hex(4)}.bin"
    return json.dumps({"url": f"{cfg.public_url}{images.PREFIX}{name}?key={srv.uploads.open(name)}"})


#: ISO files that are pictures, not videos (HEIC, AVIF).
_STILL_BRANDS = {b"heic", b"heix", b"mif1", b"msf1", b"avif", b"avis"}
#: The longer side of a video the user drops is brought down to this, in pixels.
VIDEO_UPLOAD_LONGEST = 1280


def take_upload(name: str, data: bytes) -> dict[str, Any]:
    """Keep a picture or a video the user dropped on the editor, as a finished generation."""
    cfg = _cfg()
    if (data[4:8] == b"ftyp" and data[8:12] not in _STILL_BRANDS) or data[:4] == b"\x1a\x45\xdf\xa3":
        gen_id = gen_mod.new_generation_id()
        cfg.images_dir.mkdir(parents=True, exist_ok=True)
        path = cfg.images_dir / f"{gen_id}.mp4"
        tmp = path.with_suffix(".in")
        tmp.write_bytes(data)
        try:
            _, _, fps, frames = montage.info(tmp)
            if not fps or frames / fps > VIDEO_UPLOAD_SECONDS:
                raise images.UploadRefused(f"a video up to {VIDEO_UPLOAD_SECONDS} seconds")
            # One codec the workflows read, and no larger than a workflow makes.
            montage.cut(tmp, path, longest=VIDEO_UPLOAD_LONGEST)
            info, sheet = video.read(path)
            made = videotag.parse(videotag.read(tmp))
        except (montage.MontageError, video.VideoError) as exc:
            path.unlink(missing_ok=True)
            raise images.UploadRefused(str(exc)) from exc
        finally:
            tmp.unlink(missing_ok=True)
        sheet_file = cfg.images_dir / f"{gen_id}_sheet.jpg"
        sheet_file.write_bytes(sheet)
        gen = Generation(id=gen_id, model="", operation=srv.IMPORT, status="done", prompt_id="",
                         prompt="", seed=0, size=f"{info.width}x{info.height}", width=info.width,
                         height=info.height, images=[str(path)], fps=info.fps,
                         duration_seconds=info.duration_seconds, sheet=str(sheet_file),
                         made_with=made)
        srv.tag_video(gen)
        gen_mod.save_generation(cfg.generations_dir, gen)
    else:
        if len(data) > imports.MAX_BYTES:
            raise images.UploadRefused(f"a picture up to {imports.MAX_BYTES // 2**20} MB")
        try:
            gen = srv._save_import(cfg, "", imports.prepared(data, srv.IMPORT_AREA),
                                   gen_mod.new_generation_id())
        except (imports.ImportFailed, OSError) as exc:
            raise images.UploadRefused(str(exc)) from exc
    srv.uploads.close(name)
    return {"generation_id": gen.id, "media": _media_entry(gen)}


# --- tools -----------------------------------------------------------------------------

_BLOCKS_HELP = (
    "Each block is {id, kind: 'gen', prompt (in English), seconds, start?, end?, joined?, motion?, "
    "end_match?, seed?, start_plan?, who?, picture?, speech?} (a clip to generate: `start`/`end` are "
    "generation_ids of images, never an element's portrait; `who` lists the element names in its start "
    "picture (\"Mira\", \"Mira:winter\"; a place given as {\"id\": \"Corner Cafe\", "
    "\"words\": true} goes by its words, not its picture's view: for a close-up or another "
    "angle) and `picture: 'elements'` makes that picture from the "
    "block's prompt (or `start_plan`, what the picture shows in English, with the elements as @Name) and "
    "them, in place of `start` (scene_keyframe or the editor makes it); "
    "`motion` sets this block's pace when not the scene's; `end_match` 'similar' lets it "
    "end near its end image rather than on it; `seed` keeps it from changing when made "
    "again; `speech` {who, text} is one line someone in the block says, in their own voice "
    "(\"Mira\", who has a voice in the elements; only the words, in their language, never "
    "in `prompt` too): the clip is made around it, one speaker a block) "
    "or {id, kind: 'video', media, cut_in?, cut_out?, joined?} (a finished video, "
    "cut in seconds). `joined` (true for a new block) joins a block to the one before in one "
    "continuous shot; false is a cut. `id` may be left out for a new block (one is "
    "given), and `kind` too: 'video' when the block has `media`, else 'gen'. A field "
    "you leave out of a block you keep stays as it was; null clears it.")


_PLAN_SCENE_DOC = """Lay out a scene of several clips as blocks on a track, and open the scene editor in
the chat, where the user can reorder, cut, retime, swap images and generate. Use it
for a video longer than one clip, or when the user wants to edit a sequence. Within one
shot, let a block continue the one before rather than give it an image, unless it must
arrive somewhere precise.

One continuous shot, the usual case: give `seconds`, `beats` and either `start` (an
image the user has or you made, not an element's portrait) or `elements` (who of the elements
is in it: the first picture is made from them and the first beat, or `start_plan`, and
drawn at once in the editor). The server lays out the blocks. Several shots, or videos
of the user's: give `blocks` instead.

Args:
    model: A video package with scenes, as `get_guide` names it. `package` is taken
        too.
    seconds: How long the shot is (5 when the user gave no length).
    start: The generation_id of the image the shot starts from.
    elements: The element names in the scene (`elements` list shows them), e.g. ["Mira"] or
        ["Mira:winter"]: they join the scene, and with no `start` the first picture is
        made with its characters.
    start_plan: With `elements` and no `start`: what the first picture shows, in English ("@Mira at the
        window, evening, medium shot"); else the first beat.
    aspect: The pictures' shape with `elements`: "16:9" (default), "9:16", "1:1"...
    end: An image the shot must end on, if any.
    beats: What happens, one short English sentence per moment, in order.
    blocks: The blocks in order, in place of seconds/start/end/beats. Each block as
        scene_update describes it.
    title: A short name for the scene, in the user's language.
    style: English words added to every block's prompt (look, light, camera).
    size: The package's size value (wan22: resolution 480 or 720). Omit for its default
        (480, a draft); 720 only when the user asks for it.
    motion: The pace of every block that sets none (wan22: "natural", the default, or
        "fast", about a third of the time with motion a little slow). Blocks that go
        to an end image or loop run at their own pace.
    loras: LoRAs of the video model every block is made with, as run_workflow takes
        them: [{name, strength}]. Not a LoRA of a character: that goes on the images.

No video is generated yet (start pictures from the elements are, in the editor): the
editor shows how long it will take. Generate with
render_scene when the user asks; read the scene with get_scene before changing it.
When every block is made, the scene is joined into one video by itself."""


@mcp.tool(meta={"ui": {"resourceUri": PAGE_URI}, "ui/resourceUri": PAGE_URI},
          description=_PLAN_SCENE_DOC, structured_output=False)
def plan_scene(model: str | None = None, blocks: list[dict[str, Any]] | None = None,
               title: str = "", style: str = "", size: float | None = None,
               motion: str | None = None, loras: list[dict[str, Any]] | None = None,
               package: str | None = None, seconds: float | None = None,
               start: str | None = None, end: str | None = None,
               beats: list[str] | None = None,
               elements: list[str] | str | None = None,
               start_plan: str | None = None, aspect: str | None = None,
               cast: list[str] | str | None = None,
               ctx: Context | None = None) -> CallToolResult:
    # `cast` is the old name of `elements`, kept for chats that began before the rename.
    from arthouse import elements_server  # imports this module
    cfg = _cfg()
    short_said: list[str] = []
    missing_beats: list[int] = []
    try:
        if model and package and model != package:
            raise SceneError(f"`model` and `package` name two packages ({model}, {package}): "
                             "give one")
        model = model or package or ""
        if not model:
            raise SceneError("give `model`: the video package (`get_guide` lists those "
                             "that make scenes)")
        members = elements_server.scene_cast(elements if elements is not None else cast)
        if aspect is not None and aspect not in elements_server.ASPECTS:
            raise SceneError(f"aspect is one of: {', '.join(elements_server.ASPECTS)}")
        short = any(x is not None for x in (seconds, start, end, beats, start_plan))
        if blocks is not None and short:
            raise SceneError("give `blocks`, or `seconds`/`start`/`end`/`beats` for one "
                             "shot: not both")
        pkg = srv.packages().get(model)
        if pkg is None or pkg.timeline is None:
            names = [n for n, p in srv.packages().items() if p.timeline]
            raise SceneError(f"'{model}' makes no scenes. These do: {', '.join(names) or 'none'}"
                             ". With another package, make one clip and continue it.")
        tl = pkg.timeline
        if blocks is None:
            if not short:
                raise SceneError("give `seconds`, `start` and `beats` for one shot, or "
                                 "`blocks`: the clips of the scene, in order")
            blocks, short_said, missing_beats, forced_pace = _shot_blocks(
                tl, seconds, start, end, beats, members, start_plan)
            if forced_pace and motion is None:
                motion = forced_pace
        if size is not None and tl.size_allowed and size not in tl.size_allowed:
            raise SceneError(f"size is one of {tl.size_allowed}")
        scene = Scene(id=scenes.new_id(), model=model, title=title.strip()[:120],
                      style=style.strip(), size=size if size is not None else tl.size_default,
                      motion=motion if motion is not None else _default_pace(model, tl),
                      loras=_loras(loras, pkg), aspect=aspect,
                      elements=[e.id for e, _ in members])
        _refuse_placeholders(scene, blocks)
        short_said += elements_server.fix_blocks(scene, blocks)
        said = scenes.replace_blocks(scene, scenes.blocks_from(blocks), pkg, version=None,
                                     by_user=False)
        problems = _check_media(scene) + _check_values(scene, pkg)
        if problems:
            raise SceneError("; ".join(problems))
        _seen(scene)
        if _editor_offered(ctx):
            scene.page_epoch = 1
        elements_server.join_who(scene, Scene(id=scene.id, model=model))
        with scenes.lock():
            scenes.save(cfg.data_dir, scene)
        drawn = _draw_pictures(scene) if _editor_offered(ctx) else []
        out = _for_agent(scene)
    except SceneError as exc:
        return _told({"status": "error", "error": str(exc)}, error=True)
    if drawn:
        short_said.append(f"the start picture of block(s) {', '.join(drawn)} is being drawn "
                          "from the elements; the editor shows it when ready")
    said = short_said + said
    if said:
        out["changed"] = said
    if missing_beats:
        out["missing"] = (f"Block(s) {', '.join(map(str, missing_beats))} have no action "
                          "yet: the same prompt twice would repeat or stall. Write what "
                          "happens there from the user's request (ask them only if it is "
                          "not clear) and send scene_update with every block's prompt.")
    if _editor_offered(ctx):
        out["next"] = ("The scene editor is on screen. Say so in a sentence, with how long "
                       "generating will take; the user generates there, or asks you to "
                       "(render_scene)." + ("" if _editor_shown(ctx) else _EDITOR_MAYBE))
    else:
        out["next"] = ("This chat shows no editor. Describe the blocks to the user and call "
                       "render_scene when they agree.")
    return _told(out, page=True, epoch=scene.page_epoch)


def _draw_pictures(scene: Scene) -> list[str]:
    """Ask for the start pictures the scene waits for that can be made now (their block
    has text): the editor opens drawing them. The numbers of the blocks asked."""
    from arthouse import elements_server  # imports this module
    asked = []
    for n, (b, p) in enumerate(zip(scene.blocks, _plans(scene)), 1):
        if p.get("needs_keyframe") and not p.get("needs_text"):
            elements_server.ask_picture(scene.id, b.id)
            asked.append(str(n))
    return asked


_SHOW_SCENE_DOC = """Show the scene editor again, at the end of the chat: the one shown before
goes still and says it moved down. Call it when the user was working in the editor and
the chat added to the scene meanwhile (a new element with `scene_id`, say), so they
go on below without scrolling up. Only in a chat that shows pages; to read a scene, use
get_scene."""


@mcp.tool(meta={"ui": {"resourceUri": PAGE_URI}, "ui/resourceUri": PAGE_URI},
          description=_SHOW_SCENE_DOC, structured_output=False)
def show_scene(scene_id: str, ctx: Context | None = None) -> CallToolResult:
    cfg = _cfg()
    try:
        shown = _editor_offered(ctx)
        with scenes.lock():
            scene = scenes.load(cfg.data_dir, scene_id)
            if shown:
                scene.page_epoch += 1
            _seen(scene)
            scenes.save(cfg.data_dir, scene)
            out = _for_agent(scene)
        out["next"] = ("The editor is shown again below, with the scene as it is now: say so "
                       "in a sentence." + ("" if _editor_shown(ctx) else _EDITOR_MAYBE)
                       if shown else
                       "This chat shows no editor: describe the scene in words.")
        return _told(out, page=True, epoch=scene.page_epoch if shown else None)
    except SceneError as exc:
        return _told({"status": "error", "error": str(exc)}, error=True)


#: The longest shot the short form lays out.
SHOT_MAX_SECONDS = 60


def _shot_blocks(tl: Any, seconds: Any, start: str | None, end: str | None,
                 beats: Any, members: list[Any] | None = None, start_plan: str | None = None
                 ) -> tuple[list[dict[str, Any]], list[str], list[int], str | None]:
    """The blocks of one continuous shot: (blocks, what was decided, the numbers of the
    blocks no beat reached, a pace the shot must keep). With no `start` and the scene's
    `members` (elements and looks), the first block's picture is made from the elements."""
    characters = [(e, v) for e, v in members or [] if e.kind == "character"]
    # The first place goes in too: the editor's "Where" row shows it, and its picture
    # holds the frame.
    characters += [(e, v) for e, v in members or [] if e.kind == "place"][:1]
    from_cast = not (isinstance(start, str) and start.strip()) and bool(members)
    if not from_cast and (not isinstance(start, str) or not start.strip()):
        raise SceneError("give `start`: the generation_id of the image the shot starts "
                         "from, or `elements` (the element names in it) to make that image from "
                         "the elements. (Several shots take `blocks`.)")
    if seconds is None:
        seconds = 5
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) \
            or not math.isfinite(seconds) or not 1 <= seconds <= SHOT_MAX_SECONDS:
        raise SceneError(f"seconds is a number from 1 to {SHOT_MAX_SECONDS}")
    if beats is None:
        beats = []
    if not isinstance(beats, list) or not all(isinstance(b, str) for b in beats):
        raise SceneError("beats is a list of short sentences, one per moment")
    beats = [b.strip() for b in beats if b.strip()]
    if any(b == "..." or re.fullmatch(r"<[^<>]*>", b) for b in beats):
        raise SceneError("a beat is a placeholder; write what happens")
    if end is not None and end == start and seconds > tl.max_seconds and tl.ops.loop:
        raise SceneError(f"a shot that ends on its start image is a loop: one clip of up "
                         f"to {tl.max_seconds:g} s (the package's loop workflow)")
    total = max(1, round(seconds))
    n = max(1, math.ceil(total / tl.max_seconds - 1e-9))
    # Whole seconds that add up to what was asked: 7 is 4 + 3, 11 is 4 + 4 + 3.
    lengths = [total // n + (1 if i < total % n else 0) for i in range(n)]
    said = [f"{total} s laid out as {n} joined blocks: "
            + " + ".join(str(x) for x in lengths)] if n > 1 else []
    prompts = [""] * n
    if len(beats) >= n:
        size = len(beats) / n
        for i in range(n):
            prompts[i] = "; then ".join(beats[round(i * size):round((i + 1) * size)])
    elif beats:
        spots = [0] if len(beats) == 1 else \
            [round(i * (n - 1) / (len(beats) - 1)) for i in range(len(beats))]
        for spot, beat in zip(spots, beats):
            prompts[spot] = beat
    missing = [i + 1 for i, p in enumerate(prompts) if not p]
    out = [{"id": f"b{i + 1}", "kind": "gen", "prompt": prompts[i], "seconds": lengths[i]}
           for i in range(n)]
    if from_cast:
        out[0]["picture"] = "elements"
        out[0]["who"] = [{"id": e.id, "variant": v} for e, v in characters]
        if start_plan and start_plan.strip():
            out[0]["start_plan"] = start_plan.strip()
    else:
        out[0]["start"] = start
        if start_plan and start_plan.strip():
            said.append("start_plan is for a first picture made from `elements`; with `start` "
                        "it was left out")
    pace = None
    if end is not None:
        out[-1]["end"] = end
        if n > 1 and tl.motion_default and tl.motion_default != "fast":
            # The last block goes to the end image from the clip before, at the fast pace
            # only (not yet measured otherwise): the whole shot keeps one pace.
            pace = "fast"
            said.append("the shot ends on an image after more than one block, so it runs "
                        "at the fast pace throughout (one pace in one shot)")
    return out, said, missing, pace


@mcp.tool(structured_output=False)
async def get_scene(scene_id: str, ctx: Context | None = None) -> CallToolResult:
    """Read a scene as it is now: its blocks, how each is made, which are generated, what
    is generating, and whether the user changed it in the editor. Read it before you
    change a scene or talk about it."""
    cfg = _cfg()
    try:
        with scenes.lock():
            scene = scenes.load(cfg.data_dir, scene_id)
            if _join_due(scene) and not _job_alive(f"join:{scene.id}"):
                # Made from other takes since it was joined (or never joined): join it
                # again, which takes seconds; the answer waits a little for it.
                _join_start(scene)
                scenes.save(cfg.data_dir, scene)
                joining_now = True
            else:
                joining_now = False
        if joining_now:
            job = _start_join(scene.id)
            end = time.monotonic() + JOIN_WAIT
            while job.status == "running" and time.monotonic() < end:
                await asyncio.sleep(0.2)
        with scenes.lock():
            scene = scenes.load(cfg.data_dir, scene_id)
            out = _for_agent(scene)
            _seen(scene)
            out["next"] = _next_step(scene, out, editor=_editor_shown(ctx))
            due = _to_tell(scene)
            if due and due in out["next"] and "play_video" in out["next"]:
                # The chat is told to show it here: the editor need not ask for it.
                scene.told, scene.tell_armed = due, False
            scenes.save(cfg.data_dir, scene)
        _resume_if_lost(scene)
        return _told(out)
    except SceneError as exc:
        return _told({"status": "error", "error": str(exc)}, error=True)


def larger_offer(scene: Scene) -> str:
    """What to say of making a scene again at its package's larger size ("" when there
    is none)."""
    found = srv.larger_size(srv.profiled_package(scene.model), scene.size)
    if found is None:
        return ""
    key, size, times = found
    slower = f"about {times:g} times as long, " if times else ""
    return (f" One more way to offer, once, beside those: making the whole scene again at "
            f"{key} {size:g} ({slower}{srv.REMADE}), with scene_update (`size` {size:g}) and "
            "then render_scene.")


def _next_step(scene: Scene, out: dict[str, Any], *, editor: bool = True) -> str:
    """What to do now with the scene, worked out from what it is; `editor`: whether the
    scene editor is on the user's screen."""
    blocks = out["blocks"]
    failed = [f"block {b['n']} ({b.get('error', 'failed')})" for b in blocks
              if b["kind"] == "gen" and b["plan"]["state"] == "failed"]
    if out["generating"]:
        left = len([b for b in blocks if b["plan"]["state"] in ("queued", "running")])
        return (f"Still generating: {left} block(s) to go, about "
                f"{max(1, round(out.get('remaining_seconds', 0) / 60))} min."
                + (" The editor shows the progress and, where the chat allows it, sends "
                   "a message here when the video is done (the user confirms it): then "
                   "call get_scene and do what it says." if editor else "")
                + " The blocks are joined into one video by themselves at the end. Tell "
                "the user and stop; do not call get_scene again to wait.")
    if out["joining"]:
        return ("Joining the blocks into one video, which takes seconds. Tell the user it "
                + ("shows in the editor" if editor else "is nearly ready")
                + "; read the scene again when they ask.")
    if failed:
        return ("Not all made: " + "; ".join(failed) + ". Tell the user; render_scene with "
                "those block ids tries them again.")
    if out.get("improving"):
        return ("Improving the scene's video (a larger picture or more frames a second). "
                + ("Tell the user the editor shows it and tells the chat when it is ready"
                   if editor else
                   "Tell the user it takes a few minutes")
                + "; do not call get_scene again to wait.")
    longer = (" To make it longer, add a block after the last with scene_update and "
              "generate it: never extend this video with run_workflow.")
    improved = out.get("improved")
    if improved:
        what = finishing.described(out)
        return (f"The scene's improved video is generation {improved['generation_id']}."
                f"{what} To show it, call play_video with that id (once)." + longer)
    offer = ""
    source = _final_source(scene)
    if source is not None and out.get("improve_seconds"):
        tried = (f" The last improvement failed: {out['improve_error']}."
                 if out.get("improve_error") else "")
        if not finishing.offered(source.id):
            offer = (f" This is the draft.{tried} Right after showing it, call improve_video "
                     f"with video {source.id} and no sharper or smoother: it gives the ways "
                     "to improve it (sharper, smoother or both, with their minutes), to "
                     "offer as a list.")
        else:
            offer = (f"{tried} To improve it when the user asks: improve_video with video "
                     f"{source.id}.")
    if source is not None:
        offer += larger_offer(scene)
    result = out.get("result")
    if result and result["current"]:
        return (f"The scene is one video: generation {result['generation_id']}. To show it, "
                "call play_video with that id (once)." + longer + offer)
    if out.get("join_error"):
        return (f"Joining failed: {out['join_error']}. Tell the user; scene_update with "
                "action \"join\" tries again.")
    pending = [str(b["n"]) for b in blocks
               if b["kind"] == "gen" and b["plan"]["state"] == "needs_keyframe"]
    if pending:
        from arthouse import elements_server  # imports this module
        drawing = set(elements_server.drawing(scene.id))
        if all(b["id"] in drawing for b in blocks if str(b["n"]) in pending):
            return (f"The start picture of block(s) {', '.join(pending)} is being drawn; "
                    + ("the editor shows it when ready. " if editor else "")
                    + "Tell the user and stop; do not call get_scene again to wait.")
        if (elements_server.picture_with(scene) or {}).get("none"):
            return (f"Block(s) {', '.join(pending)} wait for their start picture, and no "
                    "image model is installed here to make it: the user chooses an image "
                    "of theirs" + (" in the editor (Start)" if editor else
                                   " (import_image, then scene_update with it as start)")
                    + ", or installs an image package (install_package, once they agree "
                    "to the download).")
        if editor:
            return (f"Block(s) {', '.join(pending)} wait for their start picture: the user "
                    "makes it in the editor (Generate image), or asks you to "
                    "(scene_keyframe(scene_id)).")
        return (f"Block(s) {', '.join(pending)} wait for their start picture: make them "
                "with scene_keyframe(scene_id) before generating the video.")
    invalid = [f"block {b['n']} ({b['plan'].get('problem', 'cannot be made')})"
               for b in blocks if b["kind"] == "gen" and b["plan"]["state"] == "invalid"]
    if invalid:
        return "Cannot be made as it is: " + "; ".join(invalid) + ". Fix it with scene_update."
    made = [b for b in blocks if b["kind"] == "gen" and b["plan"]["state"] == "ready"]
    if len(blocks) == 1 and made:
        shown = made[0]["takes"][made[0].get("shown_take", -1)]["generation_id"]
        take = next((t for t in scene.takes.get(made[0]["id"], [])
                     if t.generation_id == shown), None)
        return (f"The scene is one clip: generation {take.clip_id if take else shown}. To "
                "show it, call play_video with that id (once)." + longer + offer)
    if out["to_generate"]:
        return (f"{len(out['to_generate'])} block(s) not generated yet, about "
                f"{max(1, round(out['estimate_seconds'] / 60))} min. "
                + ("The user generates in the editor, or asks you to (render_scene)."
                   if editor else "Generate them with render_scene when the user agrees."))
    return "Nothing to do: the scene is as the user left it."


_SCENE_UPDATE_DOC = """Change a scene, or act on it. Call get_scene first: the user may have
changed it in the editor.

Args:
    scene_id: The scene.
    version: The version you read (get_scene); refused if the scene changed since.
    blocks: All the blocks, in order, in place of the scene's. """ + _BLOCKS_HELP + """
        A block keeps its generated clips by its id: give every block you keep the id
        get_scene shows for it. Only a new block may leave `id` out.
    title, style, size, motion, loras: As in plan_scene.
    action: "choose" (use take number `take` of block `block`), "stop" (stop
        generating, the block now running too) or "join" (join the generated
        blocks into one video, in the background: get_scene gives `result`)."""


@mcp.tool(description=_SCENE_UPDATE_DOC, structured_output=False)
async def scene_update(scene_id: str, version: int | None = None,
                 blocks: list[dict[str, Any]] | None = None, title: str | None = None,
                 style: str | None = None, size: float | None = None,
                 motion: str | None = None, loras: list[dict[str, Any]] | None = None,
                 action: str | None = None, block: str | None = None,
                 take: int | None = None) -> CallToolResult:
    cfg = _cfg()
    cancel: list[Generation] = []
    try:
        with scenes.lock():
            scene = scenes.load(cfg.data_dir, scene_id)
            pkg = _pkg(scene)
            by_user = False
            user_changed = scene.user_version > scene.agent_seen
            had_takes = any(scene.takes.values())
            if size is not None and size != scene.size and (scene.queue or scene.running):
                # The blocks still to make continue the ones made at the size it has.
                raise SceneError("the scene is generating: its size changes once it is done, "
                                 "or stopped (action \"stop\")")
            _refuse_placeholders(scene, blocks)
            from arthouse import elements_server  # imports this module
            fixed = elements_server.fix_blocks(scene, blocks)
            said = fixed + _apply(scene, pkg, version, blocks, title, style, size, by_user,
                                  motion=motion, loras=loras)
            fresh = [b for b in blocks or [] if isinstance(b, dict) and b.get("id") is None]
            if fresh and had_takes:
                said.append(f"{len(fresh)} block(s) came with no id and got a new one: if "
                            "they were blocks of the scene, their clips are no longer used. "
                            "Send them again with the ids from get_scene to keep them.")
            if action == "choose":
                takes = scene.takes.get(block or "") or []
                if take is None or not 0 <= take < len(takes):
                    raise SceneError("give `block` and the number of one of its `take`s")
                if not _is_current(scene, block or "", takes[take]):
                    raise SceneError("that take was made before the block changed; only "
                                     "takes marked current can be chosen")
                scene.picks[block] = take  # type: ignore[index]
                scenes.bump(scene, by_user=by_user)
            elif action == "stop":
                cancel = _stop(scene)
            elif action == "join":
                _join_start(scene)
            elif action:
                raise SceneError("action is one of: choose, stop, join")
            _seen(scene)
            scenes.save(cfg.data_dir, scene)
        await _after(scene, cancel)
        out = _for_agent(scene)
        if user_changed:
            out["changed_by_user"] = ("The user had changed the scene in the editor before "
                                      "this call: check the blocks here.")
        if said:
            out["changed"] = said
        return _told(out)
    except SceneError as exc:
        return _told({"status": "error", "error": str(exc)}, error=True)


@mcp.tool(meta={"ui": {"visibility": ["app"]}}, structured_output=False)
async def scene_edit(scene_id: str, version: int | None = None,
               blocks: list[dict[str, Any]] | None = None, title: str | None = None,
               style: str | None = None, size: float | None = None,
               action: str | None = None, block: str | None = None, take: int | None = None,
               render: list[str] | None = None,
               picks: dict[str, int] | None = None,
               quality: dict[str, bool] | None = None,
               motion: str | None = None, image_file: str | None = None,
               again: bool = False,
               ctx: Context | None = None) -> CallToolResult:
    """For the scene editor page, not for the assistant: save what the user changed and
    act on it in one call (`render` lists the blocks to generate, again with a new seed;
    [] for all that need it; `picks` are the versions the user chose per block;
    `quality` the scene video's chosen quality, which action "improve" makes; action
    "picture" draws `block`'s start picture from its text and who is in it, again with a
    new seed when it has one; `motion` the scene's pace, for every block that sets none;
    action "image_file" makes `image_file`, the own file of one of its characters, the
    file of the scene's pictures, and "" goes back to its first character's; action
    "line" makes the audio of what `block` says, `again` when it has one)."""
    srv.page_ran(ctx, srv.TIMELINE)
    from arthouse import elements_server, scene_lines  # import this module
    cfg = _cfg()
    cancel: list[Generation] = []
    picture: str | None = None
    line: str | None = None
    if action == "tell":
        # "The video is done" goes to the chat from one editor only, once per video:
        # the one `view` names as still to tell (kept with the scene, so a restart or an
        # editor opened after the run ended still tells, and only once).
        try:
            with scenes.lock():
                now = scenes.load(cfg.data_dir, scene_id)
                due = _to_tell(now)
                first = bool(block) and block == due
                if first:
                    now.told = due
                    now.tell_armed = False
                    scenes.save(cfg.data_dir, now)
        except SceneError:
            first = False
        return _told({"tell": first})
    if action == "improve" or (render is None and isinstance(quality, dict)):
        # A quality this ComfyUI cannot make yet is said when it is chosen or applied,
        # not after: choosing it saves nothing then.
        try:
            with scenes.lock():
                now = scenes.load(cfg.data_dir, scene_id)
            asked = quality if isinstance(quality, dict) else now.quality
            q = {k: bool(asked.get(k)) for k in finishing.QUALITIES}
            source = _final_source(now)
            short = None
            if source is not None or action != "improve":
                look = finishing.scene_look(now)
                want = finishing.wanted(source, **q, look=look) if source is not None \
                    else {**q, "look": look}
                short = await finishing.lacking(source, want)
        except SceneError as exc:
            return _told({"status": "error", "error": str(exc)}, error=True)
        except Exception:  # ComfyUI could not be asked: the run says what is wrong
            logger.exception("checking what improving scene %s needs", scene_id)
            short = None
        if short is not None:
            return _told({"status": "error", "error": short["error"] + (
                " Leave it off, or ask in the chat to install package video first."
                if short.get("install_package") else " Leave it off.")}, error=True)
    try:
        with scenes.lock():
            scene = scenes.load(cfg.data_dir, scene_id)
            pkg = _pkg(scene)
            _apply(scene, pkg, version, blocks, title, style, size, True, motion=motion)
            for bid, k in (picks or {}).items():
                takes = scene.takes.get(bid) or []
                if isinstance(k, int) and 0 <= k < len(takes) and scene.picks.get(bid) != k \
                        and _is_current(scene, bid, takes[k]):
                    scene.picks[bid] = k
                    scenes.bump(scene, by_user=True)
            if action == "choose":
                takes = scene.takes.get(block or "") or []
                if take is not None and 0 <= take < len(takes) \
                        and _is_current(scene, block or "", takes[take]):
                    scene.picks[block] = take  # type: ignore[index]
                    scenes.bump(scene, by_user=True)
            elif action == "stop":
                scene.improve_after = False
                if scene.queue or scene.running or scene.joining:
                    # Stop is what the footer shows: the generation, not an improvement
                    # of an earlier video still being made.
                    cancel = _stop(scene)
                else:
                    source = _final_source(scene)
                    for gen_id in {source.id if source else None, scene.final_source} - {None}:
                        finishing.stop_final(gen_id)
                    scene.tell_armed = False  # stopped: nothing new to tell of
            elif action == "join":
                scene.improve_after = False
                _join_start(scene)
            elif action == "picture":
                picture = _picture_block(scene, block)
            elif action == "line":
                line = _line_block(scene, block, again)
            elif action == "image_file":
                _choose_image_file(scene, image_file)
            if isinstance(quality, dict):
                scene.quality = {k: bool(quality.get(k)) for k in finishing.QUALITIES}
            if action == "improve":
                source = _final_source(scene) or _no_final_source()
                try:
                    finishing.start_final(source, finishing.wanted(
                        source, **scene.quality, look=finishing.scene_look(scene)))
                except finishing.FinalError as exc:
                    raise SceneError(str(exc)) from None
                scene.final_source = source.id
                scene.tell_armed = True
            if render is not None:
                _queue(scene, render, again=bool(render), pictures_first=True)
                # Only the Generate button (all that needs it): another version of one
                # block does not improve the whole scene on its own.
                scene.improve_after = not render and any(scene.quality.values())
            scenes.save(cfg.data_dir, scene)
        await _after(scene, cancel)
        if picture is not None:
            elements_server.ask_picture(scene.id, picture)
        if line is not None:
            scene_lines.ask(scene.id, line)
        if render is not None:
            _start_job(scene.id)
        return _told(view(scene, for_page=True))
    except SceneError as exc:
        return _told({"status": "error", "error": str(exc),
                      "outdated": isinstance(exc, scenes.Outdated)}, error=True)


def _picture_block(scene: Scene, block: str | None) -> str:
    """The block whose start picture the editor asks for, if it can have one now."""
    i = next((k for k, b in enumerate(scene.blocks) if b.id == block), None)
    if i is None or scene.blocks[i].kind != "gen":
        raise SceneError("no such block to draw a picture for")
    b = scene.blocks[i]
    if not scenes.wants_picture(b):
        raise SceneError(f"block {i + 1} does not start on a picture made from its text")
    if i > 0 and b.joined:
        raise SceneError(f"block {i + 1} continues the block before")
    if not scenes.picture_text(b):
        raise SceneError(f"block {i + 1}: write what happens first")
    return b.id


def _line_block(scene: Scene, block: str | None, again: bool) -> str | None:
    """The block whose line the editor asks for, if it is still to be made (or `again`)."""
    found = next(((b, p) for b, p in zip(scene.blocks, _plans(scene)) if b.id == block), None)
    if found is None or found[0].speech is None:
        raise SceneError("that block says nothing")
    speech = found[1].get("speech")
    if speech is None:
        raise SceneError(found[1].get("problem") or "that block says nothing")
    return None if speech["line"] is not None and not again else found[0].id


def _final_source(scene: Scene, pl: list[dict[str, Any]] | None = None) -> Generation | None:
    """The video the scene's improvement is made from: the scene joined as it is
    now, or the clip of a scene of one block."""
    if scene.queue or scene.running or scene.joining:
        return None
    try:
        pl = pl if pl is not None else _plans(scene)
    except SceneError:
        return None
    if scene.result_id and scene.result_key == scenes.result_key(scene, pl):
        gen = _gen(scene.result_id)
        if gen and gen.status == "done" and gen.images:
            return gen
    if len(scene.blocks) == 1 and scene.blocks[0].kind == "gen" and pl[0]["state"] == "ready":
        take = scenes.current_take(scene, scene.blocks[0].id, pl[0]["sig"])
        gen = _gen(take.clip_id) if take else None
        if gen and gen.status == "done" and gen.images:
            return gen
    return None


def _no_final_source() -> Generation:
    raise SceneError("generate (and join) the whole scene first: the scene's video is what "
                     "is improved")


def _improve_after(scene: Scene) -> None:
    """Once the scene is one video, improve it as chosen beside Generate. Under the scene lock; the caller saves."""
    if not scene.improve_after:
        return
    scene.improve_after = False
    source = _final_source(scene)
    if source is None:
        return  # not one video (a block failed): a later join is a new press
    # What cannot be made is left out; the rest is made.
    look = finishing.scene_look(scene)
    asked = {k: v for k, v in scene.quality.items()
             if v and finishing.problem(source, finishing.wanted(source, **{k: True},
                                                                  look=look)) is None}
    if not asked:
        why = next((finishing.problem(source, finishing.wanted(source, **{k: True}, look=look))
                    for k, v in scene.quality.items() if v), None)
        if why and why != "it is so already":
            finishing._update(source.id, error=f"not improved: {why}")
        return
    want = finishing.wanted(source, **asked, look=look)
    try:
        finishing.start_final(source, want)
        scene.final_source = source.id
        scene.tell_armed = True
    except finishing.FinalError as exc:
        logger.warning("scene %s not improved: %s", scene.id, exc)


def _wanted(scene: Scene, ids: list[str], *, pictures: bool = False) -> list[scenes.Block]:
    """The blocks a render of `ids` (all that need it, for none) would make."""
    pl = _plans(scene)
    wanted = set(ids) if ids else set(scenes.to_render(scene, pl, pictures=pictures))
    return [b for b in scene.blocks if b.kind == "gen" and b.id in wanted
            and b.id not in scene.running and b.id not in scene.queue]


def _unsaid(p: dict[str, Any]) -> bool:
    """Whether a block's line is still to be made, before its clip."""
    return bool(p.get("speech")) and p["speech"]["line"] is None


def _cannot_say(info: dict[str, Any]) -> dict[str, Any] | None:
    """What to answer when this ComfyUI cannot say a line in a character's voice."""
    from arthouse import elements_server  # imports this module
    voice = srv.packages().get(elements_server.VOICES)
    if voice is not None and not workflow_mod.missing(voice, elements_server.VOICE_SPEAK, info):
        return None
    return {"status": "error",
            "error": "a block has a line to say, and this ComfyUI cannot say it yet: it lacks "
                     "package voice. Nothing was queued; do not tell the user it started.",
            **({"install_package": voice.name, "next": srv._package_remedy(voice)}
               if voice is not None else {})}


async def _cannot_run(scene_id: str, ids: list[str]) -> dict[str, Any] | None:
    """What to answer, before anything is queued, when this ComfyUI cannot run a
    workflow the blocks to generate need (with the file `use_file` chose); None when it
    can, or when ComfyUI cannot be asked (the run then says why, block by block)."""
    cfg = _cfg()
    with scenes.lock():
        scene = scenes.load(cfg.data_dir, scene_id)
        pkg = _pkg(scene)
        pl = {b.id: p for b, p in zip(scene.blocks, _plans(scene))}
        # A block waiting for its picture or with a problem is refused by _queue, with
        # its own reason.
        sound = [pl[b.id] for b in _wanted(scene, ids) if not pl[b.id].get("problem")]
        ops = {p["op"] for p in sound if p.get("op") and not p.get("needs_keyframe")}
        says = {p["op"] for p in sound if p.get("speech")}
        unsaid = any(_unsaid(p) for p in sound)
    if not ops and not unsaid:
        return None
    try:
        info = await srv._object_info()
    except ComfyError:
        return None
    tl = pkg.timeline
    fallback = tl.ops.continue_fallback if tl else None

    if unsaid:
        short = _cannot_say(info)
        if short is not None:
            return short

    def lacks(op: str) -> dict[str, list[Any]]:
        try:
            return workflow_mod.missing(pkg, op, info) if op in pkg.workflows() else {}
        except Exception:  # noqa: BLE001  (a check: the run says why, if it fails)
            logger.exception("checking what %s.%s lacks", pkg.name, op)
            return {}

    short: dict[str, dict[str, list[Any]]] = {}
    for op in sorted(ops):
        missing = lacks(op)
        if missing and tl and op == tl.ops.continue_ and fallback and op not in says \
                and fallback in pkg.workflows() and not lacks(fallback):
            continue  # the plainer continuation runs instead
        if missing:
            short[op] = missing
    if not short:
        return None
    out: dict[str, Any] = {
        "status": "error",
        "error": (f"this ComfyUI cannot run {', '.join(short)} of package {pkg.name} yet: "
                  "it lacks what it needs. Nothing was queued; do not tell the user it "
                  "started."),
    }
    if any(srv._lacks_package_files(pkg, missing) for missing in short.values()):
        out["install_package"] = pkg.name
        out["next"] = srv._package_remedy(pkg)
    else:
        out["next"] = "`check_environment` says what is missing; tell the user."
    return out


@mcp.tool(structured_output=False)
async def render_scene(scene_id: str, blocks: list[str] | None = None,
                       ctx: Context | None = None) -> CallToolResult:
    """Generate a scene's blocks that have no video yet or changed since (or only the
    block ids in `blocks`, made again with a new seed if they have one). Returns at once;
    the editor shows the progress, and get_scene tells you. Generating goes block by
    block, in order."""
    cfg = _cfg()
    try:
        short = await _cannot_run(scene_id, blocks or [])
        if short is not None:
            return _told(short, error=True)
        with scenes.lock():
            scene = scenes.load(cfg.data_dir, scene_id)
            _queue(scene, blocks or [], again=bool(blocks))
            out = _for_agent(scene)
            out["remaining_seconds"] = out.get("remaining_seconds", out["estimate_seconds"])
            _seen(scene)
            scenes.save(cfg.data_dir, scene)
        _start_job(scene.id)
        out["next"] = ("Generating has started. Tell the user how long it takes "
                       "(remaining_seconds)"
                       + ("; the editor shows the progress" if _editor_shown(ctx) else "")
                       + ". The blocks are joined into one video by themselves at the end. "
                       "Do not wait for it: when the user comes back, get_scene says what "
                       "to show.")
        return _told(out)
    except SceneError as exc:
        return _told({"status": "error", "error": str(exc)}, error=True)


def _refuse_placeholders(scene: Scene, blocks: Any) -> None:
    """A prompt the assistant left as a placeholder ("...", "<what happens>"), in a
    block it adds or changes. What the user typed in the editor is theirs."""
    if not isinstance(blocks, list):
        return
    old = {b.id: b.prompt for b in scene.blocks}
    for n, item in enumerate(blocks, 1):
        if not isinstance(item, dict) or not isinstance(item.get("prompt"), str):
            continue
        text = item["prompt"].strip()
        bid = item.get("id")
        if isinstance(bid, str) and old.get(bid) == item["prompt"]:
            continue
        if text == "..." or re.fullmatch(r"<[^<>]*>", text):
            raise SceneError(f"block {n}: the prompt is a placeholder; write what happens")


def _loras(value: Any, pkg: ModelPackage | None = None) -> list[dict[str, Any]]:
    """The LoRAs as run_workflow reads them, so the same LoRAs always sign the same."""
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(x, dict) for x in value):
        raise SceneError("loras is a list of {name, strength}")
    entry = workflow_mod.stacks_of(pkg).get("loras") if pkg is not None else None
    if entry is None:
        return [dict(x) for x in value]
    try:
        return library.parse_stack(value, paired=isinstance(entry.insert.into, list),
                                   strength_default=entry.strength_default)
    except ValueError as exc:
        raise SceneError(f"loras: {exc}") from None


def _apply(scene: Scene, pkg: ModelPackage, version: int | None, blocks: Any, title: Any,
           style: Any, size: Any, by_user: bool, *, motion: Any = None,
           loras: Any = None) -> list[str]:
    said: list[str] = []
    if blocks is not None:
        old = scene.model_copy(deep=True)
        said = scenes.replace_blocks(scene, scenes.blocks_from(scenes.merged(scene, blocks)),
                                     pkg, version=version, by_user=by_user)
        from arthouse import elements_server  # imports this module
        elements_server.join_who(scene, old)
        problems = _check_media(scene) + _check_values(scene, pkg)
        if problems:
            scene.blocks = old.blocks
            raise SceneError("; ".join(problems))
    elif version is not None and version != scene.version and by_user:
        raise scenes.Outdated(f"the scene changed (version {scene.version}, not {version})")
    changed = False
    if motion is not None or loras is not None:
        before = (scene.motion, scene.loras)
        if motion is not None:
            scene.motion = str(motion)
        if loras is not None:
            scene.loras = _loras(loras, pkg)
        problems = _check_values(scene, pkg)
        if problems:
            scene.motion, scene.loras = before
            raise SceneError("; ".join(problems))
        changed = changed or (scene.motion, scene.loras) != before
    if title is not None:
        scene.title, changed = str(title).strip()[:120], True
    if style is not None:
        scene.style, changed = str(style).strip()[:scenes.PROMPT_MAX], True
    if size is not None:
        tl = pkg.timeline
        if tl and tl.size_allowed and size not in tl.size_allowed:
            raise SceneError(f"size is one of {tl.size_allowed}")
        scene.size, changed = size, True
    if changed:
        scenes.bump(scene, by_user=by_user)
    return said


def _queue(scene: Scene, ids: list[str], *, again: bool = False,
           pictures_first: bool = False) -> None:
    """Put blocks in the generation queue. `pictures_first` (the editor's Generate):
    a block whose start picture is still to make gets it first; otherwise (the chat)
    such a block is refused, so the user sees its picture before the video."""
    pl = _plans(scene)
    known = {b.id: (b, p) for b, p in zip(scene.blocks, pl)}
    for bid in ids:
        if bid not in known or known[bid][0].kind != "gen":
            raise SceneError(f"no block '{bid}' to generate")
    wanted = set(ids) if ids else set(scenes.to_render(scene, pl, pictures=pictures_first))
    if again:
        # A block asked for by name is made again even when it has a take, and with a
        # new seed: a seed it kept would make the same clip.
        scene.errors = {k: v for k, v in scene.errors.items() if k not in wanted}
        for b, p in zip(scene.blocks, pl):
            # Only where keeping it would make the same clip again: a block that failed
            # or never ran keeps the seed it was given.
            if b.id in wanted and b.seed is not None \
                    and scenes.current_take(scene, b.id, p["sig"]) is not None:
                # Not bumped: the editor sends only what it changed, so it does not
                # send the old seed back.
                b.seed = None
    # A block whose start picture is still to make gets it first (the job makes it from
    # its text); one with no text to make it from cannot.
    untold = [str(n) for n, (b, p) in enumerate(zip(scene.blocks, pl), 1)
              if p.get("needs_text") and (not ids or b.id in wanted)]
    if untold:
        raise SceneError(f"block(s) {', '.join(untold)} start on a picture made from their "
                         "text, and have none yet: write what happens in them first")
    pending = [str(n) for n, (b, p) in enumerate(zip(scene.blocks, pl), 1)
               if p.get("needs_keyframe") and (not ids or b.id in wanted)]
    if pending and not pictures_first:
        raise SceneError(f"block(s) {', '.join(pending)} wait for their start picture: "
                         "make it first (scene_keyframe) and show it")
    invalid = [f"block {n}: {p['problem']}" for n, (b, p) in enumerate(zip(scene.blocks, pl), 1)
               if b.id in wanted and p.get("problem")]
    if invalid:
        raise SceneError("; ".join(invalid))
    order = [b.id for b in scene.blocks if b.id in wanted and b.id not in scene.queue
             and b.id not in scene.running]
    for bid in order:
        scene.errors.pop(bid, None)
    scene.queue = [b.id for b in scene.blocks if b.id in set(scene.queue) | set(order)]
    if order:
        scene.stopping = False
        scene.tell_armed = True
    if again:
        _forced.update((scene.id, bid) for bid in order)


#: Blocks asked for by name: made again even when a take matches.
_forced: set[tuple[str, str]] = set()


def _is_current(scene: Scene, bid: str, take: scenes.Take) -> bool:
    """Whether a take was made from what the block is now."""
    sig = next((p["sig"] for b, p in zip(scene.blocks, _plans(scene)) if b.id == bid), None)
    return sig is not None and scenes.fits(scene, bid, take, sig)


def _stop(scene: Scene) -> list[Generation]:
    """Empty the queue and stop the block being generated; return what ComfyUI must drop."""
    scene.queue = []
    scene.tell_armed = False  # a stopped run has nothing new to tell
    if not scene.running:
        return []
    scene.stopping = True
    gens = [g for g in (_gen(gid) for gid in scene.running.values()) if g is not None]
    _cancelled.update(g.id for g in gens)
    return gens


#: Generations the user stopped: their end is not a failure.
_cancelled: set[str] = set()


async def _cancel(gens: list[Generation]) -> None:
    for gen in gens:
        try:
            await srv._client_of(gen).cancel(gen.prompt_id)
        except ComfyError as exc:
            logger.warning("could not stop %s: %s", gen.id, exc)


# --- generating ------------------------------------------------------------------------

def _start_job(scene_id: str) -> None:
    jobs.start(f"scene:{scene_id}", f"generating scene {scene_id}",
               lambda job: asyncio.run(_work(scene_id, job)))


def _resume_if_lost(scene: Scene) -> None:
    """After a restart: a scene still marked as generating gets its job back, which
    first collects what ComfyUI finished meanwhile."""
    if (scene.running or scene.queue) and not _job_alive(scene.id):
        _start_job(scene.id)
    if scene.joining and not _job_alive(f"join:{scene.id}"):
        _start_join(scene.id)


async def _work(scene_id: str, job: jobs.Job) -> None:
    from arthouse import elements_server, scene_lines  # import this module
    cfg = _cfg()
    unreachable = 0
    while True:
        with scenes.lock():
            scene = scenes.load(cfg.data_dir, scene_id)
            if scene.running:
                bid, gen_id = next(iter(scene.running.items()))
                gen, sig = _gen(gen_id), scene.running_sig.get(bid)
                if gen is None:  # its record is gone: nothing to collect
                    scene.running.pop(bid, None)
                    scene.running_sig.pop(bid, None)
                    scene.errors[bid] = "its generation was lost"
                    scenes.save(cfg.data_dir, scene)
                    continue
            elif scene.stopping or not scene.queue:
                stopped = scene.stopping
                scene.stopping = False
                scene.queue = []
                joins = not stopped and _join_due(scene, after_failure=True)
                if joins:
                    _join_start(scene)
                elif stopped:
                    scene.improve_after = False
                    scene.tell_armed = False
                else:
                    _improve_after(scene)
                    if _final_source(scene) is None:
                        scene.tell_armed = False  # a block failed: no video to tell of
                scenes.save(cfg.data_dir, scene)
                if joins:
                    _start_join(scene_id)
                break
            else:
                bid, gen, sig = scene.queue[0], None, None
        # The lines of every block waiting first: the voice model is loaded once.
        unsaid = _next_line(scene) if gen is None else None
        if unsaid is not None:
            job.step(f"line of block {unsaid}")
            failed = None
            try:
                said = await scene_lines.make(
                    scene_id, unsaid, stop=lambda: unsaid not in scenes.load(  # noqa: B023
                        cfg.data_dir, scene_id).queue)
                if said == "busy":  # asked by the editor right now
                    await asyncio.sleep(1.0)
            except Exception as exc:
                if not isinstance(exc, scene_lines.EXPECTED):
                    logger.exception("line of block %s of %s", unsaid, scene_id)
                failed = str(exc) or type(exc).__name__
            if failed:
                with scenes.lock():
                    scene = scenes.load(cfg.data_dir, scene_id)
                    scene.queue = [b for b in scene.queue if b != unsaid]
                    scene.errors[unsaid] = f"its line could not be made: {failed}"
                    scenes.save(cfg.data_dir, scene)
            continue
        if gen is None and _needs_picture(scene, bid):
            job.step(f"picture of block {bid}")
            try:
                made = await elements_server.make_picture(
                    scene_id, bid, stop=lambda: scenes.load(cfg.data_dir, scene_id).stopping)
                if made.get("status") in ("busy", "stopped", "dropped"):
                    # Drawn by the editor right now (looked at again in a moment), a stop
                    # (the loop ends the queue), or no longer needed (its clip is next).
                    if made.get("status") == "busy":
                        await asyncio.sleep(1.0)
                    continue
                failed = made.get("error") if made.get("status") == "failed" else None
            except Exception as exc:
                if not isinstance(exc, (SceneError, elements_mod.ElementError, RenderInputError,
                                        ComfyError, OSError, ValueError)):
                    logger.exception("picture of block %s of %s", bid, scene_id)
                failed = str(exc) or type(exc).__name__
            if failed:
                with scenes.lock():
                    scene = scenes.load(cfg.data_dir, scene_id)
                    scene.queue = [b for b in scene.queue if b != bid]
                    scene.errors[bid] = f"its start picture failed: {failed}"
                    scenes.save(cfg.data_dir, scene)
            continue
        if gen is None:
            job.step(f"block {bid}")
            try:
                gen, sig = await _submit(scene_id, bid)
            except Exception as exc:
                if not isinstance(exc, (SceneError, RenderInputError, ComfyError, OSError,
                                        ValueError)):
                    logger.exception("block %s of %s", bid, scene_id)
                with scenes.lock():
                    scene = scenes.load(cfg.data_dir, scene_id)
                    scene.queue = [b for b in scene.queue if b != bid]
                    if not isinstance(exc, _Skip):
                        scene.errors[bid] = str(exc) or type(exc).__name__
                    scenes.save(cfg.data_dir, scene)
                continue
            if gen is None:
                continue
        try:
            gen = await _wait(gen)
        except ComfyError as exc:
            # ComfyUI not answering: try again for a while, then leave it to the next
            # look at the scene (which starts this job again).
            unreachable += 1
            logger.warning("scene %s: %s", scene_id, exc)
            if unreachable > UNREACHABLE_TRIES:
                break
            await asyncio.sleep(WAIT_STEP)
            continue
        unreachable = 0
        await asyncio.to_thread(_collect, scene_id, bid, gen, sig)
    job.note(scene=scene_id)


#: How many times in a row the job waits WAIT_STEP for an unreachable ComfyUI.
UNREACHABLE_TRIES = 30


def _next_line(scene: Scene) -> str | None:
    """The first block waiting to be generated whose line is still to be made, or is being
    made again: its clip waits for the new one."""
    from arthouse import scene_lines  # imports this module
    if all(b.speech is None for b in scene.blocks):
        return None
    again = scene_lines.making(scene.id)
    pl = {b.id: p for b, p in zip(scene.blocks, _plans(scene))}
    return next((bid for bid in scene.queue if bid in pl and (_unsaid(pl[bid]) or bid in again)
                 and not pl[bid].get("problem")), None)


def _needs_picture(scene: Scene, bid: str) -> bool:
    """Whether the block waits for its start picture (made before its clip)."""
    pl = _plans(scene)
    return any(b.id == bid and p.get("needs_keyframe") for b, p in zip(scene.blocks, pl))


class _Skip(SceneError):
    """A block that needs nothing done after all."""


async def _submit(scene_id: str, bid: str) -> tuple[Generation | None, str | None]:
    cfg = _cfg()
    with scenes.lock():
        scene = scenes.load(cfg.data_dir, scene_id)
        pkg = _pkg(scene)
        pl = _plans(scene)
        i = next((k for k, b in enumerate(scene.blocks) if b.id == bid), None)
        if i is None:
            raise _Skip("gone")
        b, p = scene.blocks[i], pl[i]
        forced = (scene_id, bid) in _forced
        if not forced and scenes.current_take(scene, bid, p["sig"]) is not None:
            raise _Skip("has a take")
        if p.get("problem"):
            raise SceneError(p["problem"])
        if p.get("needs_keyframe"):
            raise SceneError("its start picture is not made yet (scene_keyframe)")
        prev = scene.blocks[i - 1] if i > 0 else None
        prev_take = (scenes.current_take(scene, prev.id, pl[i - 1]["sig"])
                     if prev is not None and prev.kind == "gen" else None)
        nxt = scene.blocks[i + 1] if i + 1 < len(scene.blocks) else None
    _forced.discard((scene_id, bid))
    tl = pkg.timeline
    assert tl is not None
    op = p["op"]
    spec = workflow_mod.inputs_of(pkg, op)
    inputs: dict[str, Any] = {}
    from arthouse import elements_server  # imports this module
    prompt = elements_server.spoken_text(scene, b, p["start"], tl)
    if scene.style:
        prompt = scenes.with_words(prompt, scene.style, tl.words_before)
    if "prompt" in spec:
        inputs["prompt"] = prompt
    speech = p.get("speech")
    if speech:
        if speech["line"] is None:
            raise SceneError("its line is not made yet")
        inputs[speech["param"]] = speech["line"].generation_id
    secs = min(max(b.seconds, p["min_seconds"]), p["max_seconds"])
    for key in ("seconds", "add_seconds"):
        if key in spec:
            inputs[key] = int(secs) if float(secs).is_integer() else secs
    if tl.size_param and tl.size_param in spec and scene.size is not None:
        inputs[tl.size_param] = scene.size
    if p["start"] == "text" and "aspect" in spec:
        shape = _aspect_for(scene, spec["aspect"].allowed or [])
        if shape is not None:
            inputs["aspect"] = shape
    if p["start"] == "image":
        inputs["image"] = b.start
    elif p["start"] == "continue":
        if prev is None:
            raise SceneError("nothing before it to continue")
        if prev.kind == "gen" and prev_take is None:
            raise SceneError(f"the block before ({prev.id}) has no video yet: generate it first")
        source = await asyncio.to_thread(_clip_of_block, prev, prev_take, tl.fps)
        if "video" in spec:
            if tl.carries == "last_frames":
                # Only its last frames guide: the rest would be decoded for nothing.
                source = await asyncio.to_thread(_tail_of, source, TAIL_SECONDS)
            inputs["video"] = source.id
        else:  # continues from the last frame, and ends at an image
            inputs["image"] = (await asyncio.to_thread(_frame_of, source, last=True)).id
    for key, value in (p.get("params") or {}).items():
        if key == "seed" and forced:
            continue  # "another version": a new seed, even when the block keeps one
        inputs[key] = value
    if "motion" in spec and p.get("pace"):
        # Always said, so a video it continues does not lend it its own pace.
        inputs["motion"] = p["pace"]
    if "motion" in inputs and not workflow_mod.runs_with(pkg, op, "motion", inputs["motion"]):
        # A pace the file in use cannot run (natural with the speed LoRA merged in) is
        # left to the workflow's default.
        del inputs["motion"]
    if "end_image" in spec:
        if p["end"] == "own":
            inputs["end_image"] = b.end
        elif p["end"] == "next_image" and nxt is not None:
            inputs["end_image"] = nxt.start
        elif p["end"] == "next_video" and nxt is not None:
            source = _gen(nxt.media)
            if source is None:
                raise SceneError(f"the video of block {nxt.id} is gone")
            inputs["end_image"] = (await asyncio.to_thread(_frame_of, source, at=nxt.cut_in)).id
    try:
        gen = await _start_workflow(pkg, op, inputs)
    except _Lacking as lacking:
        # The continuation that carries the motion needs files this machine lacks: the
        # plainer one, from the last frame, when the package has one.
        fallback = tl.ops.continue_fallback
        if op != tl.ops.continue_ or not fallback or fallback not in pkg.workflows():
            raise
        takes = workflow_mod.inputs_of(pkg, fallback)
        if speech and speech["param"] not in takes:
            raise  # never made without its line
        try:
            gen = await _start_workflow(pkg, fallback, {k: v for k, v in inputs.items()
                                                        if k in takes or k == "loras"})
        except _Lacking:
            raise lacking from None
    with scenes.lock():
        scene = scenes.load(cfg.data_dir, scene_id)
        if bid not in scene.queue:
            # Stopped or taken off while it was being sent.
            scenes.save(cfg.data_dir, scene)
            dropped = True
        else:
            scene.running[bid] = gen.id
            scene.running_sig[bid] = p["sig"]
            scene.queue = [x for x in scene.queue if x != bid]
            scenes.save(cfg.data_dir, scene)
            dropped = False
    if dropped:
        await _cancel([gen])
        return None, None
    return gen, p["sig"]


async def _start_workflow(pkg: ModelPackage, name: str, inputs: dict[str, Any], *,
                          operation: str | None = None) -> Generation:
    """What run_workflow does up to sending the workflow; a refusal raises. `operation`:
    as `workflow_mod.start` takes it."""
    cfg = _cfg()
    client = srv._client()
    info = await srv._object_info(client)
    try:
        values, notes = workflow_mod.check(
            pkg, name, inputs, lookup=srv._lookup,
            recent=srv._recent_media, files=workflow_mod.offered(pkg, info))
    except workflow_mod.InputProblems as exc:
        raise SceneError("; ".join(exc.problems)) from None
    media = {key: gen_mod.load_generation(cfg.generations_dir, values[key])
             for key, spec in workflow_mod.inputs_of(pkg, name).items()
             if spec.type in MEDIA and key in values}
    lacking = workflow_mod.missing(pkg, name, info, values)
    if lacking:
        raise _Lacking(" ".join(srv._lacking_lines(pkg, f"{pkg.name}.{name}", lacking)))
    gen = await workflow_mod.start(client, pkg, name, cfg.generations_dir,
                                   values=values, media=media, notes=notes,
                                   operation=operation)
    await srv._look_up_run(gen)
    return gen


def _ratio(text: str) -> float | None:
    """The width over height of "16:9" or "16:9 (Widescreen)"; None for anything else."""
    head = str(text).split(" ", 1)[0]
    try:
        w, h = (float(x) for x in head.split(":"))
    except ValueError:
        return None
    return w / h if w > 0 and h > 0 else None


def _aspect_for(scene: Scene, allowed: list[Any]) -> Any:
    """The value of an operation's `aspect` nearest the scene's shape (its `aspect`,
    else its first start picture), so a block made from the prompt alone is not cut at
    the join. None when the scene's shape is not known."""
    want = _ratio(scene.aspect) if scene.aspect else None
    if want is None:
        for b in scene.blocks:
            gen = _gen(b.start) if b.kind == "gen" and b.start else None
            if gen is not None and gen.width and gen.height:
                want = gen.width / gen.height
                break
    if want is None:
        return None
    scored = [(abs(math.log(r / want)), v) for v in allowed if (r := _ratio(v))]
    return min(scored, key=lambda x: x[0])[1] if scored else None


class _Lacking(SceneError):
    """A workflow this machine lacks files or nodes for."""


async def _wait(gen: Generation) -> Generation:
    cfg = _cfg()
    pkg = srv.profiled_package(gen.model)
    op = pkg.workflows().get(gen.workflow) if pkg and gen.workflow else None
    client = srv._client_of(gen)
    while gen.status == "running":
        if gen.id in _cancelled and not await srv._still_queued(gen):
            gen.status, gen.error = "failed", "stopped"
            gen_mod.save_generation(cfg.generations_dir, gen)
            break
        gen = await srv._finish_workflow_noting(client, gen, cfg.generations_dir, cfg.images_dir,
                                                timeout=WAIT_STEP, op=op)
    return gen


def _collect(scene_id: str, bid: str, gen: Generation, sig: str | None) -> None:
    """Turn a finished workflow into a take of its block."""
    cfg = _cfg()
    take = None
    error = None
    if gen.status == "done" and gen.images:
        try:
            take = _take_of(scene_id, bid, gen, sig)
        except Exception as exc:
            if not isinstance(exc, (SceneError, montage.MontageError, OSError)):
                logger.exception("collecting %s", gen.id)
            error = f"the video came back but could not be cut: {exc}"
    else:
        error = gen.error or "failed"
    stopped = gen.id in _cancelled
    _cancelled.discard(gen.id)
    with scenes.lock():
        scene = scenes.load(cfg.data_dir, scene_id)
        scene.running.pop(bid, None)
        scene.running_sig.pop(bid, None)
        if take is not None:
            scene.takes.setdefault(bid, []).append(take)
            scene.picks[bid] = len(scene.takes[bid]) - 1
            scene.errors.pop(bid, None)
        elif error and not stopped and error != "stopped":
            scene.errors[bid] = error
        scenes.save(cfg.data_dir, scene)


def _take_of(scene_id: str, bid: str, gen: Generation, sig: str | None) -> scenes.Take:
    cfg = _cfg()
    path = Path(gen.images[0])
    first = 0
    blend = 0
    source_id = gen.params.get("video") if isinstance(gen.params.get("video"), str) else None
    if source_id:
        # A continuation returns the whole video: the block's own clip starts where the
        # video it continued ended, less the frames blended over it.
        source = _gen(source_id)
        if source is None:
            raise SceneError("the video it continued is gone")
        _, _, _, frames = montage.info(Path(source.images[0]))
        pkg = srv.profiled_package(gen.model)
        # Only the continuation the timeline names blends over the clip before; the
        # fallback starts on its last frame and leaves that frame out of its own.
        blend = pkg.timeline.blend_frames if pkg and pkg.timeline \
            and gen.workflow == pkg.timeline.ops.continue_ else 0
        first = max(0, frames - blend)
    if first:
        clip_path = path.with_name(f"{gen.id}_clip.mp4")
        montage.cut(path, clip_path, first_frame=first)
    else:
        clip_path = path
    # Cut from a continuation, it shows only what this block's run made.
    clip = _register(clip_path, operation=CLIP, model=gen.model, source=gen, prompt=gen.prompt,
                     made_with=videotag.own(gen) if first else None)
    with scenes.lock():
        scene = scenes.load(cfg.data_dir, scene_id)
        pl = _plans(scene)
        current = next((p["sig"] for b, p in zip(scene.blocks, pl) if b.id == bid), None)
    return scenes.Take(generation_id=gen.id, clip=str(clip_path), clip_id=clip.id,
                       sig=sig or current or "", seed=gen.seed, workflow=gen.workflow,
                       blend=blend if source_id else None, first_frame=first,
                       frames=clip.duration_seconds and round(clip.duration_seconds * (clip.fps or 16)) or 0)


def _register(path: Path, *, operation: str, model: str, source: Generation | None = None,
              prompt: str = "", gen_id: str | None = None,
              made_with: dict[str, Any] | None = None) -> Generation:
    """Keep a file arthouse cut or joined as a finished generation. With `gen_id`, the
    one registered before under it is given back. A video gets, in its file, what
    `source` was made with, or `made_with` when it was joined from several."""
    cfg = _cfg()
    if gen_id is not None:
        known = _gen(gen_id)
        if known is not None and known.images and Path(known.images[0]) == path:
            return known
    gen_id = gen_id or gen_mod.new_generation_id() + secrets.token_hex(1)
    if path.suffix.lower() in workflow_mod.VIDEO_TYPES:
        info, sheet = video.read(path)
        sheet_file = path.with_name(f"{gen_id}_sheet.jpg")
        sheet_file.write_bytes(sheet)
        extra = {"fps": info.fps, "duration_seconds": info.duration_seconds, "sheet": str(sheet_file),
                 "width": info.width, "height": info.height}
    else:
        from PIL import Image
        with Image.open(path) as img:
            extra = {"width": img.width, "height": img.height}
    gen = Generation(id=gen_id, model=model, operation=operation, status="done", prompt_id="",
                     prompt=prompt, seed=source.seed if source else 0,
                     size=f"{extra['width']}x{extra['height']}", images=[str(path)],
                     source_id=source.id if source else None, finished_at=time.time(),
                     made_with=made_with, **extra)
    if path.suffix.lower() in workflow_mod.VIDEO_TYPES:
        srv.tag_video(gen)
    gen_mod.save_generation(cfg.generations_dir, gen)
    return gen


def _clip_of_block(block: scenes.Block, take: scenes.Take | None, fps: float) -> Generation:
    """The video a block shows in the scene, as a generation: a take's clip, or the
    part of a finished video the block uses, at the model's frame rate."""
    if block.kind == "gen":
        gen = _gen(take.clip_id) if take else None
        if gen is None:
            raise SceneError(f"block {block.id} has no video")
        return gen
    source = _gen(block.media)
    if source is None:
        raise SceneError(f"the video of block {block.id} is gone")
    whole = block.cut_in <= 0 and (block.cut_out is None or
                                   block.cut_out >= (source.duration_seconds or 0) - 0.01)
    if whole and abs((source.fps or fps) - fps) < 0.01:
        return source
    tag = f"{int(block.cut_in * 1000)}_{int((block.cut_out or 0) * 1000)}_{fps:g}"
    out = Path(source.images[0]).with_name(f"{source.id}_{tag}.mp4")
    if not out.exists():
        montage.cut(Path(source.images[0]), out, start=block.cut_in, end=block.cut_out, fps=fps)
    return _register(out, operation=CLIP, model=source.model, source=source,
                     gen_id=f"{source.id}-c{tag.replace('.', 'p')}")


#: What a continuation that is guided by the last frames is sent of the clip before.
TAIL_SECONDS = 2.0


def _tail_of(source: Generation, seconds: float) -> Generation:
    """The last `seconds` of a video, with its sound, as a generation (the video itself
    when it is no longer)."""
    path = Path(source.images[0])
    _, _, fps, frames = montage.info(path)
    first = max(0, frames - round(seconds * (fps or 24.0)))
    if first == 0:
        return source
    out = path.with_name(f"{source.id}_tail{first}.mp4")
    if not out.exists():
        montage.cut(path, out, first_frame=first)
    return _register(out, operation=CLIP, model=source.model, source=source,
                     gen_id=f"{source.id}-t{first}")


def _frame_of(source: Generation, *, at: float | None = None, last: bool = False) -> Generation:
    tag = "last" if last else f"{int((at or 0) * 1000)}"
    out = Path(source.images[0]).with_name(f"{source.id}_frame_{tag}.png")
    if not out.exists():
        montage.frame_image(Path(source.images[0]), out, at=at, last=last)
    return _register(out, operation=FRAME, model=source.model, source=source,
                     gen_id=f"{source.id}-f{tag}")


# --- joining ---------------------------------------------------------------------------

def _join_due(scene: Scene, *, after_failure: bool = False) -> bool:
    """Whether the scene is all made, has more than one block, and its joined video is
    missing or was made from other takes: then it is joined by itself. A join that
    failed is tried again only with `after_failure` (after generating)."""
    if len(scene.blocks) < 2 or scene.joining or scene.queue or scene.running:
        return False
    if not any(b.kind == "gen" for b in scene.blocks):
        return False  # the user's own videos are joined when they ask
    try:
        pl = _plans(scene)
    except SceneError:
        return False
    if scene.join_error and not after_failure \
            and scene.join_error_key == scenes.result_key(scene, pl):
        return False
    if any(p["state"] != "ready" for p in pl):
        return False
    return not (scene.result_id and scene.result_key == scenes.result_key(scene, pl)
                and _gen(scene.result_id) is not None)


def _join_start(scene: Scene) -> None:
    pl = _plans(scene)
    missing = [n for n, (b, p) in enumerate(zip(scene.blocks, pl), 1) if p["state"] != "ready"]
    if missing:
        raise SceneError("generate every block first; not ready: "
                         + ", ".join(f"block {n}" for n in missing))
    if not scene.blocks:
        raise SceneError("the scene has no blocks")
    scene.joining = True
    scene.join_error = None
    scene.tell_armed = True


def _start_join(scene_id: str) -> jobs.Job:
    return jobs.start(f"scene:join:{scene_id}", f"joining scene {scene_id}",
                      lambda job: _join(scene_id))


#: How long get_scene waits for a join it started before answering.
JOIN_WAIT = 30.0


def _join(scene_id: str) -> None:
    cfg = _cfg()
    parts: list[montage.Part] = []
    made: list[dict[str, Any] | None] = []
    key: str | None = None
    try:
        with scenes.lock():
            scene = scenes.load(cfg.data_dir, scene_id)
            pkg = _pkg(scene)
            pl = _plans(scene)
            key = scenes.result_key(scene, pl)
        tl = pkg.timeline
        assert tl is not None
        for i, (b, p) in enumerate(zip(scene.blocks, pl)):
            nxt_plan = pl[i + 1] if i + 1 < len(pl) else None
            nxt = scene.blocks[i + 1] if i + 1 < len(pl) else None
            drop, toward = 0, None
            cut_after = nxt is not None and not nxt.joined
            if nxt is not None and nxt.joined and nxt.kind == "gen" and nxt_plan:
                if nxt_plan.get("start") == "continue":
                    drop = nxt_plan["trim_before"] or (1 if nxt_plan["op"] == tl.ops.image_end else 0)
                    nxt_take = scenes.current_take(scene, nxt.id, nxt_plan["sig"])
                    if nxt_take is not None and nxt_take.blend is not None:
                        drop = nxt_take.blend  # as it was made (a fallback blends none)
                elif b.kind == "gen" and p.get("end") == "next_image":
                    drop = 1
                    toward = Path(_gen(nxt.start).images[0])  # type: ignore[union-attr]
            elif (nxt is not None and nxt.joined and nxt.kind == "video" and b.kind == "gen"
                  and p.get("end") == "next_video"):
                drop = 1  # it ends on the video's first frame, which the video shows
            if b.kind == "gen" and p.get("end") == "own" and b.end:
                toward = Path(_gen(b.end).images[0])  # type: ignore[union-attr]
            if b.kind == "video":
                source = _gen(b.media)
                if source is None:
                    raise SceneError(f"the video of block {i + 1} is gone")
                made.append(srv.made_with(source))
                parts.append(montage.Part(Path(source.images[0]), start=b.cut_in, end=b.cut_out,
                                          drop_end=drop, toward=toward, cut_after=cut_after))
            else:
                take = scenes.current_take(scene, b.id, p["sig"])
                if take is None:
                    raise SceneError(f"block {i + 1} has no video")
                made.append(srv.made_with(_gen(take.clip_id) or _gen(take.generation_id)))
                parts.append(_take_part(take, tl.fps, drop=drop, toward=toward,
                                        cut_after=cut_after))
        size = _scene_size(parts, [b.kind == "gen" for b in scene.blocks])
        gen_id = gen_mod.new_generation_id()
        out = cfg.images_dir / f"{gen_id}.mp4"
        # A silent model's scene stays silent, whatever sound a dropped video has.
        montage.join(parts, out, fps=tl.fps, size=size, sound=tl.audio)
        result = _register(out, operation=SCENE, model=scene.model, prompt=scene.title,
                           made_with=videotag.merge(made))
        # Its scene, so how it looks can be found again (finishing.look_of).
        result.params[finishing.SCENE_PARAM] = scene.id
        gen_mod.save_generation(cfg.generations_dir, result)
        error = None
    except Exception as exc:
        if not isinstance(exc, (SceneError, montage.MontageError, OSError, AttributeError)):
            logger.exception("joining %s", scene_id)
        result, error = None, str(exc) or type(exc).__name__
    with scenes.lock():
        scene = scenes.load(cfg.data_dir, scene_id)
        scene.joining = False
        if result is not None:
            scene.result_id, scene.result_key = result.id, key
            scene.join_error = scene.join_error_key = None
            _improve_after(scene)
        else:
            scene.join_error = error or "failed"
            scene.join_error_key = key
            scene.improve_after = False  # a later join is a new press, not this one
            scene.tell_armed = False
        scenes.save(cfg.data_dir, scene)


def _take_part(take: scenes.Take, fps: float, **kw: Any) -> montage.Part:
    """A take as a part of the joined video: the workflow's own file from where the
    take's clip starts (its sound encoded once more only), else the clip."""
    gen = _gen(take.generation_id) if take.first_frame else None
    if gen is not None and gen.images and Path(gen.images[0]).exists():
        own = gen.fps or fps
        if abs(own - fps) < 0.01:
            # Frame n is n frames after the file's first (whose time may not be 0).
            start = montage.first_time(Path(gen.images[0])) + take.first_frame / fps
            return montage.Part(Path(gen.images[0]), start=start,
                                drop_end=kw["drop"], toward=kw["toward"],
                                cut_after=kw["cut_after"])
    return montage.Part(Path(take.clip), drop_end=kw["drop"], toward=kw["toward"],
                        cut_after=kw["cut_after"])


def _scene_size(parts: list[montage.Part], generated: list[bool]) -> tuple[int, int]:
    """The size of the first generated clip, else of the first part."""
    first = next((part for part, g in zip(parts, generated) if g), parts[0])
    w, h, _, _ = montage.info(first.path)
    return (w, h)



async def _after(scene: Scene, cancel: list[Generation]) -> None:
    """What a change starts once the scene is written: a join, a stop."""
    if scene.joining and not _job_alive(f"join:{scene.id}"):
        _start_join(scene.id)
    if cancel:
        await _cancel(cancel)
