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
import secrets
import time
from importlib import resources
from pathlib import Path
from typing import Any

import mcp_media
from mcp.server.mcpserver import Context
from mcp.types import CallToolResult, TextContent

from arthouse import images, imports, jobs, montage, scenes, video
from arthouse import server as srv
from arthouse.modelpkg import ModelPackage
from arthouse.render import generate as gen_mod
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
TYPICAL = {"first_last": 246.0, "image_to_video": 165.0, "loop": 164.0, "extend_svi": 130.0,
           "extend": 182.0, "text_to_video": 152.0}
UPLOAD_MAX = 64 * 1024 * 1024
VIDEO_UPLOAD_SECONDS = 60


# --- helpers ---------------------------------------------------------------------------

def _cfg():
    return srv.settings()


def _pkg(scene: Scene) -> ModelPackage:
    pkg = srv.packages().get(scene.model)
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


def _plans(scene: Scene) -> list[dict[str, Any]]:
    return scenes.plans(scene, _pkg(scene), _media_seconds(scene))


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
                problems.append(f"block {n}: `{field}` must be {'an image' if kind == 'image' else 'a video'}; '{gen_id}' is not")
    return problems


def _typical_seconds(model: str, op: str, seconds: float) -> float:
    cfg = _cfg()
    page, _ = gen_mod.list_generations(cfg.generations_dir, limit=srv.GENERATION_LIMIT)
    for row in page:
        gen = _gen(row["generation_id"])
        if (gen and gen.model == model and gen.workflow == op and gen.status == "done"
                and gen.finished_at):
            made = gen.params.get("seconds") or gen.params.get("add_seconds") or 5
            return (gen.finished_at - gen.created_at) * seconds / max(float(made), 1.0)
    return TYPICAL.get(op, 180.0) * seconds / 5.0


def _thumb(gen: Generation | None) -> str | None:
    """A small still of a generation: the image itself, or a video's first frame."""
    if gen is None or not gen.images:
        return None
    path = Path(gen.images[0])
    if workflow_mod.kind_of(gen) == "image":
        return srv._image_url(str(path))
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
    entry: dict[str, Any] = {"kind": "image" if kind == "image" else "video",
                             "url": srv._image_url(gen.images[0]), "thumb": _thumb(gen),
                             "name": (gen.prompt or gen.operation or "")[:60]}
    if kind == "video":
        entry["seconds"] = gen.duration_seconds
    if gen.width and gen.height:
        entry["size"] = [gen.width, gen.height]
    return entry


def _caps(pkg: ModelPackage) -> dict[str, Any]:
    tl = pkg.timeline
    assert tl is not None
    return {"model": pkg.name, "label": pkg.title or pkg.name, "max_seconds": tl.max_seconds,
            "fps": tl.fps, "end_frame": tl.end_frame, "loop": bool(tl.ops.loop),
            "continue": bool(tl.ops.continue_), "carries": tl.carries,
            "text_start": bool(tl.ops.text), "audio": tl.audio,
            "size_param": tl.size_param, "size_allowed": tl.size_allowed,
            "size_default": tl.size_default}


def _progress(scene: Scene, block_id: str) -> dict[str, Any] | None:
    gen = _gen(scene.running.get(block_id))
    if gen is None:
        return None
    expected = workflow_mod.expected_seconds(_cfg().generations_dir, gen) or TYPICAL.get(gen.workflow or "", 180.0)
    elapsed = time.time() - gen.created_at
    return {"elapsed": round(elapsed), "expected": round(expected),
            "percent": min(99, round(100 * elapsed / expected)) if expected else None,
            "line": srv.progress.text(gen.prompt_id)}


def _job_alive(scene_id: str) -> bool:
    job = jobs.get(f"scene:{scene_id}")
    return job is not None and job.status == "running"


def view(scene: Scene, *, for_page: bool) -> dict[str, Any]:
    """The scene as the page and the assistant see it."""
    pkg = _pkg(scene)
    pl = _plans(scene)
    blocks = []
    for n, (b, p) in enumerate(zip(scene.blocks, pl), 1):
        item: dict[str, Any] = {"n": n, **b.model_dump(exclude_defaults=False)}
        item["plan"] = {k: v for k, v in p.items() if k not in ("sig", "end_ref")}
        if b.kind == "gen":
            takes = scene.takes.get(b.id) or []
            cur = scenes.current_take(scene, b.id, p["sig"])
            item["takes"] = [{"index": k, "generation_id": t.generation_id,
                              "current": t.sig == p["sig"], "chosen": cur is t,
                              **({"url": srv._image_url(t.clip), "thumb": _thumb(_gen(t.clip_id))}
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
            if b.id in scene.running:
                item["progress"] = _progress(scene, b.id)
        blocks.append(item)
    todo = scenes.to_render(scene, pl)
    estimate = sum(_typical_seconds(scene.model, pl[i]["op"], scene.blocks[i].seconds)
                   for i, b in enumerate(scene.blocks) if b.id in todo and pl[i]["op"])
    out: dict[str, Any] = {
        "scene_id": scene.id, "version": scene.version, "title": scene.title,
        "model": scene.model, "style": scene.style, "size": scene.size,
        "blocks": blocks, "seconds": round(sum(p["seconds"] for p in pl), 2),
        "to_generate": [scene.blocks[i].id for i, b in enumerate(scene.blocks) if b.id in todo],
        "estimate_seconds": round(estimate),
        "generating": bool(scene.queue or scene.running), "stopping": scene.stopping,
        "joining": scene.joining,
    }
    if scene.join_error:
        out["join_error"] = scene.join_error
    result = _gen(scene.result_id)
    if result and result.status == "done":
        out["result"] = {"generation_id": result.id,
                         "current": scene.result_key == scenes.result_key(scene, pl),
                         **({"url": srv._image_url(result.images[0])} if for_page else {})}
    if for_page:
        out["caps"] = _caps(pkg)
        ids = {b.media for b in scene.blocks} | {b.start for b in scene.blocks} | \
              {b.end for b in scene.blocks}
        recent = srv._recent_media("image")[:16] + srv._recent_media("video")[:12]
        media = {}
        # What the blocks use is always there, whatever made it.
        for gen_id in [*recent, *[i for i in ids if i]]:
            gen = _gen(gen_id)
            if gen and gen.status == "done" and gen.images:
                media[gen.id] = _media_entry(gen)
        out["media"] = media
        out["recent"] = [i for i in recent if i in media]
    return out


def _for_agent(scene: Scene) -> dict[str, Any]:
    """The view for the assistant, with what the user changed since it last looked."""
    out = view(scene, for_page=False)
    for item in out["blocks"]:
        if item["kind"] == "video":
            for key in ("start", "end", "prompt", "seconds"):
                item.pop(key, None)
        else:
            for key in ("media", "cut_in", "cut_out"):
                item.pop(key, None)
    if scene.user_version > scene.agent_seen:
        out["changed_by_user"] = ("The user changed the scene in the editor since you last "
                                  "read it: go by the blocks here.")
    return out


def _told(payload: dict[str, Any], *, error: bool = False, page: bool = False) -> CallToolResult:
    text = json.dumps(payload, ensure_ascii=False, indent=1)
    meta = {"arthouse/scene": {"scene_id": payload.get("scene_id"),
                               "resource": SCENE_URI.format(scene_id=payload.get("scene_id"))}} \
        if page and payload.get("scene_id") else None
    return CallToolResult(is_error=error, content=[TextContent(type="text", text=text)],
                          structured_content={"scene_id": payload.get("scene_id")} if page else None,
                          meta=meta)


def _seen(scene: Scene) -> None:
    scene.agent_seen = scene.version


# --- the page and the scene as resources ---------------------------------------------------

@mcp.resource(PAGE_URI, name="timeline", title="Scene editor",
              description="A page where the user puts videos, images and prompts on a "
                          "track and generates them as one scene.",
              mime_type=mcp_media.RESOURCE_MIME)
def timeline_page() -> str:
    return resources.files("arthouse").joinpath("timeline.html").read_text(encoding="utf-8")


@mcp.resource(SCENE_URI, name="scene", title="Scene", mime_type="application/json",
              description="For the scene editor page, not for the assistant: a scene as it is now.")
def scene_resource(scene_id: str) -> str:
    cfg = _cfg()
    try:
        scene = scenes.load(cfg.data_dir, scene_id)
        _resume_if_lost(scene)
        return json.dumps(view(scene, for_page=True), ensure_ascii=False)
    except SceneError as exc:
        return json.dumps({"error": str(exc)})


@mcp.resource(UPLOAD_URI, name="scene-upload", title="Scene upload", mime_type="application/json",
              description="For the scene editor page, not for the assistant: where to send a "
                          "picture or video the user drops.")
def scene_upload(scene_id: str) -> str:
    cfg = _cfg()
    try:
        scenes.safe_id(scene_id)
    except SceneError as exc:
        return json.dumps({"error": str(exc)})
    if cfg.transport != "http" or not cfg.public_url:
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
                         duration_seconds=info.duration_seconds, sheet=str(sheet_file))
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
    "Each block is {id, kind: 'gen', prompt, seconds, start?, end?, joined?} (a clip to "
    "generate: `start`/`end` are generation_ids of images) or {id, kind: 'video', media, "
    "cut_in?, cut_out?, joined?} (a finished video, cut in seconds). `joined` (default "
    "true) joins a block to the one before in one continuous shot; false is a cut. "
    "`id` may be left out for a new block (one is given), and `kind` too: 'video' "
    "when the block has `media`, else 'gen'.")


_PLAN_SCENE_DOC = """Lay out a scene of several clips as blocks on a track, and open the scene editor in
the chat, where the user can reorder, cut, retime, swap images and generate. Use it
for a video longer than one clip, or when the user wants to edit a sequence. Make the
images first, all at one size, and put them in as `start`/`end`: a shot after a cut
(another place or framing) as the image skill's "The same character or place again"
says; within one shot, let a block continue the one before rather than give it an
image, unless it must arrive somewhere precise.

Args:
    model: A video package with scenes (get_guide says), e.g. "wan22". `package` is
        taken too.
    blocks: The blocks in order. """ + _BLOCKS_HELP + """
    title: A short name for the scene, in the user's language.
    style: Words added to every block's prompt (look, light, camera).
    size: The package's size value (wan22: resolution 480 or 720). Omit for its default.

Nothing is generated yet: the editor shows how long it will take. Generate with
render_scene when the user asks; read the scene with get_scene before changing it."""


@mcp.tool(meta={"ui": {"resourceUri": PAGE_URI}, "ui/resourceUri": PAGE_URI},
          description=_PLAN_SCENE_DOC, structured_output=False)
def plan_scene(model: str | None = None, blocks: list[dict[str, Any]] | None = None,
               title: str = "", style: str = "", size: float | None = None,
               package: str | None = None, ctx: Context | None = None) -> CallToolResult:
    cfg = _cfg()
    try:
        if model and package and model != package:
            raise SceneError(f"`model` and `package` name two packages ({model}, {package}): "
                             "give one")
        model = model or package or ""
        if not model:
            raise SceneError("give `model`: the video package, e.g. \"wan22\"")
        if blocks is None:
            raise SceneError("give `blocks`: the clips of the scene, in order")
        pkg = srv.packages().get(model)
        if pkg is None or pkg.timeline is None:
            names = [n for n, p in srv.packages().items() if p.timeline]
            raise SceneError(f"'{model}' makes no scenes. These do: {', '.join(names) or 'none'}")
        tl = pkg.timeline
        if size is not None and tl.size_allowed and size not in tl.size_allowed:
            raise SceneError(f"size is one of {tl.size_allowed}")
        scene = Scene(id=scenes.new_id(), model=model, title=title.strip()[:120],
                      style=style.strip(), size=size if size is not None else tl.size_default)
        said = scenes.replace_blocks(scene, scenes.blocks_from(blocks), pkg, version=None,
                                     by_user=False)
        problems = _check_media(scene)
        if problems:
            raise SceneError("; ".join(problems))
        _seen(scene)
        with scenes.lock():
            scenes.save(cfg.data_dir, scene)
        out = _for_agent(scene)
    except SceneError as exc:
        return _told({"status": "error", "error": str(exc)}, error=True)
    if said:
        out["changed"] = said
    if srv._shows_pages(ctx) and srv._image_url(str(cfg.images_dir / "x")):
        out["next"] = ("The scene editor is on screen. Say so in a sentence, with how long "
                       "generating will take; the user generates there, or asks you to "
                       "(render_scene).")
    else:
        out["next"] = ("This chat shows no editor. Describe the blocks to the user and call "
                       "render_scene when they agree.")
    return _told(out, page=True)


@mcp.tool(structured_output=False)
async def get_scene(scene_id: str) -> CallToolResult:
    """Read a scene as it is now: its blocks, how each is made, which are generated, what
    is generating, and whether the user changed it in the editor. Read it before you
    change a scene or talk about it."""
    cfg = _cfg()
    try:
        with scenes.lock():
            scene = scenes.load(cfg.data_dir, scene_id)
            out = _for_agent(scene)
            _seen(scene)
            scenes.save(cfg.data_dir, scene)
        _resume_if_lost(scene)
        return _told(out)
    except SceneError as exc:
        return _told({"status": "error", "error": str(exc)}, error=True)


_SCENE_UPDATE_DOC = """Change a scene, or act on it. Call get_scene first: the user may have
changed it in the editor.

Args:
    scene_id: The scene.
    version: The version you read (get_scene); refused if the scene changed since.
    blocks: All the blocks, in order, in place of the scene's. """ + _BLOCKS_HELP + """
        A block keeps its generated clips by its id: give every block you keep the id
        get_scene shows for it. Only a new block may leave `id` out.
    title, style, size: As in plan_scene.
    action: "choose" (use take number `take` of block `block`), "stop" (stop
        generating, the block now running too) or "join" (join the generated
        blocks into one video, in the background: get_scene gives `result`)."""


@mcp.tool(description=_SCENE_UPDATE_DOC, structured_output=False)
async def scene_update(scene_id: str, version: int | None = None,
                 blocks: list[dict[str, Any]] | None = None, title: str | None = None,
                 style: str | None = None, size: float | None = None,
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
            said = _apply(scene, pkg, version, blocks, title, style, size, by_user)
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
               picks: dict[str, int] | None = None) -> CallToolResult:
    """For the scene editor page, not for the assistant: save what the user changed and
    act on it in one call (`render` lists the blocks to generate, again with a new seed;
    [] for all that need it; `picks` are the versions the user chose per block)."""
    cfg = _cfg()
    cancel: list[Generation] = []
    try:
        with scenes.lock():
            scene = scenes.load(cfg.data_dir, scene_id)
            pkg = _pkg(scene)
            _apply(scene, pkg, version, blocks, title, style, size, True)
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
                cancel = _stop(scene)
            elif action == "join":
                _join_start(scene)
            if render is not None:
                _queue(scene, render, again=bool(render))
            scenes.save(cfg.data_dir, scene)
        await _after(scene, cancel)
        if render is not None:
            _start_job(scene.id)
        return _told(view(scene, for_page=True))
    except SceneError as exc:
        return _told({"status": "error", "error": str(exc),
                      "outdated": isinstance(exc, scenes.Outdated)}, error=True)


@mcp.tool(structured_output=False)
def render_scene(scene_id: str, blocks: list[str] | None = None) -> CallToolResult:
    """Generate a scene's blocks that have no video yet or changed since (or only the
    block ids in `blocks`, made again with a new seed if they have one). Returns at once;
    the editor shows the progress, and get_scene tells you. Generating goes block by
    block, in order."""
    cfg = _cfg()
    try:
        with scenes.lock():
            scene = scenes.load(cfg.data_dir, scene_id)
            _queue(scene, blocks or [], again=bool(blocks))
            out = _for_agent(scene)
            _seen(scene)
            scenes.save(cfg.data_dir, scene)
        _start_job(scene.id)
        out["next"] = ("Generating has started. Tell the user how long it takes "
                       "(estimate_seconds); the editor shows the progress. Do not wait for it.")
        return _told(out)
    except SceneError as exc:
        return _told({"status": "error", "error": str(exc)}, error=True)


def _apply(scene: Scene, pkg: ModelPackage, version: int | None, blocks: Any, title: Any,
           style: Any, size: Any, by_user: bool) -> list[str]:
    said: list[str] = []
    if blocks is not None:
        old = scene.model_copy(deep=True)
        said = scenes.replace_blocks(scene, scenes.blocks_from(blocks), pkg, version=version,
                                     by_user=by_user)
        problems = _check_media(scene)
        if problems:
            scene.blocks = old.blocks
            raise SceneError("; ".join(problems))
    elif version is not None and version != scene.version and by_user:
        raise scenes.Outdated(f"the scene changed (version {scene.version}, not {version})")
    changed = False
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


def _queue(scene: Scene, ids: list[str], *, again: bool = False) -> None:
    pl = _plans(scene)
    known = {b.id: (b, p) for b, p in zip(scene.blocks, pl)}
    for bid in ids:
        if bid not in known or known[bid][0].kind != "gen":
            raise SceneError(f"no block '{bid}' to generate")
    wanted = set(ids) if ids else set(scenes.to_render(scene, pl))
    if again:
        # A block asked for by name is made again even when it has a take.
        scene.errors = {k: v for k, v in scene.errors.items() if k not in wanted}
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
    if again:
        _forced.update((scene.id, bid) for bid in order)


#: Blocks asked for by name: made again even when a take matches.
_forced: set[tuple[str, str]] = set()


def _is_current(scene: Scene, bid: str, take: scenes.Take) -> bool:
    """Whether a take was made from what the block is now."""
    sig = next((p["sig"] for b, p in zip(scene.blocks, _plans(scene)) if b.id == bid), None)
    return sig is not None and take.sig == sig


def _stop(scene: Scene) -> list[Generation]:
    """Empty the queue and stop the block being generated; return what ComfyUI must drop."""
    scene.queue = []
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
                scene.stopping = False
                scene.queue = []
                scenes.save(cfg.data_dir, scene)
                break
            else:
                bid, gen, sig = scene.queue[0], None, None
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
    prompt = b.prompt.strip()
    if scene.style:
        prompt = f"{prompt}. {scene.style}" if prompt else scene.style
    if "prompt" in spec:
        inputs["prompt"] = prompt
    secs = min(max(b.seconds, p["min_seconds"]), p["max_seconds"])
    for key in ("seconds", "add_seconds"):
        if key in spec:
            inputs[key] = int(secs) if float(secs).is_integer() else secs
    if tl.size_param and tl.size_param in spec and scene.size is not None:
        inputs[tl.size_param] = scene.size
    if p["start"] == "image":
        inputs["image"] = b.start
    elif p["start"] == "continue":
        if prev is None:
            raise SceneError("nothing before it to continue")
        if prev.kind == "gen" and prev_take is None:
            raise SceneError(f"the block before ({prev.id}) has no video yet: generate it first")
        source = await asyncio.to_thread(_clip_of_block, prev, prev_take, tl.fps)
        if "video" in spec:
            inputs["video"] = source.id
        else:  # continues from the last frame, and ends at an image
            inputs["image"] = (await asyncio.to_thread(_frame_of, source, last=True)).id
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
    gen = await _start_workflow(pkg, op, inputs)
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


async def _start_workflow(pkg: ModelPackage, name: str, inputs: dict[str, Any]) -> Generation:
    """What run_workflow does up to sending the workflow; a refusal raises."""
    cfg = _cfg()
    client = srv._client()
    info = await srv._object_info(client)
    try:
        values, notes = workflow_mod.check(
            pkg, name, inputs, lookup=lambda gid: gen_mod.load_generation(cfg.generations_dir, gid),
            recent=srv._recent_media, files=workflow_mod.offered(pkg, info))
    except workflow_mod.InputProblems as exc:
        raise SceneError("; ".join(exc.problems)) from None
    media = {key: gen_mod.load_generation(cfg.generations_dir, values[key])
             for key, spec in workflow_mod.inputs_of(pkg, name).items()
             if spec.type in ("image", "video") and key in values}
    lacking = workflow_mod.missing(pkg, name, info, values)
    if lacking:
        raise SceneError(" ".join(srv._lacking_lines(pkg, f"{pkg.name}.{name}", lacking)))
    return await workflow_mod.start(client, pkg, name, cfg.generations_dir,
                                    values=values, media=media, notes=notes)


async def _wait(gen: Generation) -> Generation:
    cfg = _cfg()
    pkg = srv.packages().get(gen.model)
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
    source_id = gen.params.get("video") if isinstance(gen.params.get("video"), str) else None
    if source_id:
        # A continuation returns the whole video: the block's own clip starts where the
        # video it continued ended, less the frames blended over it.
        source = _gen(source_id)
        if source is None:
            raise SceneError("the video it continued is gone")
        _, _, _, frames = montage.info(Path(source.images[0]))
        pkg = srv.packages().get(gen.model)
        blend = pkg.timeline.blend_frames if pkg and pkg.timeline else 0
        first = max(0, frames - blend)
    if first:
        clip_path = path.with_name(f"{gen.id}_clip.mp4")
        montage.cut(path, clip_path, first_frame=first)
    else:
        clip_path = path
    clip = _register(clip_path, operation=CLIP, model=gen.model, source=gen, prompt=gen.prompt)
    with scenes.lock():
        scene = scenes.load(cfg.data_dir, scene_id)
        pl = _plans(scene)
        current = next((p["sig"] for b, p in zip(scene.blocks, pl) if b.id == bid), None)
    return scenes.Take(generation_id=gen.id, clip=str(clip_path), clip_id=clip.id,
                       sig=sig or current or "", seed=gen.seed,
                       frames=clip.duration_seconds and round(clip.duration_seconds * (clip.fps or 16)) or 0)


def _register(path: Path, *, operation: str, model: str, source: Generation | None = None,
              prompt: str = "", gen_id: str | None = None) -> Generation:
    """Keep a file arthouse cut or joined as a finished generation. With `gen_id`, the
    one registered before under it is given back."""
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
                     source_id=source.id if source else None, finished_at=time.time(), **extra)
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


def _frame_of(source: Generation, *, at: float | None = None, last: bool = False) -> Generation:
    tag = "last" if last else f"{int((at or 0) * 1000)}"
    out = Path(source.images[0]).with_name(f"{source.id}_frame_{tag}.png")
    if not out.exists():
        montage.frame_image(Path(source.images[0]), out, at=at, last=last)
    return _register(out, operation=FRAME, model=source.model, source=source,
                     gen_id=f"{source.id}-f{tag}")


# --- joining ---------------------------------------------------------------------------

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


def _start_join(scene_id: str) -> None:
    jobs.start(f"scene:join:{scene_id}", f"joining scene {scene_id}",
               lambda job: _join(scene_id))


def _join(scene_id: str) -> None:
    cfg = _cfg()
    parts: list[montage.Part] = []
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
            if nxt is not None and nxt.joined and nxt.kind == "gen" and nxt_plan:
                if nxt_plan.get("start") == "continue":
                    drop = nxt_plan["trim_before"] or (1 if nxt_plan["op"] == tl.ops.image_end else 0)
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
                parts.append(montage.Part(Path(source.images[0]), start=b.cut_in, end=b.cut_out,
                                          drop_end=drop, toward=toward))
            else:
                take = scenes.current_take(scene, b.id, p["sig"])
                if take is None:
                    raise SceneError(f"block {i + 1} has no video")
                parts.append(montage.Part(Path(take.clip), drop_end=drop, toward=toward))
        size = _scene_size(parts, [b.kind == "gen" for b in scene.blocks])
        gen_id = gen_mod.new_generation_id()
        out = cfg.images_dir / f"{gen_id}.mp4"
        montage.join(parts, out, fps=tl.fps, size=size)
        result = _register(out, operation=SCENE, model=scene.model, prompt=scene.title)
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
            scene.join_error = None
        else:
            scene.join_error = error or "failed"
        scenes.save(cfg.data_dir, scene)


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
