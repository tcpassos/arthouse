"""The packages named in ARTHOUSE_PACKAGES, put in ComfyUI's folder when arthouse starts.

For a server the person set up with the models they picked, on a computer of theirs:
naming a package there is their agreement to its model files, so nobody is asked again.
Only the model files. A custom node is code that runs in their ComfyUI, and is never
installed from here: `install_package` still tells which are missing.

A package can come with a file of the person's in place of its model (arthouse.wanted).
Then the model it replaces is not downloaded, also when theirs cannot be had: another
model than the one they chose is no answer to that. Their file is put to use as a config's
role is (arthouse.roles). Without ComfyUI's disk, that is all that is done.

The packages are installed one after another, each as the job `install_package` would
start for it, so `check_environment` and the refusals of the other tools show it the
same way. What cannot be installed ends as a failed job that says why, told until
arthouse stops: the person may look only the next day. Files already
there are left alone, so every start goes on with what is still missing, and a file
the person deleted comes back while its package is named.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import shutil
import time
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from arthouse import jobs, roles
from arthouse.render import library
from arthouse.render.client import ComfyError

if TYPE_CHECKING:
    from arthouse.modelpkg import ModelPackage
    from arthouse.wanted import Own, Wanted

logger = logging.getLogger(__name__)
#: Seconds between two looks at a ComfyUI that does not answer yet, or at a running job.
ASK_AGAIN = 10.0
LOOK_AGAIN = 0.5
#: How often a host that cannot be reached is asked for a file: the network may come later.
TRIES = 6
#: A download arthouse left behind when it was stopped (see arthouse.install). Another
#: arthouse may be writing one in the same folder: only one untouched for this long goes.
_LEFT = re.compile(r"\..+\.[0-9a-f]{8}(\.out)?\.part")
LEFT_AFTER = 3600.0

#: Packages named that did not get their turn yet, in order.
_waiting: list[Wanted] = []


def waiting() -> list[Wanted]:
    return list(_waiting)


def reports() -> list[dict[str, Any]]:
    """The packages still in line, as `check_environment` shows a job."""
    return [{"what": f"package {_shown(asked)}", "status": "waiting",
             "doing": "in line: ARTHOUSE_PACKAGES names it, and it starts by itself"}
            for asked in _waiting]


async def run(wanted: Iterable[Wanted]) -> None:
    """Install each package in turn, once ComfyUI answered."""
    wanted = list(wanted)
    _waiting[:] = wanted
    try:
        try:
            await _comfyui_up()
        except Exception as exc:  # a mistyped address: it will not answer later either
            logger.exception("could not ask ComfyUI")
            for asked in wanted:
                _failed(asked, f"ComfyUI could not be asked ({type(exc).__name__}: {exc})")
            return
        for asked in wanted:
            try:
                await _one(asked)
            except Exception as exc:  # one package does not stop the others
                logger.exception("could not install the package %s", _shown(asked))
                _failed(asked, f"{type(exc).__name__}: {exc}")
            finally:
                _started(asked)
    finally:
        _waiting.clear()


async def _comfyui_up() -> None:
    """Wait for ComfyUI: only it can tell whether the models folder is the one it reads."""
    from arthouse import server as srv

    told = False
    while True:
        try:
            await srv._client().system_stats()
            return
        except ComfyError:
            if not told:
                logger.info("ARTHOUSE_PACKAGES waits for ComfyUI to answer")
                told = True
        await asyncio.sleep(ASK_AGAIN)


async def _one(asked: Wanted) -> None:
    from arthouse import server as srv

    name, variant = asked.name, asked.variant
    listed = srv.packages().get(name)
    if (wrong := mistaken(asked, listed)) or listed is None:
        _failed(asked, wrong)
        return
    await srv._ask_comfyui_folders()
    why = srv._install_unavailable()
    if why:
        if not asked.own or any(own.link for own in asked.own):
            _failed(asked, why)
        else:
            await _put_to_use(asked, listed)
        return
    for own in asked.own:
        await _bring(asked, listed, own)
    await _install(asked, listed)
    if asked.own:
        await _put_to_use(asked, listed)


def mistaken(asked: Wanted, listed: ModelPackage | None) -> str:
    """What is wrong with an entry of the setting, or ""."""
    from arthouse import server as srv

    if asked.wrong:
        return asked.wrong
    if listed is None:
        return (f"arthouse has no package of that name. It has: {', '.join(sorted(srv.packages()))}")
    if asked.variant and asked.variant not in listed.variants:
        return (f"{listed.name} has no variant of that name. It has: "
                f"{', '.join(listed.variants) or 'none'}")
    entries = [entry for entry in listed.library.values() if entry.insert is None]
    params = [p for entry in entries for p in (entry.param, entry.pair) if p]
    given = asked.files()
    if unknown := [param for param in given if param not in params]:
        return (f"{listed.name} has no model file called '{unknown[0]}'. It has: "
                f"{', '.join(params) or 'none'}")
    for entry in entries:
        if entry.pair and entry.param in given and entry.pair not in given:
            return f"`{entry.param}` goes with `{entry.pair}`: name both files"
        if entry.pair in given and library.same_file(given.get(entry.param, ""), given[entry.pair]):
            return f"`{entry.param}` and `{entry.pair}` need two files with different names"
        if entry.single and entry.param in given and len(given) > 1:
            return f"`{entry.param}` is the whole model: name no other file with it"
        for param in (entry.param, entry.pair):
            if param in given and not given[param].lower().endswith(entry.extensions()):
                return f"`{param}` takes {' or '.join(entry.extensions())} files"
    return ""


def _kind(pkg: ModelPackage, param: str) -> tuple[str, Any]:
    return next((kind, entry) for kind, entry in pkg.library.items()
                if entry.insert is None and param in (entry.param, entry.pair))


async def _bring(asked: Wanted, pkg: ModelPackage, own: Own) -> None:
    """Download one of the person's files, unless it is there."""
    from arthouse import server as srv

    kind, entry = _kind(pkg, own.param)
    root = srv._comfyui_models_dir()
    if not own.link or root is None or srv._has_model_file(root, entry.folder, own.file):
        return
    logger.info("installing %s for the package %s", own.file, asked)
    for _ in range(TRIES):
        report = json.loads(await srv._install_file(
            own.link, kind, own.file, pkg.name, use=False, confirm=True, ctx=None, alone=True))
        if report.get("status") != "error":  # the host could not be reached
            break
        await asyncio.sleep(ASK_AGAIN)
    if not srv._has_model_file(root, entry.folder, own.file):
        _failed_file(pkg, own, str(report.get("error") or "it was not downloaded"))


async def _put_to_use(asked: Wanted, pkg: ModelPackage) -> None:
    """Make the person's files the ones in use, or say why they are not."""
    _started(asked)
    try:
        await _use(asked, pkg)
    except ComfyError as exc:  # closed meanwhile: the next call that finds it does this
        logger.info("the files named for %s wait for ComfyUI: %s", _shown(asked), exc)


async def _use(asked: Wanted, pkg: ModelPackage) -> None:
    from arthouse import server as srv

    gone = False
    for own in asked.own:
        _, entry = _kind(pkg, own.param)
        if library.file_installed(await srv._entry_files(entry), own.file):
            continue
        gone = True
        loader = entry.loaders.get("." + own.file.rsplit(".", 1)[-1].lower())
        why = f"it is not in ComfyUI's {entry.folder} folder"
        if loader is not None and loader.node and loader.class_type not in (
                await srv._client().node_types()):
            why = (f"ComfyUI needs the custom node {loader.node.url} to load it: the person adds "
                   "it there, and restarts ComfyUI")
        if jobs.get(own_key(pkg.name, own.param)) is None:
            _failed_file(pkg, own, why)
    if gone:
        return
    srv.forget_available()
    cfg, files = srv.settings(), asked.files()
    for _ in range(TRIES):  # another call may be at it, or ComfyUI busy
        await srv._apply_roles()
        waits = pkg.name in roles.pending(
            cfg.comfyui_config, cfg.model_state_dir, asked={pkg.name: files},
            shared=cfg.shared_state_dir is not None)
        if not waits:
            break
        await asyncio.sleep(ASK_AGAIN)
    why = ("not in use yet: the file is not whole, or ComfyUI is busy. The chat uses it as soon "
           "as that ends" if waits else roles.refusal(cfg.model_state_dir, pkg.name, files))
    if why:
        _failed_file(pkg, asked.own[0], why if waits else f"not in use: {why}")


async def _install(asked: Wanted, listed: ModelPackage) -> None:
    """Download the package's own files that are missing and nothing stands in for."""
    from arthouse import server as srv

    name, variant = asked.name, asked.variant
    pkg: ModelPackage = listed
    if variant:
        pkg = srv._with_variant(listed, variant)
    elif listed.variants:
        pkg, _ = await srv.active_package(package=name)
    root = srv._comfyui_models_dir()
    if root is None:  # a `connect` meanwhile
        _failed(asked, "ComfyUI's folders are not known")
        return
    config = srv._package_config(pkg)
    folders = {srv._write_folder(root, m["category"]) for m in config.get("models", [])
               if m.get("category")}
    await asyncio.to_thread(_sweep, folders)
    # What the setting says decides. A variant named is wanted with its own model, also
    # where a file chosen in the chat stands in for it now.
    if asked.own:
        replaced = srv._stood_in(listed, {
            own.param: (_kind(listed, own.param)[1].folder, own.file) for own in asked.own})
    else:
        replaced = set() if variant else srv._replaced_files(listed)
    models = srv._missing_models(config, replaced)
    for model in models:
        for _ in range(TRIES):
            await srv._measure(model)
            if not model.get("unreachable"):
                break
            await asyncio.sleep(ASK_AGAIN)
    # An optional file that cannot be had does not hold back the rest.
    skipped = [m for m in models if "cannot" in m and m.get("optional")]
    models = [m for m in models if m not in skipped]
    if not models:
        return
    refused = [f"{m['file']}: {m['cannot']}" for m in models if "cannot" in m]
    if refused:
        _failed(asked, "; ".join(refused))
        return
    need = sum(model["size_mb"] for model in models) * 2**20
    free = shutil.disk_usage(root).free
    if need + srv.INSTALL_HEADROOM > free:
        _failed(asked, f"the disk does not have room: {round(need / 2**20)} MB to download, "
                f"{round(free / 2**20)} MB free. Nothing was downloaded")
        return
    logger.info("installing the package %s (%d MB)", asked, need // 2**20)
    install = srv._install_work(models, [], None, root)

    def work(job: jobs.Job) -> None:
        for model in skipped:
            job.note(file=model["file"], skipped=model["cannot"])
        install(job)

    job = jobs.start(f"package:{name}", f"package {name}", work)
    _started(asked)
    while job.status == "running":
        await asyncio.sleep(LOOK_AGAIN)
    job.keep = job.status == "failed"


def _shown(asked: Wanted) -> str:
    """An entry for people and logs. What arthouse does not know is told by its place in the
    setting: with a comma or a `+` too many it can be a piece of a link, and so of a key."""
    from arthouse import server as srv

    pkg = srv.packages().get(asked.name)
    if pkg is None:
        return f"number {asked.place} of ARTHOUSE_PACKAGES"
    return str(asked) if asked.variant in pkg.variants else pkg.name


def _failed(asked: Wanted, why: str) -> None:
    shown = _shown(asked)
    logger.warning("the package %s was not installed: %s", shown, why)
    jobs.start(f"package:{shown.partition(':')[0]}", f"package {shown}",
               lambda job: job.note(failed=why)).keep = True


def own_key(package: str, param: str) -> str:
    return f"own:{package}.{param}"


def _failed_file(pkg: ModelPackage, own: Own, why: str) -> None:
    """Beside the package's own job, which goes on with its other files."""
    logger.warning("the file %s for %s: %s", own.file, pkg.name, why)
    jobs.start(own_key(pkg.name, own.param), f"file {own.file}",
               lambda job: job.note(file=own.file, failed=why)).keep = True


def _started(asked: Wanted) -> None:
    """It is not in line any more: a job shows it from here on, or nothing was missing."""
    if asked in _waiting:
        _waiting.remove(asked)


def _sweep(folders: set[Path]) -> None:
    """Remove the whole-size partial files an arthouse stopped in a download left."""
    for folder in folders:
        try:
            left = [p for p in folder.iterdir() if _LEFT.fullmatch(p.name)
                    and time.time() - p.stat().st_mtime > LEFT_AFTER]
        except OSError:
            continue
        for path in left:
            logger.info("removing the partial download %s", path)
            try:
                path.unlink()
            except OSError as exc:
                logger.warning("could not remove %s: %s", path, exc)
