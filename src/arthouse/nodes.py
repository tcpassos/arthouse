"""Put a custom node in ComfyUI's `custom_nodes` folder, and have ComfyUI load it.

Only used when arthouse and ComfyUI see the same disk (`ARTHOUSE_COMFYUI_MODELS_DIR`):
`custom_nodes` is the folder beside `models`. A custom node is code that runs inside
ComfyUI, so the tools that call this run only after the person agreed to the
repository by name. The rules are here, not in a skill:

- https only, no credentials in the link, and git never prompts;
- the folder is named after the repository, and an existing folder is never replaced;
- a `ref` (commit, tag or branch) is checked out when given; a `subdir` takes only
  that folder of the repository, for a node kept beside other files;
- its `requirements.txt` goes to the Python that runs ComfyUI, when arthouse can tell
  which that is. When it cannot, the node is still placed and the report says so.

ComfyUI reads `custom_nodes` only when it starts. `restart` asks for that in the way
the machine offers: the command in `ARTHOUSE_COMFYUI_RESTART`, else ComfyUI-Manager
when ComfyUI has it, else nothing, and the report tells the person to restart it.
"""
from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

import httpx

GIT_TIMEOUT = 900
PIP_TIMEOUT = 1800
#: Longest `restart` waits for ComfyUI to finish what it is running.
QUEUE_WAIT = 1800.0
#: Pause between the two looks that must both find ComfyUI idle.
SETTLE = 10.0
#: How long a ComfyUI told to restart may take to stop answering, and then to be back.
GONE_WAIT = 60.0
BACK_WAIT = 600.0
_REF = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,199}")
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}")

Run = Callable[..., subprocess.CompletedProcess]


class NodeError(Exception):
    """A request that was refused or an install that failed. The message is for the user."""


#: A node with this file in its folder runs without its requirements.txt: comfyui-docker
#: does not install it when a pod starts.
NO_REQUIREMENTS = ".no-requirements"


@dataclass(frozen=True)
class Placed:
    name: str
    path: Path
    #: "none" (the node asks for nothing), "installed", or why they were not.
    requirements: str


def check_repo(url: str) -> str:
    """The repository link, when it may be cloned. Raises NodeError otherwise."""
    if not isinstance(url, str) or not url.strip():
        raise NodeError("give the repository's link")
    url = url.strip().rstrip("/")
    parts = urlsplit(url)
    if parts.scheme != "https" or not parts.hostname:
        raise NodeError("only https repository links are accepted")
    if parts.username or parts.password:
        raise NodeError("the link may not carry a user name or password")
    if parts.query or parts.fragment:
        raise NodeError("give the repository's own link, without ? or #")
    return url


def folder_name(url: str) -> str:
    """The folder a repository goes in: its last path segment, as git would name it."""
    name = urlsplit(url).path.rstrip("/").rsplit("/", 1)[-1].removesuffix(".git")
    if not _NAME.fullmatch(name):
        raise NodeError(f"'{name}' is not a usable folder name for a custom node")
    return name


def _check_ref(ref: str | None) -> str | None:
    if ref is None or not str(ref).strip():
        return None
    ref = str(ref).strip()
    if not _REF.fullmatch(ref) or ".." in ref:
        raise NodeError(f"'{ref}' is not a commit, tag or branch name")
    return ref


def _check_subdir(subdir: str | None) -> str | None:
    if subdir is None or not str(subdir).strip("/ "):
        return None
    subdir = str(subdir).strip().strip("/")
    if any(not _NAME.fullmatch(part) or part in (".", "..") for part in subdir.split("/")):
        raise NodeError(f"'{subdir}' is not a folder inside the repository")
    return subdir


def _git(run: Run, *args: str) -> None:
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_LFS_SKIP_SMUDGE": "1"}
    try:
        done = run(["git", *args], env=env, capture_output=True, text=True, timeout=GIT_TIMEOUT)
    except FileNotFoundError:
        raise NodeError("git is not installed on this machine") from None
    except subprocess.TimeoutExpired:
        raise NodeError("git took too long and was stopped") from None
    if done.returncode != 0:
        last = (done.stderr or done.stdout or "").strip().splitlines()[-1:] or ["no message"]
        if "could not read Username" in last[0]:
            raise NodeError("the repository was not found, or it is private")
        raise NodeError(f"git {args[0]} failed: {last[0][:300]}")


def install(url: str, root: Path, *, ref: str | None = None, subdir: str | None = None,
            python: Path | None = None, requirements: bool = True,
            run: Run = subprocess.run) -> Placed:
    """Clone `url` into `root` (ComfyUI's custom_nodes). Blocking; run it in a thread.
    Without `requirements`, the node's requirements.txt is not installed, now or when a
    pod starts (`NO_REQUIREMENTS`)."""
    url = check_repo(url)
    ref, subdir = _check_ref(ref), _check_subdir(subdir)
    name = folder_name(url)
    dest = root / name
    if dest.exists():
        raise NodeError(f"'{name}' already exists in custom_nodes; nothing was replaced")
    # Beside custom_nodes, not inside: ComfyUI would try to load a half-made folder.
    work = root.parent / f".arthouse-node-{uuid.uuid4().hex[:8]}"
    repo = work / "repo"
    try:
        work.mkdir(parents=True)
        if subdir is None:
            _git(run, "clone", "--quiet", "--recursive", url, str(repo))
            if ref:
                _git(run, "-C", str(repo), "checkout", "--quiet", ref)
            source = repo
        else:
            _git(run, "clone", "--quiet", "--filter=blob:none", "--no-checkout", url, str(repo))
            _git(run, "-C", str(repo), "sparse-checkout", "set", "--no-cone", f"/{subdir}/")
            _git(run, "-C", str(repo), "checkout", "--quiet", ref or "HEAD")
            source = repo / subdir
            if not source.is_dir():
                raise NodeError(f"the repository has no folder '{subdir}'"
                                + (f" at {ref}" if ref else ""))
        if not requirements:
            (source / NO_REQUIREMENTS).touch()
        if dest.exists():
            raise NodeError(f"'{name}' already exists in custom_nodes; nothing was replaced")
        os.rename(source, dest)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return Placed(name=name, path=dest, requirements=_requirements(dest, python, run)
                  if requirements else "left out: it runs with what ComfyUI has")


def _requirements(dest: Path, python: Path | None, run: Run) -> str:
    wanted = dest / "requirements.txt"
    if not wanted.is_file():
        return "none"
    if python is None:
        return ("not installed: arthouse could not tell which Python runs ComfyUI. Run "
                f"`pip install -r {wanted}` with that Python.")
    try:
        done = run([str(python), "-m", "pip", "install", "-r", str(wanted)],
                   capture_output=True, text=True, timeout=PIP_TIMEOUT)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"not installed: pip did not finish ({type(exc).__name__})"
    if done.returncode != 0:
        last = (done.stderr or done.stdout or "").strip().splitlines()[-1:] or ["no message"]
        return f"not installed: pip failed: {last[0][:300]}"
    return "installed"


def interpreter(argv: list[str] | None, comfy_root: Path, *,
                proc: Path = Path("/proc")) -> Path | None:
    """The Python that runs ComfyUI, or None when arthouse cannot tell.

    On Linux, the running process whose command line ends with the arguments ComfyUI
    reports (`/system_stats`): its virtual environment when it has one, else the
    program it was started as. Elsewhere, the usual places beside ComfyUI's folders."""
    found = _from_process(argv, proc) if argv else None
    if found is not None:
        return found
    for candidate in (".venv/bin/python", "venv/bin/python", ".venv/Scripts/python.exe",
                      "venv/Scripts/python.exe", "../python_embeded/python.exe"):
        path = (comfy_root / candidate)
        if path.is_file():
            return path.resolve()
    return None


def _from_process(argv: list[str], proc: Path) -> Path | None:
    wanted = [str(a).encode() for a in argv]
    try:
        entries = sorted(p for p in proc.iterdir() if p.name.isdigit())
    except OSError:
        return None
    for entry in entries:
        try:
            line = (entry / "cmdline").read_bytes().split(b"\0")[:-1]
            if len(line) <= len(wanted) or line[-len(wanted):] != wanted:
                continue
            env = dict(item.split(b"=", 1) for item in
                       (entry / "environ").read_bytes().split(b"\0") if b"=" in item)
            program = line[0].decode()
            venv = env.get(b"VIRTUAL_ENV", b"").decode()
            if venv and (Path(venv) / "bin" / "python").is_file():
                return Path(venv) / "bin" / "python"
            if "/" in program:
                path = Path(program)
                if not path.is_absolute():
                    path = Path(os.readlink(entry / "cwd")) / path
                return path if path.is_file() else None
            which = shutil.which(program, path=env.get(b"PATH", b"").decode() or None)
            return Path(which) if which else Path(os.readlink(entry / "exe"))
        except (OSError, ValueError):
            continue
    return None


def restart_way(command: str, has_manager: bool) -> str:
    """How `restart` would restart ComfyUI here, in words for the person."""
    if command:
        return "arthouse restarts ComfyUI when the install ends, once it is idle"
    if has_manager:
        return "arthouse asks ComfyUI-Manager to restart ComfyUI when the install ends"
    return "restart ComfyUI yourself afterwards: arthouse has no way to do it here"


def restart(base_url: str, headers: dict[str, str], command: str, *,
            transport: httpx.BaseTransport | None = None, run: Run = subprocess.run,
            wait: float = QUEUE_WAIT, sleep: Callable[[float], None] = time.sleep) -> str:
    """Restart ComfyUI so it loads new custom nodes. Blocking. Says what happened.

    Never interrupts work: waits for ComfyUI's queue to empty first, and gives up if it
    stays busy."""
    with httpx.Client(base_url=base_url, headers=headers, timeout=15.0,
                      transport=transport) as http:
        deadline = time.monotonic() + wait
        idle = False
        while True:
            try:
                queue = http.get("/api/queue").json()
                busy = len(queue.get("queue_running", [])) + len(queue.get("queue_pending", []))
            except (httpx.HTTPError, ValueError, AttributeError):
                busy = 0  # not answering: there is nothing to interrupt
            if not busy:
                # Idle twice in a row: whoever asked for the last result has had
                # time to collect it.
                if idle:
                    break
                idle = True
                sleep(SETTLE)
                continue
            idle = False
            if time.monotonic() >= deadline:
                return ("not restarted: ComfyUI was still working. Restart it when it is "
                        "done; the new nodes load then.")
            sleep(10.0)
        if command:
            try:
                done = run(shlex.split(command), capture_output=True, text=True, timeout=120)
            except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
                return f"not restarted: the restart command did not run ({type(exc).__name__})"
            if done.returncode != 0:
                return f"not restarted: the restart command ended with {done.returncode}"
            return "restarting"
        if has_manager(http):
            try:
                http.post("/api/manager/reboot", json={})
            except httpx.HTTPError:
                pass  # ComfyUI replaces itself before it answers
            return "restarting"
    return "not restarted: restart ComfyUI yourself; the new nodes load then."


def wait_restarted(base_url: str, headers: dict[str, str], *,
                   transport: httpx.BaseTransport | None = None,
                   sleep: Callable[[float], None] = time.sleep) -> str:
    """Wait for a ComfyUI that was told to restart to be back. Blocking. Says what happened.

    The old process may still answer for a moment, so it has to be seen gone first; a
    command that returns only once ComfyUI is back never shows that."""
    with httpx.Client(base_url=base_url, headers=headers, timeout=15.0,
                      transport=transport) as http:
        def answers() -> bool | None:
            """None when it cannot be told: a busy ComfyUI is slow, not gone."""
            try:
                return http.get("/api/system_stats").status_code == 200
            except httpx.ReadTimeout:
                return None
            except httpx.HTTPError:
                return False

        def seen(wanted: bool, limit: float) -> bool:
            deadline = time.monotonic() + limit
            while answers() is not wanted:
                if time.monotonic() >= deadline:
                    return False
                sleep(1.0)
            return True

        if not seen(False, GONE_WAIT):
            return ("restarted, or never stopped: ComfyUI answers. If it still lacks the new "
                    "nodes, restart it yourself.")
        if not seen(True, BACK_WAIT):
            return "not restarted: ComfyUI did not come back; its log says why"
    return "restarted"


def has_manager(http: httpx.Client) -> bool:
    try:
        return http.get("/api/manager/version").status_code == 200
    except httpx.HTTPError:
        return False
