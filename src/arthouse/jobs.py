"""Work that outlasts a tool call: an install of several large files, say.

A tool starts a job and answers at once; `check_environment` reports the jobs. They
live in memory only: what a job installed stays on the disk, and asking again after
arthouse restarts goes on with what is still missing.
"""
from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)
#: A finished job is still reported for this long.
KEEP = 3600.0
#: What the keys of downloads and installs start with; a scene, say, is another job.
INSTALLS = ("file:", "package:", "addon:", "node:")
_lock = threading.Lock()
_jobs: dict[str, Job] = {}


@dataclass
class Job:
    key: str
    title: str
    status: str = "running"          # running | done | failed
    doing: str | None = None
    done: list[dict[str, Any]] = field(default_factory=list)
    started: float = field(default_factory=time.time)
    finished: float | None = None
    #: What to do when it ends, which a later call may still change.
    then: dict[str, Any] = field(default_factory=dict)
    #: Reported for as long as arthouse runs, not only for `KEEP`: nobody waited for it.
    keep: bool = False
    #: Its end was already told to the chat (`ended_installs`).
    told: bool = False

    def step(self, doing: str) -> None:
        self.doing = doing

    def note(self, **result: Any) -> None:
        self.done.append(result)

    def report(self) -> dict[str, Any]:
        out: dict[str, Any] = {"what": self.title, "status": self.status}
        if self.status == "running":
            out["doing"] = self.doing
            out["minutes"] = round((time.time() - self.started) / 60, 1)
        out["done"] = list(self.done)
        return out


def start(key: str, title: str, work: Callable[[Job], None], *,
          then: dict[str, Any] | None = None) -> Job:
    """Run `work(job)` in a thread. One job per key at a time: a running one is returned."""
    with _lock:
        current = _jobs.get(key)
        if current is not None and current.status == "running":
            return current
        job = _jobs[key] = Job(key=key, title=title, then=dict(then or {}))

    def run() -> None:
        try:
            work(job)
            job.status = "failed" if any(r.get("failed") for r in job.done) else "done"
        except Exception as exc:  # the job's own steps report what they expect
            logger.exception("job %s failed", key)
            job.note(failed=f"{type(exc).__name__}: {exc}")
            job.status = "failed"
        finally:
            job.doing, job.finished = None, time.time()

    threading.Thread(target=run, name=f"arthouse-job-{key}", daemon=True).start()
    return job


def forget(key: str) -> None:
    """Drop a job whose end was already told."""
    with _lock:
        _jobs.pop(key, None)


def get(key: str) -> Job | None:
    return _jobs.get(key)


def running(prefix: str, but: str | None = None) -> bool:
    """Whether a job whose key starts with `prefix` (and not with `but`) is running."""
    with _lock:
        return any(k.startswith(prefix) and not (but and k.startswith(but))
                   and j.status == "running" for k, j in _jobs.items())


def installs() -> list[Job]:
    """The downloads and installs running now."""
    with _lock:
        return [j for k, j in _jobs.items() if k.startswith(INSTALLS) and j.status == "running"]


def ended_installs() -> list[Job]:
    """The downloads and installs that ended and whose end nobody was told yet."""
    with _lock:
        return [j for k, j in _jobs.items()
                if k.startswith(INSTALLS) and j.status != "running" and not j.told]


def reports() -> list[dict[str, Any]]:
    """Every running job, and those that ended within `KEEP` or are kept."""
    now = time.time()
    with _lock:
        for key in [k for k, j in _jobs.items() if j.finished and not j.keep
                    and now - j.finished > KEEP]:
            del _jobs[key]
        return [job.report() for job in _jobs.values()]
