"""Background work for the app: one job at a time, so the CPU is not shared by two transcriptions."""

from __future__ import annotations

import queue
import threading
import time
import traceback
from dataclasses import asdict, dataclass, field
from typing import Callable, Optional

from .. import models, paths
from ..session import require_valid_session
from ..transcribe import TranscribeOptions, transcribe_session


@dataclass
class Job:
    id: str
    kind: str  # "transcribe" or "models"
    session_id: Optional[str] = None
    state: str = "queued"  # queued, running, done, error
    stage: str = "Waiting"
    progress: float = 0.0
    error: Optional[str] = None
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    options: dict = field(default_factory=dict)

    def public(self) -> dict:
        data = asdict(self)
        data.pop("options", None)
        return data


class JobManager:
    def __init__(self, transcribe: Callable = transcribe_session, fetch: Callable = models.fetch_models) -> None:
        self._transcribe = transcribe
        self._fetch = fetch
        self._jobs: dict[str, Job] = {}
        self._queue: "queue.Queue[Job]" = queue.Queue()
        self._lock = threading.Lock()
        self._counter = 0
        threading.Thread(target=self._worker, name="chronicle-jobs", daemon=True).start()

    # -- submitting -------------------------------------------------------
    def _add(self, job: Job) -> Job:
        with self._lock:
            self._jobs[job.id] = job
        self._queue.put(job)
        return job

    def _next_id(self) -> str:
        with self._lock:
            self._counter += 1
            return f"job{self._counter}"

    def active_for(self, session_id: str) -> Optional[Job]:
        with self._lock:
            for job in reversed(list(self._jobs.values())):
                if job.session_id == session_id and job.state in ("queued", "running"):
                    return job
        return None

    def latest_for(self, session_id: str) -> Optional[Job]:
        with self._lock:
            for job in reversed(list(self._jobs.values())):
                if job.session_id == session_id:
                    return job
        return None

    def models_job(self) -> Optional[Job]:
        with self._lock:
            for job in reversed(list(self._jobs.values())):
                if job.kind == "models":
                    return job
        return None

    def transcribe(self, session_id: str, speakers: Optional[int] = None) -> Job:
        existing = self.active_for(session_id)
        if existing:
            return existing
        return self._add(Job(self._next_id(), "transcribe", session_id, options={"speakers": speakers}))

    def download_models(self) -> Job:
        current = self.models_job()
        if current and current.state in ("queued", "running"):
            return current
        return self._add(Job(self._next_id(), "models", stage="Waiting to download"))

    def get(self, job_id: str) -> Optional[Job]:
        with self._lock:
            return self._jobs.get(job_id)

    # -- running ----------------------------------------------------------
    def _worker(self) -> None:
        while True:
            job = self._queue.get()
            job.state, job.started_at = "running", time.time()
            try:
                if job.kind == "transcribe":
                    self._run_transcribe(job)
                else:
                    self._run_models(job)
                job.state, job.progress, job.stage = "done", 1.0, "Done"
            except Exception as exc:  # report anything to the page instead of dying
                job.state, job.error = "error", str(exc) or exc.__class__.__name__
                job.stage = "Stopped"
                traceback.print_exc()
            finally:
                job.finished_at = time.time()

    def _run_transcribe(self, job: Job) -> None:
        manifest = require_valid_session(job.session_id)
        options = TranscribeOptions(speakers=job.options.get("speakers"), force=True)

        def stage(name: str) -> None:
            job.stage = name

        def progress(done: float, total: float) -> None:
            job.progress = min(0.99, done / total) if total else 0.0

        self._transcribe(manifest, options, progress=progress, on_stage=stage)

    def _run_models(self, job: Job) -> None:
        sizes = {spec.key: spec.size_mb * 1_000_000 for spec in models.ALL_MODELS}
        total = sum(sizes.values())
        finished: dict[str, int] = {}

        def progress(spec: models.ModelSpec, done: int, size: Optional[int]) -> None:
            job.stage = f"Downloading {spec.description}"
            finished[spec.key] = done
            job.progress = min(0.99, sum(finished.values()) / total)

        self._fetch(paths.models_root(), progress=progress)
