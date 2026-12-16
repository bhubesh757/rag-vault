"""Background ingestion queue with job status.

In-process mode (default): a daemon thread pool consumes a ``queue.Queue``.
Redis mode (``REDIS_URL`` set and redis-py installed, or ``redis_url=``): jobs are
pushed to a Redis list and their status kept in Redis, so separate worker
processes can run :meth:`IngestQueue.work_forever`. Only documents (not server
paths) are accepted through the queue's payloads.
"""
from __future__ import annotations

import json
import os
import queue
import threading
import time
import uuid
from typing import Any, Callable

from .._optional import require
from ..log import get_logger
from ..models import Document, Job

log = get_logger("serving.worker")


class IngestQueue:
    """Submit ingestion jobs to run in the background and poll their status."""

    def __init__(self, pipeline: Any, workers: int = 1, redis_url: str | None = None,
                 list_key: str = "ragkit:ingest", on_done: Callable[[Job], None] | None = None,
                 start: bool = True) -> None:
        self.pipeline = pipeline
        self.on_done = on_done
        self.list_key = list_key
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._q: queue.Queue[tuple[str, dict[str, Any]]] = queue.Queue()
        self._threads: list[threading.Thread] = []
        url = redis_url if redis_url is not None else os.environ.get("REDIS_URL", "")
        self._redis = require("redis", "redis", "Redis ingest queue").Redis.from_url(url) if url else None
        self.backend = "redis" if self._redis is not None else "memory"
        if start:
            for i in range(max(1, workers)):
                t = threading.Thread(target=self.work_forever, name=f"ragkit-ingest-{i}", daemon=True)
                t.start()
                self._threads.append(t)

    # ------------------------------------------------------------ status store
    def _put(self, job: Job) -> None:
        if self._redis is not None:
            self._redis.set(f"{self.list_key}:job:{job.id}", job.model_dump_json(), ex=7 * 24 * 3600)
        else:
            with self._lock:
                self._jobs[job.id] = job

    def status(self, job_id: str) -> Job | None:
        """Current job record, or None for an unknown id."""
        if self._redis is not None:
            raw = self._redis.get(f"{self.list_key}:job:{job_id}")
            return Job.model_validate_json(raw) if raw else None
        with self._lock:
            j = self._jobs.get(job_id)
            return j.model_copy() if j else None

    # ------------------------------------------------------------ producer / consumer
    def submit(self, documents: list[Document | dict[str, Any]], namespace: str = "default",
               tenant: str | None = None) -> str:
        """Queue documents for ingestion into ``namespace`` for ``tenant``; returns the job id."""
        job = Job(id=uuid.uuid4().hex, tenant=tenant, created_at=time.time())
        payload = {"documents": [d.model_dump() if isinstance(d, Document) else dict(d) for d in documents],
                   "namespace": namespace, "tenant": tenant}
        self._put(job)
        if self._redis is not None:
            self._redis.lpush(self.list_key, json.dumps({"job_id": job.id, **payload}))
        else:
            self._q.put((job.id, payload))
        return job.id

    def _next(self, timeout: float) -> tuple[str, dict[str, Any]] | None:
        if self._redis is not None:
            item = self._redis.brpop(self.list_key, timeout=max(1, int(timeout)))
            if not item:
                return None
            data = json.loads(item[1])
            return data.pop("job_id"), data
        try:
            return self._q.get(timeout=timeout)
        except queue.Empty:
            return None

    def run_job(self, job_id: str, payload: dict[str, Any]) -> Job:
        """Execute one job synchronously and record its outcome."""
        job = self.status(job_id) or Job(id=job_id, tenant=payload.get("tenant"), created_at=time.time())
        job.status, job.started_at = "running", time.time()
        self._put(job)
        try:
            docs = [Document.model_validate(d) for d in payload["documents"]]
            rep = self.pipeline.ingest(docs, namespace=payload.get("namespace", "default"),
                                       tenant=payload.get("tenant"))
            job.status, job.result = "done", rep.model_dump()
        except Exception as exc:  # noqa: BLE001 - a failed job is reported, never crashes the worker
            log.warning("ingest job %s failed: %s", job_id, exc)
            job.status, job.error = "failed", f"{type(exc).__name__}: {exc}"
        job.finished_at = time.time()
        self._put(job)
        if self.on_done:
            try:
                self.on_done(job)
            except Exception as exc:  # noqa: BLE001
                log.warning("on_done hook failed: %s", exc)
        return job

    def work_forever(self, poll: float = 1.0, stop: threading.Event | None = None) -> None:
        """Consume jobs until ``stop`` is set (worker threads are daemons, so they end with the process)."""
        while stop is None or not stop.is_set():
            item = self._next(poll)
            if item is not None:
                self.run_job(*item)

    def wait(self, job_id: str, timeout: float = 30.0) -> Job | None:
        """Block until a job finishes (or ``timeout``); returns its record."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            j = self.status(job_id)
            if j is None or j.status in ("done", "failed"):
                return j
            time.sleep(0.02)
        return self.status(job_id)
