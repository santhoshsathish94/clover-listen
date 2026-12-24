#!/usr/bin/env python3
"""
Single-worker priority queue for Clover Wildlife Listener (NatureLM-audio + MIT/AST).

Design guarantees (from Clover Team Reviewer audit):
  - Partitioned queue caps (P0_MAX=16 for live phone UI, P1_MAX=48 for batch agents)
    so agent bursts can never HTTP-429 live interactive listeners.
  - Bounded fairness (after K=3 consecutive P0 dispatches, pop 1 waiting P1)
    so batch agents never starve under continuous mic traffic.
  - Latest-wins coalescing for P0 frames sharing (caller_id, session_id).
  - Pre-enqueue threading.Event, deadline expiry, DELETE cancellation, idempotency_key.
  - Caller-scoped job lookup/listing (no cross-caller enumeration).
  - Terminal-only eviction at max_ledger so active queued/running jobs are never dropped.
  - Single-writer in-memory ledger + per-session LRU tracker mutated strictly on the worker thread.
"""

from __future__ import annotations

import heapq
import threading
import time
import uuid
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

TERMINAL_STATES = {"done", "error", "cancelled", "expired"}


class QueueFullError(Exception):
    def __init__(self, priority: int, cap: int, retry_after_s: int = 2):
        super().__init__(f"Priority P{priority} queue full ({cap})")
        self.priority = priority
        self.cap = cap
        self.retry_after_s = retry_after_s


@dataclass
class AudioJob:
    job_id: str
    caller_id: str
    priority: int  # 0 = live UI (P0), 1 = agent/batch (P1)
    payload: dict[str, Any]
    session_id: Optional[str] = None
    idempotency_key: Optional[str] = None
    deadline_at: float = 0.0
    status: str = "queued"  # queued | running | done | error | cancelled | expired
    created_at: float = field(default_factory=time.time)
    started_at: float = 0.0
    finished_at: float = 0.0
    cancelled: bool = False
    result: Optional[dict[str, Any]] = None
    error: Optional[dict[str, Any]] = None
    event: threading.Event = field(default_factory=threading.Event, repr=False)

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "priority": self.priority,
            "status": self.status,
            "created_at": round(self.created_at, 3),
            "started_at": round(self.started_at, 3) if self.started_at else None,
            "finished_at": round(self.finished_at, 3) if self.finished_at else None,
            "result": self.result,
            "error": self.error,
        }


class SessionTrackerStore:
    """Thread-safe bounded LRU+TTL store keyed by (caller_id, session_id)."""

    def __init__(self, factory: Callable[[], Any], max_sessions: int = 64, ttl_s: float = 1800.0):
        self._factory = factory
        self._max = max_sessions
        self._ttl_s = ttl_s
        self._items: OrderedDict[tuple[str, str], tuple[float, Any]] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, caller_id: str, session_id: Optional[str]) -> Any:
        if not session_id:
            return self._factory()
        now = time.time()
        with self._lock:
            expired = [k for k, (ts, _) in self._items.items() if now - ts > self._ttl_s]
            for k in expired:
                self._items.pop(k, None)
            key = (caller_id, session_id[:64])
            if key in self._items:
                _, obj = self._items.pop(key)
                self._items[key] = (now, obj)
                return obj
            if len(self._items) >= self._max:
                self._items.popitem(last=False)
            obj = self._factory()
            self._items[key] = (now, obj)
            return obj

    def reset_key(self, caller_id: str, session_id: Optional[str] = None):
        with self._lock:
            if session_id is None:
                for k in [k for k in self._items if k[0] == caller_id]:
                    self._items.pop(k, None)
            else:
                self._items.pop((caller_id, session_id[:64]), None)

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)


class PriorityAudioQueue:
    def __init__(
        self,
        worker_fn: Callable[[AudioJob], dict[str, Any]],
        *,
        p0_max: int = 16,
        p1_max: int = 48,
        max_consecutive_p0: int = 3,
        max_ledger: int = 500,
        result_ttl_s: float = 1800.0,
        default_timeout_s: float = 30.0,
        start_worker: bool = True,
    ):
        self._worker_fn = worker_fn
        self._p0_max = p0_max
        self._p1_max = p1_max
        self._k_fair = max_consecutive_p0
        self._max_ledger = max_ledger
        self._result_ttl_s = result_ttl_s
        self._default_timeout_s = default_timeout_s

        self._cv = threading.Condition()
        self._p0: list[tuple[int, AudioJob]] = []
        self._p1: list[tuple[int, AudioJob]] = []
        self._p0_latest: dict[tuple[str, str], AudioJob] = {}
        self._seq = 0
        self._consec_p0 = 0
        self._jobs: dict[str, AudioJob] = {}
        self._idem: dict[tuple[str, str], str] = {}
        self._stop = False

        # Telemetry
        self._latencies_ms: deque[float] = deque(maxlen=200)
        self._queue_waits_ms: deque[float] = deque(maxlen=200)
        self._jobs_done = 0
        self._jobs_error = 0
        self._jobs_cancelled = 0
        self._jobs_expired = 0
        self._jobs_coalesced = 0
        self._dropped_429 = 0
        self._abstentions = 0
        self._running_job_id: Optional[str] = None

        self._thread: Optional[threading.Thread] = None
        if start_worker:
            self.start()

    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._stop = False
        self._thread = threading.Thread(target=self._run_loop, name="clover-audio-worker", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 2.0):
        with self._cv:
            self._stop = True
            self._cv.notify_all()
        if self._thread:
            self._thread.join(timeout=timeout)

    def _release_p0_latest_locked(self, job: AudioJob):
        if job.priority == 0 and job.session_id:
            sk = (job.caller_id, job.session_id)
            if self._p0_latest.get(sk) is job:
                self._p0_latest.pop(sk, None)

    def _evict_terminal_locked(self, reserve: int = 0):
        now = time.time()
        stale = [jid for jid, j in self._jobs.items() if j.status in TERMINAL_STATES and now - j.finished_at > self._result_ttl_s]
        for jid in stale:
            j = self._jobs.pop(jid)
            self._release_p0_latest_locked(j)
            if j.idempotency_key:
                self._idem.pop((j.caller_id, j.idempotency_key), None)
        cap = max(0, self._max_ledger - reserve)
        if len(self._jobs) > cap:
            term = sorted(
                (j for j in self._jobs.values() if j.status in TERMINAL_STATES),
                key=lambda x: x.finished_at,
            )
            need = len(self._jobs) - cap
            for j in term[:need]:
                self._jobs.pop(j.job_id, None)
                self._release_p0_latest_locked(j)
                if j.idempotency_key:
                    self._idem.pop((j.caller_id, j.idempotency_key), None)

    def submit(
        self,
        caller_id: str,
        payload: dict[str, Any],
        *,
        priority: int = 1,
        session_id: Optional[str] = None,
        idempotency_key: Optional[str] = None,
        timeout_s: Optional[float] = None,
    ) -> tuple[AudioJob, int, bool]:
        """Enqueue a job. Returns (job, queue_position, was_deduped)."""
        prio = 0 if priority == 0 else 1
        eff_timeout = self._default_timeout_s if timeout_s is None else max(0.05, float(timeout_s))
        now = time.time()

        with self._cv:
            self._evict_terminal_locked(reserve=1)

            if idempotency_key:
                existing_id = self._idem.get((caller_id, idempotency_key))
                if existing_id and existing_id in self._jobs:
                    return self._jobs[existing_id], 0, True

            # P0 coalescing: max 1 queued frame per live (caller_id, session_id) — latest wins!
            if prio == 0 and session_id:
                skey = (caller_id, session_id[:64])
                prev = self._p0_latest.get(skey)
                if prev is not None and prev.status == "queued" and not prev.cancelled:
                    prev.cancelled = True
                    prev.status = "cancelled"
                    prev.payload = {}
                    prev.finished_at = now
                    prev.error = {"code": "CANCELLED", "message": "Superseded by newer mic frame", "retryable": False}
                    prev.event.set()
                    self._jobs_coalesced += 1
                    self._jobs_cancelled += 1

            # Partitioned caps (count live non-cancelled queued items only)
            if prio == 0:
                live_p0 = sum(1 for _, j in self._p0 if j.status == "queued" and not j.cancelled)
                if live_p0 >= self._p0_max:
                    self._dropped_429 += 1
                    raise QueueFullError(0, self._p0_max, retry_after_s=1)
            else:
                live_p1 = sum(1 for _, j in self._p1 if j.status == "queued" and not j.cancelled)
                if live_p1 >= self._p1_max:
                    self._dropped_429 += 1
                    raise QueueFullError(1, self._p1_max, retry_after_s=3)

            self._seq += 1
            job = AudioJob(
                job_id=uuid.uuid4().hex[:16],
                caller_id=caller_id,
                priority=prio,
                payload=payload,
                session_id=session_id[:64] if session_id else None,
                idempotency_key=idempotency_key[:80] if idempotency_key else None,
                deadline_at=now + eff_timeout,
            )
            self._jobs[job.job_id] = job
            if job.idempotency_key:
                self._idem[(caller_id, job.idempotency_key)] = job.job_id
            if prio == 0:
                heapq.heappush(self._p0, (self._seq, job))
                if job.session_id:
                    self._p0_latest[(caller_id, job.session_id)] = job
                pos = sum(1 for _, j in self._p0 if j.status == "queued" and not j.cancelled)
            else:
                heapq.heappush(self._p1, (self._seq, job))
                pos = sum(1 for _, j in self._p1 if j.status == "queued" and not j.cancelled)

            self._cv.notify()
            return job, pos, False

    def get_job(self, job_id: str, caller_id: str) -> Optional[AudioJob]:
        with self._cv:
            j = self._jobs.get(job_id)
            if j is None or j.caller_id != caller_id:
                return None
            return j

    def list_jobs(self, caller_id: str, status: Optional[str] = None, limit: int = 50) -> list[dict[str, Any]]:
        with self._cv:
            rows = [j for j in self._jobs.values() if j.caller_id == caller_id and (status is None or j.status == status)]
            rows.sort(key=lambda x: x.created_at, reverse=True)
            return [j.to_public_dict() for j in rows[:limit]]

    def cancel_job(self, job_id: str, caller_id: str) -> Optional[AudioJob]:
        with self._cv:
            j = self._jobs.get(job_id)
            if j is None or j.caller_id != caller_id:
                return None
            if j.status == "queued":
                j.cancelled = True
                j.status = "cancelled"
                j.payload = {}
                j.finished_at = time.time()
                self._release_p0_latest_locked(j)
                j.error = {"code": "CANCELLED", "message": "Cancelled by caller", "retryable": False}
                j.event.set()
                self._jobs_cancelled += 1
            elif j.status == "running":
                j.cancelled = True
            return j

    def _pop_next_locked(self) -> Optional[AudioJob]:
        def _clean(heap: list[tuple[int, AudioJob]]) -> bool:
            while heap and (heap[0][1].cancelled or heap[0][1].status != "queued"):
                heapq.heappop(heap)
            return bool(heap)

        has_p0 = _clean(self._p0)
        has_p1 = _clean(self._p1)
        if not has_p0 and not has_p1:
            return None

        # Bounded fairness: after K consecutive P0 dispatches, pop 1 waiting P1!
        if has_p1 and (not has_p0 or self._consec_p0 >= self._k_fair):
            _, job = heapq.heappop(self._p1)
            self._consec_p0 = 0
            return job
        _, job = heapq.heappop(self._p0)
        self._consec_p0 += 1
        return job

    def _run_loop(self):
        while True:
            with self._cv:
                job = None
                while not self._stop:
                    job = self._pop_next_locked()
                    if job is not None:
                        break
                    self._cv.wait(timeout=0.5)
                if self._stop and job is None:
                    return
                now = time.time()
                if job.deadline_at and now > job.deadline_at:
                    job.status = "expired"
                    job.payload = {}
                    job.finished_at = now
                    self._release_p0_latest_locked(job)
                    job.error = {"code": "TIMEOUT", "message": "Job deadline expired before dispatch", "retryable": True}
                    self._jobs_expired += 1
                    job.event.set()
                    continue
                job.status = "running"
                job.started_at = now
                self._running_job_id = job.job_id
                wait_ms = (now - job.created_at) * 1000.0

            # Execute strictly outside the queue lock!
            try:
                res = self._worker_fn(job)
                done_at = time.time()
                exec_ms = (done_at - job.started_at) * 1000.0
                if isinstance(res, dict):
                    res.setdefault("timing", {})
                    res["timing"]["queue_wait_ms"] = round(wait_ms, 1)
                    res["timing"]["exec_ms"] = round(exec_ms, 1)
                with self._cv:
                    job.payload = {}
                    job.result = res
                    job.status = "done"
                    job.finished_at = done_at
                    self._jobs_done += 1
                    self._queue_waits_ms.append(wait_ms)
                    self._latencies_ms.append(exec_ms)
                    if isinstance(res, dict) and res.get("decision") == "abstained":
                        self._abstentions += 1
                    self._release_p0_latest_locked(job)
                    self._running_job_id = None
                    job.event.set()
            except Exception as e:
                done_at = time.time()
                code = "GPU_OOM" if "out of memory" in str(e).lower() else "INTERNAL_ERROR"
                with self._cv:
                    job.payload = {}
                    job.status = "error"
                    job.finished_at = done_at
                    self._release_p0_latest_locked(job)
                    job.error = {"code": code, "message": "Audio worker failed", "retryable": (code != "GPU_OOM")}
                    self._jobs_error += 1
                    self._running_job_id = None
                    job.event.set()

    @staticmethod
    def _pct(vals: deque[float], q: float) -> float:
        if not vals:
            return 0.0
        s = sorted(vals)
        idx = min(len(s) - 1, max(0, int(round((len(s) - 1) * q))))
        return round(s[idx], 1)

    def metrics(self) -> dict[str, Any]:
        with self._cv:
            p0_q = sum(1 for _, j in self._p0 if j.status == "queued" and not j.cancelled)
            p1_q = sum(1 for _, j in self._p1 if j.status == "queued" and not j.cancelled)
            return {
                "p0_queued": p0_q,
                "p1_queued": p1_q,
                "p0_cap": self._p0_max,
                "p1_cap": self._p1_max,
                "queue_depth": p0_q + p1_q,
                "running": self._running_job_id is not None,
                "ledger_size": len(self._jobs),
                "jobs_done": self._jobs_done,
                "jobs_error": self._jobs_error,
                "jobs_cancelled": self._jobs_cancelled,
                "jobs_expired": self._jobs_expired,
                "jobs_coalesced": self._jobs_coalesced,
                "dropped_429": self._dropped_429,
                "abstentions": self._abstentions,
                "queue_wait_p50_ms": self._pct(self._queue_waits_ms, 0.50),
                "queue_wait_p95_ms": self._pct(self._queue_waits_ms, 0.95),
                "exec_p50_ms": self._pct(self._latencies_ms, 0.50),
                "exec_p95_ms": self._pct(self._latencies_ms, 0.95),
            }
