#!/usr/bin/env python3
"""Fast 0B mock-backend unit tests for audio_queue.py (runs in <1s, zero GPU needed)."""

import threading
import time
import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from audio_queue import PriorityAudioQueue, QueueFullError, SessionTrackerStore


class TestPriorityAudioQueue(unittest.TestCase):
    def test_p0_jumps_ahead_of_p1_with_bounded_fairness(self):
        order = []
        gate = threading.Event()

        def work(job):
            if job.payload.get("wait"):
                gate.wait(2.0)
            order.append(job.payload["name"])
            return {"decision": "accepted", "label": job.payload["name"]}

        q = PriorityAudioQueue(work, p0_max=16, p1_max=16, max_consecutive_p0=2, start_worker=True)
        try:
            # Occupy worker so subsequent items queue up deterministically
            j0, _, _ = q.submit("a", {"name": "blocker", "wait": True}, priority=1)
            time.sleep(0.05)
            q.submit("agent1", {"name": "p1_a"}, priority=1)
            q.submit("agent1", {"name": "p1_b"}, priority=1)
            q.submit("ui", {"name": "p0_1"}, priority=0)
            q.submit("ui", {"name": "p0_2"}, priority=0)
            q.submit("ui", {"name": "p0_3"}, priority=0)
            gate.set()
            deadline = time.time() + 3.0
            while q.metrics()["jobs_done"] < 6 and time.time() < deadline:
                time.sleep(0.02)
            # First two P0s run ahead of P1, then fairness dispatches 1 P1 before p0_3!
            self.assertEqual(order, ["blocker", "p0_1", "p0_2", "p1_a", "p0_3", "p1_b"])
        finally:
            q.stop()

    def test_partitioned_caps_p1_full_does_not_block_p0(self):
        gate = threading.Event()

        def work(job):
            gate.wait(2.0)
            return {"decision": "accepted"}

        q = PriorityAudioQueue(work, p0_max=2, p1_max=2, start_worker=True)
        try:
            q.submit("a", {}, priority=1)  # running
            time.sleep(0.05)
            q.submit("a", {}, priority=1)  # queued 1
            q.submit("a", {}, priority=1)  # queued 2
            with self.assertRaises(QueueFullError):
                q.submit("a", {}, priority=1)
            # P0 MUST still enqueue cleanly!
            j_p0, _, _ = q.submit("ui", {}, priority=0)
            self.assertEqual(j_p0.status, "queued")
            self.assertEqual(q.metrics()["dropped_429"], 1)
            gate.set()
        finally:
            q.stop()

    def test_p0_coalesces_stale_session_frames(self):
        gate = threading.Event()

        def work(job):
            if job.payload.get("block"):
                gate.wait(2.0)
            return {"ok": job.payload.get("seq")}

        q = PriorityAudioQueue(work, p0_max=4, p1_max=4, start_worker=True)
        try:
            q.submit("a", {"block": True}, priority=1)
            time.sleep(0.05)
            j1, _, _ = q.submit("ui", {"seq": 1}, priority=0, session_id="mic1")
            j2, _, _ = q.submit("ui", {"seq": 2}, priority=0, session_id="mic1")
            self.assertEqual(j1.status, "cancelled")
            self.assertEqual(j2.status, "queued")
            self.assertEqual(q.metrics()["jobs_coalesced"], 1)
            gate.set()
            j2.event.wait(2.0)
            self.assertEqual(j2.status, "done")
            self.assertEqual(j2.result["ok"], 2)
        finally:
            q.stop()

    def test_idempotency_and_caller_isolation(self):
        q = PriorityAudioQueue(lambda j: {"ok": True}, start_worker=True)
        try:
            j1, _, ded1 = q.submit("agentA", {}, priority=1, idempotency_key="k1")
            j2, _, ded2 = q.submit("agentA", {}, priority=1, idempotency_key="k1")
            self.assertFalse(ded1)
            self.assertTrue(ded2)
            self.assertEqual(j1.job_id, j2.job_id)
            # Caller B cannot read or cancel Caller A's job!
            self.assertIsNone(q.get_job(j1.job_id, "agentB"))
            self.assertIsNone(q.cancel_job(j1.job_id, "agentB"))
            self.assertIsNotNone(q.get_job(j1.job_id, "agentA"))
            self.assertEqual(q.list_jobs("agentB"), [])
        finally:
            q.stop()

    def test_deadline_expiry_and_terminal_only_eviction(self):
        gate = threading.Event()

        def work(job):
            if job.payload.get("block"):
                gate.wait(2.0)
            return {"decision": "abstained"}

        q = PriorityAudioQueue(work, max_ledger=2, start_worker=True)
        try:
            j_run, _, _ = q.submit("a", {"block": True}, priority=1)
            time.sleep(0.05)
            j_exp, _, _ = q.submit("a", {}, priority=1, timeout_s=0.05)
            time.sleep(0.10)
            gate.set()
            j_exp.event.wait(2.0)
            self.assertEqual(j_exp.status, "expired")
            # Submit 3 more done jobs and confirm active/recent never breaks ledger
            for _ in range(3):
                j, _, _ = q.submit("a", {}, priority=1)
                j.event.wait(2.0)
            m = q.metrics()
            self.assertLessEqual(m["ledger_size"], 2)
            self.assertEqual(m["jobs_expired"], 1)
            self.assertEqual(m["abstentions"], 4)
        finally:
            q.stop()

    def test_session_tracker_lru_isolation(self):
        created = []

        def mk():
            d = {"n": len(created)}
            created.append(d)
            return d

        store = SessionTrackerStore(mk, max_sessions=2, ttl_s=10.0)
        a = store.get("u1", "s1")
        b = store.get("u2", "s1")  # same session_id, different caller!
        self.assertIsNot(a, b)
        self.assertIs(store.get("u1", "s1"), a)
        # Stateless (None) always returns fresh instance
        s_none1 = store.get("a", None)
        s_none2 = store.get("a", None)
        self.assertIsNot(s_none1, s_none2)


if __name__ == "__main__":
    unittest.main()
