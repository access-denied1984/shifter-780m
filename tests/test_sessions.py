#!/usr/bin/env python3
"""Parked conversations (--session-slots), KV-format cache fingerprint and the stall watchdog.

SimWorker models what the real worker keeps: the recurrent state is the exact token sequence it has
consumed, and the KV cache is one entry per position. A state-only restore is only correct when the
KV below the snapshot position still holds that snapshot's tokens; the simulator checks it, so every
prepare() must leave the worker holding exactly the prompt."""

import json
import os
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import shifter_serve.engine as serve_engine  # noqa: E402

REAL_SLEEP = time.sleep


class SimWorker:
    def __init__(self, capacity=200000, kv_row_bytes=None, hang_on=None):
        self.capacity = capacity
        self.seq = []          # tokens the recurrent state has consumed
        self.kv = []           # token held at each KV position (may be stale beyond len(seq))
        self.snaps = {}
        self.fed = 0
        self.corrupt = []
        self.out = []
        self.hang_on = hang_on
        self.killed = threading.Event()
        hello = {"ready": True, "capacity": capacity, "spec_k": 0, "vision": False, "caps": {"force_token": True}}
        if kv_row_bytes is not None:
            hello["kv_row_bytes"] = kv_row_bytes
        self.out.append(json.dumps(hello) + "\n")
        self.stdin = self
        self.stdout = self

    # stdin
    def write(self, data):
        for line in data.splitlines():
            if line.strip():
                self.out.append(json.dumps(self.handle(json.loads(line))) + "\n")

    def flush(self):
        pass

    def close(self):
        pass

    # stdout
    def readline(self):
        if self.hang_on and self.out and '"hang"' in self.out[0]:
            self.killed.wait(30)
            return ""
        return self.out.pop(0) if self.out else ""

    def handle(self, r):
        op = r["op"]
        if op == "reset":
            self.seq = []
            return {"pos": 0}
        if op == "feed":
            ids = r["ids"]
            for t in ids:
                p = len(self.seq)
                self.kv[p:p + 1] = [t]
                self.seq.append(t)
            self.fed += len(ids)
            if self.hang_on:
                return {"hang": True}
            return {"pos": len(self.seq), "seconds": 0.0}
        if op == "snapshot":
            self.snaps[r["slot"]] = {"seq": list(self.seq),
                                    "kv": list(self.kv[:len(self.seq)]) if r.get("kv") else None}
            return {"ok": True, "pos": len(self.seq), "kv": bool(r.get("kv"))}
        if op == "restore":
            sn = self.snaps.get(r["slot"])
            if sn is None:
                return {"ok": False, "pos": len(self.seq)}
            if sn["kv"] is not None:
                self.kv[:len(sn["kv"])] = sn["kv"]
            elif self.kv[:len(sn["seq"])] != sn["seq"]:
                self.corrupt.append(r["slot"])
            self.seq = list(sn["seq"])
            return {"ok": True, "pos": len(self.seq)}
        if op == "free_snapshot":
            self.snaps.pop(r["slot"], None)
            return {"ok": True}
        if op == "too_long":
            return {"error": "context capacity exceeded"}
        return {"ok": True}

    def terminate(self):
        self.killed.set()

    def kill(self):
        self.killed.set()

    def wait(self, timeout=None):
        return 0


def make_engine(workers, **kw):
    it = iter(workers)
    with mock.patch.object(serve_engine.subprocess, "Popen", side_effect=lambda *a, **k: next(it)), \
         mock.patch.object(serve_engine, "model_fingerprint", return_value="fp"):
        return serve_engine.Engine("m", 200000, "engine", cache_dir="", spec_k=0, **kw)


SYS = list(range(1, 1001))  # shared system+tools prefix (pinned at sys_split)


def convo(tag, n):
    return SYS + [tag * 100000 + i for i in range(n)]


class SessionTest(unittest.TestCase):
    def prepare(self, e, w, prompt, split=None):
        w.fed = 0
        e.prepare(prompt, split=split, sys_split=len(SYS))
        self.assertEqual(w.seq, prompt)
        self.assertEqual(w.kv[:len(prompt)], prompt)
        self.assertEqual(w.corrupt, [])
        return w.fed

    def generate(self, e, w, toks):
        # as Engine.generate: consumed tokens extend the live sequence
        for t in toks:
            w.handle({"op": "feed", "ids": [t]})
            e.tokens.append(t)

    def alternate(self, slots):
        w = SimWorker()
        e = make_engine([w], session_slots=slots)
        a, b = convo(1, 6000), convo(2, 5000)
        costs = []
        for turn in range(3):
            for tag, c in (("a", a), ("b", b)):
                costs.append(self.prepare(e, w, c + [9], split=len(c)))
                reply = [tag == "a" and 7 or 8] * 50
                self.generate(e, w, reply)
                c += [9] + reply + [5]  # next prompt: previous prompt + reply + new user turn
        return costs

    def test_off_by_default_prefills_every_switch(self):
        costs = self.alternate(0)
        self.assertTrue(all(c > 5000 for c in costs[2:]), costs)

    def test_parked_conversations_resume(self):
        costs = self.alternate(1)
        self.assertTrue(all(c < 60 for c in costs[2:]), costs)

    def test_resume_from_checkpoint_when_reply_rerenders(self):
        w = SimWorker()
        e = make_engine([w], session_slots=1)
        a, b = convo(1, 4000), convo(2, 4000)
        self.prepare(e, w, a + [9], split=len(a))
        self.generate(e, w, [7] * 30)
        self.prepare(e, w, b + [9], split=len(b))
        # the client re-renders A's reply differently: only the prompt up to its split matches
        cost = self.prepare(e, w, a + [9] + [6] * 40 + [5])
        self.assertEqual(cost, 42)  # [9] + 40 re-rendered reply tokens + [5], after A's split

    def test_lru_eviction_and_short_conversations(self):
        w = SimWorker()
        e = make_engine([w], session_slots=1)
        a, b, c = convo(1, 3000), convo(2, 3000), convo(3, 3000)
        for x in (a, b, c):
            self.prepare(e, w, x + [9], split=len(x))
        self.assertEqual([r["tokens"] for r in e.sessions.values()], [b + [9]])  # a evicted, b parked
        self.assertLess(self.prepare(e, w, b + [9, 1]), 10)     # b resumes, c is parked
        self.assertGreater(self.prepare(e, w, a + [9, 1]), 3000)  # a was evicted: full prefill
        self.assertEqual([r["tokens"] for r in e.sessions.values()], [b + [9, 1]])  # c evicted (LRU)
        short = SYS + [42] * 100
        self.prepare(e, w, short + [9], split=len(short))
        self.prepare(e, w, a + [9, 1, 2])
        self.assertTrue(all(len(r["tokens"]) >= serve_engine.SESSION_MIN_TOKENS for r in e.sessions.values()))

    def test_low_memory_skips_parking(self):
        w = SimWorker()
        e = make_engine([w], session_slots=1)
        a, b = convo(1, 3000), convo(2, 3000)
        self.prepare(e, w, a + [9], split=len(a))
        with mock.patch.object(serve_engine, "_mem_available_mib", return_value=200.0):
            self.prepare(e, w, b + [9], split=len(b))
        self.assertEqual(e.sessions, {})

    def test_worker_restart_drops_sessions(self):
        w1, w2 = SimWorker(), SimWorker()
        e = make_engine([w1, w2], session_slots=1)
        a, b = convo(1, 3000), convo(2, 3000)
        self.prepare(e, w1, a + [9], split=len(a))
        self.prepare(e, w1, b + [9], split=len(b))
        self.assertEqual(len(e.sessions), 1)
        with mock.patch.object(serve_engine.subprocess, "Popen", return_value=w2):
            e._recover("test")
        self.assertEqual(e.sessions, {})
        self.assertGreater(self.prepare(e, w2, a + [9, 1]), 3000)


class KvFormatTest(unittest.TestCase):
    def test_q8_engine_gets_its_own_fingerprint(self):
        fp16 = make_engine([SimWorker()]).model_fp
        old = make_engine([SimWorker(kv_row_bytes=512)]).model_fp
        q8 = make_engine([SimWorker(kv_row_bytes=272)]).model_fp
        self.assertEqual(fp16, old)   # FP16 caches written before this change stay valid
        self.assertNotEqual(q8, fp16)

    def test_model_fingerprint_ignores_path_and_mtime_and_detects_file_edit(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = os.path.join(tmp, "a.gguf")
            b = os.path.join(tmp, "b.gguf")
            with open(a, "wb") as f:
                f.write(b"weights-1")
            fp = serve_engine.model_fingerprint(a)
            os.utime(a, (1000000000, 1000000000))
            self.assertEqual(serve_engine.model_fingerprint(a), fp)
            with open(b, "wb") as f:
                f.write(b"weights-1")
            self.assertEqual(serve_engine.model_fingerprint(b), fp)
            with open(a, "wb") as f:
                f.write(b"weights-2")
            self.assertNotEqual(serve_engine.model_fingerprint(a), fp)

    def test_prefix_key_identifies_model_and_token_sequence(self):
        key = serve_engine.prefix_key("fp", [1, 2, 3])
        self.assertEqual(serve_engine.prefix_key("fp", [1, 2, 3]), key)
        self.assertNotEqual(serve_engine.prefix_key("other", [1, 2, 3]), key)
        self.assertNotEqual(serve_engine.prefix_key("fp", [1, 2, 4]), key)
        self.assertNotEqual(serve_engine.prefix_key("fp", [12, 3]), key)
        self.assertNotEqual(serve_engine.prefix_key("fp", [1, 23]), serve_engine.prefix_key("fp", [12, 3]))


class WatchdogTest(unittest.TestCase):
    def test_stalled_worker_is_killed_and_replaced(self):
        hung, fresh = SimWorker(hang_on=True), SimWorker()
        with mock.patch.object(serve_engine.time, "sleep", lambda s: REAL_SLEEP(0.01)):
            e = make_engine([hung, fresh], stall_timeout=0.2)
            t0 = time.monotonic()
            with mock.patch.object(serve_engine.subprocess, "Popen", return_value=fresh):
                with self.assertRaises(serve_engine.WorkerFailure):
                    e.call(op="feed", ids=[1, 2])
        self.assertTrue(hung.killed.is_set())
        self.assertLess(time.monotonic() - t0, 5)
        self.assertIs(e.p, fresh)
        self.assertEqual(e.call(op="feed", ids=[3])["pos"], 1)

    def test_off_by_default(self):
        e = make_engine([SimWorker()])
        self.assertEqual(e.stall_timeout, 0.0)

    def test_rejected_request_does_not_leave_the_worker_busy(self):
        # An input error (e.g. a prompt longer than the context) is a reply: the idle worker that sent
        # it must not be killed by the watchdog once the stall timeout has passed.
        w = SimWorker()
        with mock.patch.object(serve_engine.time, "sleep", lambda s: REAL_SLEEP(0.01)):
            e = make_engine([w], stall_timeout=0.2)
            with self.assertRaises(serve_engine.WorkerInputError):
                e.call(op="too_long")
            REAL_SLEEP(0.6)
        self.assertFalse(w.killed.is_set())
        self.assertIs(e.p, w)
        self.assertIsNone(e._busy_since)


if __name__ == "__main__":
    unittest.main()
