#!/usr/bin/env python3
"""Worker recovery and streaming error tests for serve.py."""

import io
import json
import os
import subprocess
import sys
import threading
import types
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import compaction  # noqa: E402
import shifter_serve.engine as serve_engine  # noqa: E402
import shifter_serve.generation as serve_generation  # noqa: E402
import shifter_serve.http_api as serve_http_api  # noqa: E402

HELLO = {"ready": True, "capacity": 4096, "spec_k": 0, "vision": False, "caps": {"force_token": True}}
DEVICE_LOST = "vkQueueSubmit failed: VkResult -4"  # src/vk.cpp check(VkResult)


def protocol_reply(op):
    """A reply that matches src/serve.cpp for this operation."""
    return {
        "reset": {"pos": 0},
        "snapshot": {"ok": True, "pos": 0, "kv": True},
        "restore": {"ok": True, "pos": 0},
        "save_snapshot": {"ok": True},
        "load_snapshot": {"ok": True},
        "free_snapshot": {"ok": True},
        "feed": {"pos": 0, "seconds": 0.0},
        "begin": {"ok": True},
        "next": {"tok": 1, "consumed": False, "pos": 1},
        "next_spec": {"toks": [1], "consumed": [False], "pos": 1, "drafted": 1, "accepted": 1},
    }.get(op, {"ok": True})


class FakeStdout:
    def __init__(self, proc):
        self.proc = proc

    def readline(self):
        if self.proc.stdout_closed or self.proc.terminated:
            return ""
        if self.proc.lines:
            return self.proc.lines.pop(0)
        return ""

    def close(self):
        self.proc.stdout_closed = True


class FakeStdin:
    def __init__(self, proc):
        self.proc = proc

    def write(self, data):
        if self.proc.stdin_closed:
            raise BrokenPipeError("engine stdin closed")
        self.proc.buffer += data
        while "\n" in self.proc.buffer:
            line, self.proc.buffer = self.proc.buffer.split("\n", 1)
            self.proc.requests.append(json.loads(line))
            self.proc.reply()

    def flush(self):
        pass

    def close(self):
        self.proc.stdin_closed = True


class FakeProcess:
    """Scripted worker subprocess: one scripted reply per request line."""

    def __init__(self, script=(), hello=HELLO, ignores_terminate=False, ignores_kill=False):
        self.script = list(script)
        self.lines = []
        self.requests = []
        self.buffer = ""
        self.terminated = False
        self.killed = False
        self.ignores_terminate = ignores_terminate
        self.ignores_kill = ignores_kill
        self.stdin_closed = False
        self.stdout_closed = False
        self.stdin = FakeStdin(self)
        self.stdout = FakeStdout(self)
        self.lines.append(json.dumps(hello) + "\n")

    def reply(self):
        op = self.requests[-1].get("op") if self.requests else None
        self._enqueue(self.script.pop(0) if self.script else protocol_reply(op))

    def _enqueue(self, item):
        if item == "__eof__":
            self.terminated = True
        elif isinstance(item, str):
            self.lines.append(item + "\n")
        elif isinstance(item, list):
            for sub in item:
                self._enqueue(sub)
        else:
            self.lines.append(json.dumps(item) + "\n")

    def terminate(self):
        if not self.ignores_terminate:
            self.terminated = True

    def kill(self):
        self.killed = True
        if not self.ignores_kill:
            self.terminated = True

    def wait(self, timeout=None):
        if self.ignores_kill or (self.ignores_terminate and not self.killed):
            raise subprocess.TimeoutExpired("engine", timeout)
        return 0


class FakePopenFactory:
    def __init__(self, *procs):
        self.procs = list(procs)
        self.calls = []

    def __call__(self, cmd, **kwargs):
        self.calls.append(list(cmd))
        proc = self.procs.pop(0)
        if isinstance(proc, BaseException):
            raise proc
        return proc


def make_engine(test, procs):
    factory = FakePopenFactory(*procs)
    for patcher in (mock.patch("shifter_serve.engine.subprocess.Popen", factory),
                    mock.patch("shifter_serve.engine.model_fingerprint", lambda path: "fp")):
        patcher.start()
        test.addCleanup(patcher.stop)
    return serve_engine.Engine("model.gguf", 4096, "engine-bin", cache_dir="", spec_k=0), factory


class TestWorkerRecovery(unittest.TestCase):
    def test_failed_image_feed_retires_worker_and_next_request_succeeds(self):
        old = FakeProcess([{"error": DEVICE_LOST}])
        new = FakeProcess([{"pos": 0, "marker": 7}])
        engine, factory = make_engine(self, [old, new])
        engine.tokens = [5, 6]
        engine.active = {serve_engine.ACTIVE_SYS_SLOT: [5]}
        engine.pinned = {0: {"tokens": [5], "key": "k", "last_used": 0.0}}
        engine.sessions = {0: {"tokens": [5], "split": None, "last_used": 0.0}}
        engine.disk_pins = {"k": {"tokens": [5], "kv_path": "kv", "meta_path": "m", "updated": 0.0}}
        engine.live_owner = "candidate"
        engine.fg_saved_tokens = [5, 6]
        engine.prompt_snapshot = [5, 6]
        engine.begin_fg_wait()

        with self.assertRaises(serve_engine.WorkerFailure) as caught:
            engine._feed_slice([8, 9], 0, 2, images=[
                {"offset": 0, "n_vis": 2, "width": 2, "height": 1, "rgb_b64": "AAAA"}])

        self.assertIn("VkResult -4", str(caught.exception))
        self.assertTrue(old.requests[-1]["images"])
        # The request is failed and never replayed; process state is dropped.
        self.assertEqual(engine.generation, 1)
        self.assertEqual(engine.tokens, [])
        self.assertEqual(engine.active, {})
        self.assertEqual(engine.pinned, {})
        self.assertEqual(engine.sessions, {})
        self.assertEqual(engine.live_owner, "active")
        self.assertIsNone(engine.fg_saved_tokens)
        self.assertIsNone(engine.prompt_snapshot)
        self.assertEqual(engine.fg_waiting, 1)
        self.assertIn("k", engine.disk_pins)  # disk snapshots outlive the worker
        self.assertTrue(old.terminated)
        self.assertIs(engine.p, new)
        self.assertEqual(factory.calls[0], factory.calls[1])

        self.assertEqual(engine.call(op="reset"), {"pos": 0, "marker": 7})
        self.assertEqual(new.requests, [{"op": "reset"}])

    def test_eof_and_broken_pipe_retire_worker(self):
        for script, broken_stdin in ((["__eof__"], False), ([], True)):
            with self.subTest(script=script, broken_stdin=broken_stdin):
                old = FakeProcess(script)
                new = FakeProcess([{"pos": 0, "marker": 3}])
                engine, factory = make_engine(self, [old, new])
                engine.tokens = [1]
                old.stdin_closed = broken_stdin

                with self.assertRaises(serve_engine.WorkerFailure):
                    engine.call(op="reset")

                self.assertEqual(len(factory.calls), 2)
                self.assertEqual(engine.generation, 1)
                self.assertIs(engine.p, new)
                self.assertEqual(engine.tokens, [])
                self.assertEqual(engine.call(op="reset"), {"pos": 0, "marker": 3})

    def test_failed_replacement_invalidates_state_and_next_request_retries(self):
        replacement = FakeProcess([{"pos": 0, "marker": 9}])
        engine, factory = make_engine(self, [
            FakeProcess([{"error": DEVICE_LOST}]), OSError("cannot exec"), replacement])
        engine.tokens = [1, 2]
        engine.pinned = {0: {"tokens": [1], "key": "k", "last_used": 0.0}}

        with self.assertRaises(serve_engine.WorkerFailure):
            engine.call(op="next")

        self.assertIsNone(engine.p)
        self.assertEqual(engine.generation, 1)
        self.assertEqual(engine.tokens, [])
        self.assertEqual(engine.pinned, {})
        self.assertIn("cannot exec", engine.broken_reason)

        self.assertEqual(engine.call(op="reset"), {"pos": 0, "marker": 9})
        self.assertEqual(engine.generation, 2)
        self.assertIs(engine.p, replacement)

    def test_validation_errors_keep_worker_without_stale_state(self):
        for error in ("context capacity exceeded", "unknown op bogus",
                      "[json.exception.parse_error.101] parse error"):
            with self.subTest(error=error):
                proc = FakeProcess([{"error": error}])
                engine, factory = make_engine(self, [proc])
                engine.tokens = [1]
                engine.active = {serve_engine.ACTIVE_SYS_SLOT: [1]}
                engine.live_owner = "candidate"
                engine.fg_saved_tokens = [1]

                with self.assertRaises(serve_engine.WorkerInputError):
                    engine.call(op="feed", ids=[1])

                self.assertEqual(engine.generation, 0)
                # The rejection may follow state the server never recorded, so
                # the live prefix and foreground ownership are dropped rather
                # than reused.
                self.assertEqual(engine.tokens, [])
                self.assertEqual(engine.active, {})
                self.assertEqual(engine.live_owner, "active")
                self.assertIsNone(engine.fg_saved_tokens)
                self.assertFalse(proc.terminated)
                self.assertEqual([r["op"] for r in proc.requests], ["feed"])
                self.assertEqual(len(factory.calls), 1)

    def test_ambiguous_worker_errors_retire_worker(self):
        # serve.py rejects both of these client-side, so a worker reply with one
        # is not evidence that the worker state is unchanged.
        for error in ("repetition_penalty must be > 0",
                      "image rgb_b64 byte length mismatch"):
            with self.subTest(error=error):
                engine, factory = make_engine(self, [
                    FakeProcess([{"error": error}]), FakeProcess([{"pos": 0}])])
                engine.tokens = [1]

                with self.assertRaises(serve_engine.WorkerFailure):
                    engine.call(op="feed", ids=[1])

                self.assertEqual(engine.generation, 1)
                self.assertEqual(engine.tokens, [])
                self.assertEqual(len(factory.calls), 2)

    def test_input_error_after_partial_prefill_drops_live_bookkeeping(self):
        proc = FakeProcess([
            {"pos": 0},                              # reset
            {"pos": 2, "seconds": 0.01},             # feed 0..2
            {"ok": True, "pos": 2, "kv": False},     # active_split snapshot
            {"error": "context capacity exceeded"},  # feed 2..4 rejected
            {"pos": 0},                              # next request: reset
            {"pos": 4, "seconds": 0.02},             # next request: feed 0..4
            {"ok": True, "pos": 4, "kv": False},     # active_split snapshot
            {"ok": True, "pos": 4, "kv": False},     # prompt_save snapshot (abort rollback)
        ])
        engine, factory = make_engine(self, [proc])
        engine.tokens = [7, 7, 7]

        with self.assertRaises(serve_engine.WorkerInputError):
            engine.prepare([1, 2, 3, 4], split=2)

        self.assertEqual(engine.generation, 0)  # the worker is kept
        self.assertEqual(engine.tokens, [])
        self.assertEqual(engine.active, {})
        self.assertEqual(len(factory.calls), 1)

        start = len(proc.requests)
        self.assertEqual(engine.prepare([5, 6, 7, 8]), 4)
        retry = [r["op"] for r in proc.requests[start:]]
        self.assertEqual(retry, ["reset", "feed", "snapshot", "snapshot"])
        self.assertEqual(proc.requests[start + 1]["ids"], [5, 6, 7, 8])
        self.assertEqual(engine.tokens, [5, 6, 7, 8])

    def test_malformed_replacement_hello_is_a_restart_failure(self):
        for hello in ({"ready": True}, {"ready": True, "capacity": 4096, "spec_k": "bad"},
                      {"error": "context capacity exceeded"}):
            with self.subTest(hello=hello):
                bad = FakeProcess(hello=hello)
                engine, factory = make_engine(self, [
                    FakeProcess([{"error": DEVICE_LOST}]), bad])

                with self.assertRaises(serve_engine.WorkerFailure) as caught:
                    engine.call(op="next")

                self.assertIn("VkResult -4", str(caught.exception))
                self.assertEqual(engine.generation, 1)
                self.assertIsNone(engine.p)
                self.assertTrue(bad.terminated)
                self.assertIn("restart failed", engine.broken_reason)
                self.assertEqual(len(factory.calls), 2)

    def test_malformed_or_short_generation_reply_retires_worker(self):
        good = {"tok": 4, "consumed": False, "pos": 1}
        for op, reply in (("reset", "not json"), ("next", {}), ("next_spec", {"pos": 0})):
            with self.subTest(op=op, reply=reply):
                engine, factory = make_engine(self, [FakeProcess([reply]), FakeProcess([good])])

                with self.assertRaises(serve_engine.WorkerFailure):
                    engine.call(op=op)

                self.assertEqual(engine.generation, 1)
                self.assertEqual(len(factory.calls), 2)
                self.assertEqual(engine.call(op="next"), good)

    def test_worker_that_ignores_terminate_is_killed_and_recovered(self):
        for ignores_kill in (False, True):
            with self.subTest(ignores_kill=ignores_kill):
                old = FakeProcess([{"error": DEVICE_LOST}], ignores_terminate=True,
                                  ignores_kill=ignores_kill)
                new = FakeProcess([{"pos": 0, "marker": 5}])
                engine, factory = make_engine(self, [old, new])

                with self.assertRaises(serve_engine.WorkerFailure):
                    engine.call(op="reset")

                self.assertTrue(old.killed)
                self.assertEqual(len(factory.calls), 2)
                self.assertIs(engine.p, new)
                self.assertEqual(engine.call(op="reset"), {"pos": 0, "marker": 5})


class TestEphemeralRecovery(unittest.TestCase):
    def test_ephemeral_does_not_restore_after_worker_restart(self):
        old = FakeProcess([
            {"ok": True, "pos": 0, "kv": True}, {"pos": 0},
            {"pos": 2, "seconds": 0.01}, {"ok": True},
            {"error": "vkWaitForFences failed: VkResult -4"},
        ])
        new = FakeProcess()
        engine, factory = make_engine(self, [old, new])
        engine.tokens = [10, 11]
        engine.active = {serve_engine.ACTIVE_SYS_SLOT: [10]}

        with self.assertRaises(serve_engine.WorkerFailure):
            for _ in engine.run_ephemeral([1, 2], 4, {"temperature": 0.0}):
                pass

        self.assertEqual(engine.generation, 1)
        self.assertEqual(engine.tokens, [])
        self.assertEqual(engine.active, {})
        self.assertEqual(len(factory.calls), 2)
        self.assertNotIn("restore", [r["op"] for r in old.requests])
        self.assertEqual(new.requests, [])


class FakeBgEngine:
    def __init__(self, generation=0):
        self.p = object()  # non-None: the worker is up
        self.generation = generation
        self.lock = threading.Lock()
        self.fg_waiting = 0
        self.live_owner = "active"
        self.fg_saved_tokens = None
        self.tokens = []
        self.pinned = {}
        self.capacity = 4096
        self.calls = []
        self.fail = None

    def call(self, **req):
        self.calls.append(req)
        if self.fail is not None:
            raise self.fail
        return {"ok": True}

    def _feed_slice(self, toks, start, end, images=None):
        self.calls.append({"op": "feed", "start": start, "end": end})
        if self.fail is not None:
            raise self.fail

    def ensure_active_live(self):
        self.calls.append({"op": "reset"})
        self.tokens = []
        self.active = {}
        self.live_owner = "active"


class RetireOnLock:
    """Reports the worker retiring while the background loop waits for Engine.lock."""

    def __init__(self, engine):
        self.engine = engine

    def __enter__(self):
        self.engine.p = None

    def __exit__(self, *exc):
        return False


def make_bg_model(engine):
    model = serve_generation.Model.__new__(serve_generation.Model)
    model.engine = engine
    model.compaction_config = types.SimpleNamespace(
        background_enabled=lambda: True, bg_chunk=64, min_free_mib=0)
    promote_calls = []

    def plan_candidate(msgs, tools=None, allow_last_turn=False):
        model._bg_stop = True  # stop the loop after this iteration
        return None

    model.compactor = types.SimpleNamespace(
        plan_candidate=plan_candidate,
        render_for_candidate=lambda *a, **k: None,
        promote_candidate=lambda *a, **k: promote_calls.append(a),
    )
    model._compaction_lock = threading.Lock()
    model._bg_state_lock = threading.Lock()
    model._bg_event = threading.Event()
    model._bg_event.set()
    model._bg_stop = False
    model._latest_convos = {"conv": {"messages": [], "tools": None, "tkw": {}, "revision": 3}}
    model._convo_rev = 0
    model._bg_candidate = {"session_key": "conv", "target_turn_hashes": ["t"], "pos": 0,
                           "tokens": [1, 2, 3], "images": [], "revision": 3,
                           "bg_tokens_fed": 0, "generation": 0}
    model._bg_promoted_info = None
    model._render_and_encode = lambda *a, **k: ("", [1, 2, 3], [], None, None)
    return model, promote_calls


def run_bg_steps(model, steps):
    """Drive _bg_compaction_loop through steps event waits, then stop."""
    ticks = iter([False] * steps + [True])
    model._bg_event = types.SimpleNamespace(
        wait=lambda timeout=None: setattr(model, "_bg_stop", next(ticks, True)),
        clear=lambda: None)


def bounded_mem(*values, limit=32):
    """Return a _mem_available_mib stub that repeats values and fails past limit."""
    calls = [0]
    def read():
        calls[0] += 1
        if calls[0] > limit:
            raise AssertionError(f"_mem_available_mib called more than {limit} times")
        return values[min(calls[0] - 1, len(values) - 1)]
    return read


class TestBackgroundCompaction(unittest.TestCase):
    def test_background_tick_does_not_spawn_after_failed_restart(self):
        engine, factory = make_engine(self, [
            FakeProcess([{"error": DEVICE_LOST}]), OSError("cannot exec"), FakeProcess()])
        with self.assertRaises(serve_engine.WorkerFailure):
            engine.call(op="next")
        self.assertIsNone(engine.p)

        model, _ = make_bg_model(engine)
        model._bg_candidate["generation"] = engine.generation
        ticks = iter((False, True))

        def tick(timeout=None):
            model._bg_stop = next(ticks, True)

        model._bg_event = types.SimpleNamespace(wait=tick, clear=lambda: None)

        with mock.patch("shifter_serve.generation._mem_available_mib", lambda: 1e9):
            model._bg_compaction_thread()

        self.assertEqual(len(factory.calls), 2)
        self.assertIsNone(engine.p)

    def test_stale_candidate_is_dropped_without_touching_worker(self):
        engine = FakeBgEngine(generation=1)
        model, promote_calls = make_bg_model(engine)

        with mock.patch("shifter_serve.generation._mem_available_mib", lambda: 1e9):
            model._bg_compaction_thread()

        self.assertIsNone(model._bg_candidate)
        self.assertEqual(engine.calls, [])
        self.assertEqual(promote_calls, [])

    def test_lock_wait_retirement_makes_no_worker_calls(self):
        for path in ("prefill", "abandon"):
            with self.subTest(path=path):
                engine = FakeBgEngine(generation=0)
                engine.lock = RetireOnLock(engine)
                model, promote_calls = make_bg_model(engine)
                if path == "abandon":
                    model._latest_convos["conv"]["revision"] = 4  # diverged candidate
                ticks = iter((False, True))
                model._bg_event = types.SimpleNamespace(
                    wait=lambda timeout=None: setattr(model, "_bg_stop", next(ticks, True)),
                    clear=lambda: None)

                with mock.patch("shifter_serve.generation._mem_available_mib", lambda: 1e9):
                    model._bg_compaction_thread()

                self.assertTrue(model._bg_stop)
                self.assertEqual((engine.calls, promote_calls), ([], []))
                cand = model._bg_candidate  # dropped on abandonment, untouched otherwise
                self.assertEqual(cand and cand["pos"], None if path == "abandon" else 0)

    def test_worker_failure_drops_candidate_and_keeps_loop_alive(self):
        engine = FakeBgEngine(generation=0)
        engine.tokens = [1, 2]
        engine.fail = serve_engine.WorkerFailure("engine exited")
        model, promote_calls = make_bg_model(engine)

        with mock.patch("shifter_serve.generation._mem_available_mib", lambda: 1e9):
            model._bg_compaction_thread()

        self.assertTrue(model._bg_stop)  # the loop ran again after the failure
        self.assertIsNone(model._bg_candidate)
        self.assertIsNone(model._bg_promoted_info)
        self.assertEqual([c["op"] for c in engine.calls], ["snapshot"])
        self.assertEqual(promote_calls, [])

    def test_worker_failure_while_abandoning_keeps_loop_alive(self):
        engine = FakeBgEngine(generation=0)
        engine.fail = serve_engine.WorkerFailure("engine exited")
        model, promote_calls = make_bg_model(engine)
        model._latest_convos = {"other": {"messages": [], "tools": None, "tkw": {}, "revision": 1}}

        with mock.patch("shifter_serve.generation._mem_available_mib", lambda: 1e9):
            model._bg_compaction_thread()

        self.assertTrue(model._bg_stop)
        self.assertIsNone(model._bg_candidate)
        self.assertEqual([c["op"] for c in engine.calls], ["free_snapshot"])
        self.assertEqual(promote_calls, [])

    def test_low_memory_pauses_before_planning_candidate(self):
        engine = FakeBgEngine(generation=0)
        model, promote_calls = make_bg_model(engine)
        model._bg_candidate = None
        model.compaction_config.min_free_mib = 4096
        planned = []
        model.compactor.plan_candidate = lambda *a, **k: planned.append(a) or None
        run_bg_steps(model, 1)

        with mock.patch("shifter_serve.generation._mem_available_mib", bounded_mem(1024.0, limit=8)):
            model._bg_compaction_thread()

        self.assertEqual(planned, [])
        self.assertIsNone(model._bg_candidate)
        self.assertEqual(engine.calls, [])
        self.assertEqual(promote_calls, [])

    def test_low_memory_mid_prefill_checkpoints_then_abandons_candidate(self):
        engine = FakeBgEngine(generation=0)
        model, promote_calls = make_bg_model(engine)
        model.compaction_config.bg_chunk = 1
        model.compaction_config.min_free_mib = 4096
        run_bg_steps(model, 1)
        readings = bounded_mem(8192.0, 8192.0, 1024.0, 1024.0, limit=4)

        with mock.patch("shifter_serve.generation._mem_available_mib", readings):
            model._bg_compaction_thread()

        self.assertIsNone(model._bg_candidate)
        self.assertIsNone(model._bg_promoted_info)
        self.assertEqual(promote_calls, [])
        self.assertEqual([c for c in engine.calls if c["op"] == "feed"],
                         [{"op": "feed", "start": 0, "end": 1}])
        self.assertEqual([c["slot"] for c in engine.calls if c["op"] == "free_snapshot"],
                         [serve_engine.CAND_SLOT, serve_engine.FG_SAVE_SLOT])
        checkpoint = {"op": "snapshot", "slot": serve_engine.CAND_SLOT, "kv": True}
        free_cand = {"op": "free_snapshot", "slot": serve_engine.CAND_SLOT}
        self.assertEqual(engine.calls.count(checkpoint), 1)
        self.assertLess(engine.calls.index(checkpoint), engine.calls.index(free_cand))
        self.assertEqual(engine.live_owner, "active")
        self.assertEqual(engine.tokens, [])

    def test_foreground_wait_prevents_candidate_prefill(self):
        engine = FakeBgEngine(generation=0)
        engine.fg_waiting = 1
        model, promote_calls = make_bg_model(engine)
        run_bg_steps(model, 1)

        with mock.patch("shifter_serve.generation._mem_available_mib", bounded_mem(1e9, limit=8)):
            model._bg_compaction_thread()

        self.assertEqual(engine.calls, [])
        self.assertEqual(promote_calls, [])
        self.assertIsNotNone(model._bg_candidate)
        self.assertEqual(model._bg_candidate["pos"], 0)

    def test_foreground_wait_mid_prefill_yields_with_checkpoint(self):
        engine = FakeBgEngine(generation=0)
        model, promote_calls = make_bg_model(engine)
        model.compaction_config.bg_chunk = 1
        run_bg_steps(model, 1)
        feeds = []

        def feed_slice(toks, start, end, images=None):
            feeds.append({"op": "feed", "start": start, "end": end})
            engine.calls.append(feeds[-1])
            engine.fg_waiting = 1

        engine._feed_slice = feed_slice

        with mock.patch("shifter_serve.generation._mem_available_mib", bounded_mem(1e9, limit=8)):
            model._bg_compaction_thread()

        self.assertEqual(promote_calls, [])
        self.assertIsNone(model._bg_promoted_info)
        self.assertEqual(feeds, [{"op": "feed", "start": 0, "end": 1}])
        self.assertEqual(model._bg_candidate["pos"], 1)
        self.assertEqual(model._bg_candidate["tokens"], [1, 2, 3])
        self.assertEqual(engine.calls[-1], {"op": "snapshot", "slot": serve_engine.CAND_SLOT, "kv": True})
        self.assertEqual(engine.fg_waiting, 1)

    def test_foreground_wait_on_last_chunk_blocks_promotion(self):
        engine = FakeBgEngine(generation=0)
        model, promote_calls = make_bg_model(engine)
        run_bg_steps(model, 1)
        feeds = []

        def feed_slice(toks, start, end, images=None):
            feeds.append({"op": "feed", "start": start, "end": end})
            engine.calls.append(feeds[-1])
            engine.fg_waiting = 1

        engine._feed_slice = feed_slice

        with mock.patch("shifter_serve.generation._mem_available_mib", bounded_mem(1e9, limit=8)):
            model._bg_compaction_thread()

        self.assertEqual(promote_calls, [])
        self.assertIsNone(model._bg_promoted_info)
        cand = model._bg_candidate
        self.assertIsNotNone(cand)
        self.assertEqual((cand["pos"], cand["tokens"]), (3, [1, 2, 3]))
        self.assertEqual(feeds, [{"op": "feed", "start": 0, "end": 3}])
        self.assertEqual(engine.calls[-1], {"op": "snapshot", "slot": serve_engine.CAND_SLOT, "kv": True})
        self.assertEqual(engine.tokens, [])  # promotion would have installed the candidate
        self.assertEqual(engine.live_owner, "candidate")


def stream_model(run, prepare_chat=None):
    return types.SimpleNamespace(
        name="stub",
        is_inkling=False,
        engine=types.SimpleNamespace(begin_fg_wait=lambda: None, end_fg_wait=lambda: None,
                                     capacity=4096, preempt=False),
        prepare_chat=prepare_chat or (lambda body, ephemeral=False, tkw=None: ("hi", [1, 2], [], ({}, {}, None, 0))),
        compute_splits=lambda body, ids, prep_ctx=None: (None, None, None, None),
        run=run,
        compaction_config=compaction.CompactionConfig(mode="off"),
        _count_text_tokens=lambda s: 0,
        template_kwargs=lambda *a, **k: {},
        chat_reasoning_budget=lambda *a, **k: -1,
        notify_turn_finished=lambda *a, **k: None,
    )


def make_handler(body, model, wfile=None):
    handler = serve_http_api.Handler.__new__(serve_http_api.Handler)
    handler.path = "/v1/chat/completions"
    handler.requestline = "POST /v1/chat/completions HTTP/1.1"
    handler.request_version = "HTTP/1.1"
    handler.command = "POST"
    handler.client_address = ("127.0.0.1", 51000)
    handler.log_message = lambda *a: None
    data = json.dumps(body).encode()
    handler.headers = {"Content-Length": str(len(data))}
    handler.rfile = io.BytesIO(data)
    handler.wfile = wfile if wfile is not None else io.BytesIO()
    handler.model = model
    return handler


def failing_run(*a, **k):
    yield "hello", None
    raise serve_engine.WorkerFailure("engine exited")


def ok_run(*a, **k):
    stats_out = k.get("stats_out")
    if stats_out is not None:
        stats_out.update({
            "prompt_tokens": 2, "original_prompt_tokens": 2, "effective_prompt_tokens": 2,
            "prefilled": 2, "prefill_s": 0.01, "cache": "miss", "decode_s": 0.02,
            "tok_s": 50.0, "spec_str": "", "completion_tokens": 1, "cached_tokens": 0,
        })
    yield "hi", "stop"


CHAT_BODY = {"messages": [{"role": "user", "content": "hi"}]}


class TestHTTPErrors(unittest.TestCase):
    def test_stream_failure_sends_sse_error_and_terminating_chunk(self):
        handler = make_handler(dict(CHAT_BODY, stream=True), stream_model(failing_run))
        handler.do_POST()

        out = handler.wfile.getvalue()
        self.assertTrue(out.startswith(b"HTTP/1.1 200"))
        self.assertEqual(out.count(b"HTTP/1.1"), 1)
        self.assertNotIn(b"[DONE]", out)
        self.assertIn(b'data: {"error": {"message": "engine exited", "type": "server_error"}}\n\n', out)
        self.assertTrue(out.endswith(b"0\r\n\r\n"))
        self.assertTrue(handler._stream_done)

    def test_success_stream_ends_with_done_and_zero_chunk(self):
        handler = make_handler(dict(CHAT_BODY, stream=True), stream_model(ok_run))
        handler.do_POST()

        out = handler.wfile.getvalue()
        self.assertEqual(out.count(b"HTTP/1.1"), 1)
        self.assertTrue(out.endswith(b"e\r\ndata: [DONE]\n\n\r\n0\r\n\r\n"))

    def test_non_stream_failure_returns_json_500(self):
        handler = make_handler(dict(CHAT_BODY), stream_model(failing_run))
        handler.do_POST()

        out = handler.wfile.getvalue()
        self.assertTrue(out.startswith(b"HTTP/1.1 500"))
        self.assertNotIn(b"[DONE]", out)
        payload = json.loads(out.split(b"\r\n\r\n", 1)[1])
        self.assertEqual(payload["error"]["type"], "server_error")

    def test_non_stream_success_returns_sized_json(self):
        handler = make_handler(dict(CHAT_BODY), stream_model(ok_run))
        handler.do_POST()

        out = handler.wfile.getvalue()
        head, body = out.split(b"\r\n\r\n", 1)
        self.assertTrue(head.startswith(b"HTTP/1.1 200"))
        self.assertIn(b"Content-Length: %d" % len(body), head)
        self.assertEqual(json.loads(body)["choices"][0]["message"]["content"], "hi")

    def test_validation_error_returns_json_400_before_stream_and_sse_during(self):
        def bad(*a, **k):
            raise serve_engine.WorkerInputError("context capacity exceeded")
            yield  # pragma: no cover

        handler = make_handler(dict(CHAT_BODY, stream=True),
                               stream_model(failing_run, prepare_chat=bad))
        with mock.patch("shifter_serve.engine.subprocess.Popen") as popen:
            handler.do_POST()
        popen.assert_not_called()

        out = handler.wfile.getvalue()
        self.assertTrue(out.startswith(b"HTTP/1.1 400"))
        self.assertEqual(json.loads(out.split(b"\r\n\r\n", 1)[1])["error"]["type"],
                         "invalid_request_error")

        handler = make_handler(dict(CHAT_BODY, stream=True), stream_model(bad))
        handler.do_POST()

        out = handler.wfile.getvalue()
        self.assertEqual(out.count(b"HTTP/1.1"), 1)
        self.assertNotIn(b"[DONE]", out)
        self.assertIn(b'"type": "invalid_request_error"', out)
        self.assertTrue(out.endswith(b"0\r\n\r\n"))

    def test_stream_flags_reset_for_each_post(self):
        handler = make_handler(dict(CHAT_BODY), stream_model(failing_run))
        handler._stream_started = True
        handler._stream_done = True
        handler.do_POST()

        self.assertTrue(handler.wfile.getvalue().startswith(b"HTTP/1.1 500"))


if __name__ == "__main__":
    unittest.main()
