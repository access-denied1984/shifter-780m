#!/usr/bin/env python3
"""Unloading the idle model (--idle-timeout, POST /unload) and loading it again on demand.

The engine, Model.run and the HTTP handler are real; the worker process is an in-process fake that
keeps the token sequence it has consumed, so a reload that reuses lost state is noticed."""

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import compaction  # noqa: E402
import serve  # noqa: E402
import shifter_serve.app as serve_app  # noqa: E402
import shifter_serve.engine as serve_engine  # noqa: E402
import shifter_serve.generation as serve_generation  # noqa: E402
import shifter_serve.http_api as serve_http_api  # noqa: E402

REAL_SLEEP = time.sleep
CAPACITY = 4096
EOS = 0
TITLE = "You are a title generator."


class FakeWorker:
    """Worker process that answers from in-memory state. `on` maps an op to a hook called before it is
    handled; a hook may return a reply of its own, or None for the normal one."""

    def __init__(self, mib=1000, on=None, hello_gate=None, ignores_eof=False):
        self.mib = mib
        self.on = on or {}
        self.hello_gate = hello_gate
        self.ignores_eof = ignores_eof
        self.seq, self.snaps, self.ops = [], {}, []
        self.started = self.eof = self.terminated = False
        self.left = 0
        self.out = [json.dumps({"ready": True, "capacity": CAPACITY, "spec_k": 0, "vision": False,
                                "caps": {"force_token": True}}) + "\n"]
        self.stdin = types.SimpleNamespace(write=self.write, flush=lambda: None, close=self.close_stdin)
        self.stdout = types.SimpleNamespace(readline=self.readline, close=lambda: None)

    def write(self, data):
        req = json.loads(data)
        self.ops.append(req["op"])
        hook = self.on.get(req["op"])
        reply = (hook() if hook else None) or self.handle(req)
        self.out.append(reply if isinstance(reply, str) else json.dumps(reply) + "\n")

    def readline(self):
        if self.hello_gate is not None:
            self.hello_gate.wait(5)
        self.started = True
        return self.out.pop(0) if self.out else ""

    def held_mib(self):
        exited = self.terminated or (self.eof and not self.ignores_eof)
        return self.mib if self.started and not exited else 0

    def close_stdin(self):
        self.eof = True

    def terminate(self):
        if not self.eof or self.ignores_eof:
            self.terminated = True

    def kill(self):
        self.terminated = True
        self.write = self.stdin.write = lambda data: self.out.clear()  # no more replies

    def wait(self, timeout=None):
        if not self.terminated and (self.ignores_eof or not self.eof):
            raise subprocess.TimeoutExpired("engine", timeout)
        return 0

    def handle(self, req):
        op, slot = req["op"], req.get("slot")
        if op == "reset":
            self.seq = []
        elif op == "feed":
            self.seq += req["ids"]
        elif op == "begin":
            self.left = 2
        elif op == "next":
            self.left -= 1
            if self.left < 0:
                return {"tok": EOS, "consumed": False}
            self.seq.append(1)
            return {"tok": 1, "consumed": True}
        elif op == "snapshot":
            self.snaps[slot] = list(self.seq)
        elif op == "restore":
            if slot not in self.snaps:
                return {"ok": False}
            self.seq = list(self.snaps[slot])
        elif op == "save_snapshot":
            with open(req["path"], "w") as f:
                json.dump(self.snaps[slot], f)
        elif op == "load_snapshot":
            with open(req["path"]) as f:
                self.snaps[slot] = json.load(f)
        return {"ok": True, "pos": len(self.seq)}


def wait_until(condition, seconds=5):
    end = time.monotonic() + seconds
    while not condition():
        if time.monotonic() > end:
            return False
        REAL_SLEEP(0.002)
    return True


class UnloadTestCase(unittest.TestCase):
    def patch(self, *args, **kwargs):
        patcher = mock.patch.object(*args, **kwargs)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def make_engine(self, *workers, **kwargs):
        """An Engine whose worker starts take `workers` in order; an exception in the list is a failed start.
        `available_mib` is the memory that is free while no worker runs."""
        held = [w for w in workers if isinstance(w, FakeWorker)]
        self.popen = self.patch(serve_engine.subprocess, "Popen", side_effect=list(workers))
        self.patch(serve_engine, "model_fingerprint", return_value="fp")
        self.patch(serve_engine, "_mem_available", lambda: self.available_mib - sum(w.held_mib() for w in held))
        self.patch(sys, "stderr", io.StringIO())
        self.available_mib = 1e6
        kwargs.setdefault("cache_dir", "")
        return serve_engine.Engine("model.gguf", CAPACITY, "engine-bin", spec_k=0, **kwargs)

    def spawns(self):
        return self.popen.call_count


def make_model(engine, slot_save_path=""):
    """A Model with the real run() over `engine`; one prompt token per character."""
    model = serve_generation.Model.__new__(serve_generation.Model)
    model.name, model.is_inkling, model.is_qwen4, model.eos = "stub", False, False, {EOS}
    model.engine = engine
    model.tok = types.SimpleNamespace(
        encode=lambda text, **kw: types.SimpleNamespace(ids=[ord(c) for c in text]),
        decode=lambda ids, **kw: "".join(chr(96 + i) for i in ids))
    model.prepare_chat = lambda body, ephemeral=False, tkw=None: (
        "", [ord(c) for c in body["messages"][-1]["content"]], [], ({}, {}, None, 0))
    model.compute_splits = lambda body, ids, prep_ctx=None: (None, None, None, None)
    model.template_kwargs = lambda *a, **k: {}
    model.chat_reasoning_budget = lambda *a, **k: -1
    model.notify_turn_finished = lambda *a, **k: None
    model.compaction_config = compaction.CompactionConfig(mode="off")
    model.endpoint_slots, model.slot_save_path = True, slot_save_path
    model.last_stats = model.live_stats = None
    return model


def request(model, path, body=None):
    """Send one request (GET without a body) to the real handler; return (status, body text)."""
    data = json.dumps(body).encode()
    handler = serve_http_api.Handler.__new__(serve_http_api.Handler)
    handler.path, handler.command = path, "GET" if body is None else "POST"
    handler.requestline, handler.request_version = f"{handler.command} {path} HTTP/1.1", "HTTP/1.1"
    handler.client_address = ("127.0.0.1", 51000)
    handler.log_message = lambda *a: None
    handler.headers = {"Content-Length": str(len(data))}
    handler.rfile, handler.wfile = io.BytesIO(data), io.BytesIO()
    handler.model = model
    handler.do_GET() if body is None else handler.do_POST()
    head, text = handler.wfile.getvalue().decode().split("\r\n\r\n", 1)
    return int(head.split()[1]), text


def chat(text, system="Be brief.", **extra):
    return dict(messages=[{"role": "system", "content": system}, {"role": "user", "content": text}], **extra)


GENERATION_REQUESTS = {
    "chat": ("/v1/chat/completions", lambda text: chat(text)),
    "title": ("/v1/chat/completions", lambda text: chat(text, system=TITLE)),
    "completion": ("/v1/completions", lambda text: {"prompt": text}),
    "responses": ("/v1/responses", lambda text: {"input": text}),
}


class TestUnload(UnloadTestCase):
    def test_worker_exits_cleanly_and_its_state_is_dropped(self):
        worker = FakeWorker()
        engine = self.make_engine(worker)
        engine.prepare([1, 2, 3])
        engine.pinned = {0: {"tokens": [1], "key": "k", "last_used": 0.0}}
        engine.sessions = {0: {"tokens": [1], "split": None, "last_used": 0.0}}
        engine.disk_pins = {"k": {"tokens": [1], "kv_path": "kv", "meta_path": "m", "updated": 0.0}}
        engine.live_owner, engine.fg_saved_tokens, engine._kv_committed = "candidate", [1], 3

        self.assertTrue(engine.unload())

        self.assertTrue(worker.eof)
        self.assertFalse(worker.terminated)
        self.assertIsNone(engine.p)
        self.assertEqual((engine.tokens, engine.active, engine.pinned, engine.sessions), ([], {}, {}, {}))
        self.assertEqual((engine.live_owner, engine.fg_saved_tokens, engine.prompt_snapshot), ("active", None, None))
        self.assertEqual((engine._kv_committed, engine.generation), (0, 1))
        self.assertIn("k", engine.disk_pins)
        self.assertEqual(self.spawns(), 1)
        self.assertTrue(engine.unload())  # already unloaded
        self.assertEqual(engine.generation, 1)

    def test_worker_that_ignores_eof_is_terminated(self):
        worker = FakeWorker(ignores_eof=True)
        engine = self.make_engine(worker)
        self.assertTrue(engine.unload())
        self.assertTrue(worker.terminated)
        self.assertIsNone(engine.p)

    def test_refused_while_in_use(self):
        engine = self.make_engine(FakeWorker())
        with engine.lock:
            self.assertFalse(engine.unload())
        engine.begin_fg_wait()
        self.assertFalse(engine.unload())
        engine.end_fg_wait()
        self.assertFalse(engine.unload(idle=60))
        engine.last_used = time.monotonic() + 1  # a request marked its use after the attempt began
        self.assertFalse(engine.unload())
        self.assertTrue(engine.loaded)
        engine.last_used = time.monotonic() - 61
        self.assertTrue(engine.unload(idle=60))

    def test_stall_watchdog_leaves_an_unloaded_engine_alone(self):
        self.patch(serve_engine.time, "sleep", lambda s: REAL_SLEEP(0.005))
        engine = self.make_engine(FakeWorker(), stall_timeout=0.02)
        engine._busy_since = time.monotonic()
        self.assertTrue(engine.unload())
        REAL_SLEEP(0.1)
        self.assertNotIn("killing the worker", sys.stderr.getvalue())
        self.assertEqual(self.spawns(), 1)


class TestReload(UnloadTestCase):
    def test_every_kind_of_request_loads_the_model_again(self):
        for name, (path, body) in GENERATION_REQUESTS.items():
            with self.subTest(name):
                fresh = FakeWorker()
                engine = self.make_engine(FakeWorker(), fresh)
                model = make_model(engine)
                self.assertEqual(request(model, path, body("abc"))[0], 200)
                self.assertTrue(engine.unload())
                self.assertEqual(request(model, path, body("abcdef"))[0], 200)
                self.assertEqual(self.spawns(), 2)
                self.assertTrue(engine.loaded)
                # The conversation is read again from the start, and the server knows what the worker holds.
                self.assertEqual(fresh.seq, [ord(c) for c in "abcdef"] + [1, 1])
                self.assertEqual(request(model, *self.chat_request("xyz"))[0], 200)
                self.assertEqual(fresh.seq, engine.tokens)
                self.assertEqual(fresh.seq, [ord(c) for c in "xyz"] + [1, 1])

    @staticmethod
    def chat_request(text):
        path, body = GENERATION_REQUESTS["chat"]
        return path, body(text)

    def test_system_prompt_comes_back_from_disk(self):
        with tempfile.TemporaryDirectory() as tmp:
            fresh = FakeWorker()
            engine = self.make_engine(FakeWorker(), fresh, cache_dir=tmp)
            prompt = list(range(1, 401))
            engine.prepare(prompt, sys_split=300)
            self.assertTrue(engine.unload())
            self.assertEqual(engine.prepare(prompt + [7], sys_split=300), 101)
            self.assertEqual(engine.last_cache, "disk@300")
            self.assertEqual(fresh.seq, prompt + [7])

    def test_oversized_prompt_does_not_load(self):
        engine = self.make_engine(FakeWorker())
        model = make_model(engine)
        self.assertTrue(engine.unload())
        for name, (path, body) in GENERATION_REQUESTS.items():
            with self.subTest(name):
                status, text = request(model, path, body("x" * CAPACITY))
                self.assertEqual((status, json.loads(text)["error"]["type"]), (400, "invalid_request_error"))
        self.assertEqual(self.spawns(), 1)

    def test_failed_reload_then_a_good_one(self):
        engine = self.make_engine(FakeWorker(), OSError("cannot exec"), FakeWorker())
        model = make_model(engine)
        self.assertTrue(engine.unload())
        self.assertEqual(request(model, *self.chat_request("abc"))[0], 500)
        self.assertFalse(engine.loaded)
        self.assertEqual(request(model, *self.chat_request("abc"))[0], 200)
        self.assertTrue(engine.loaded)

    def test_reload_counts_as_use(self):
        for start, error in ((FakeWorker(), None), (OSError("cannot exec"), serve_engine.WorkerFailure)):
            with self.subTest(start=start):
                engine = self.make_engine(FakeWorker(), start)
                self.assertTrue(engine.unload())
                engine.last_used = 0.0
                with self.assertRaises(error) if error else contextlib.nullcontext():
                    engine.call(op="reset")
                self.assertGreater(engine.last_used, 0.0)

    def test_too_little_memory_is_503_until_there_is_enough(self):
        engine = self.make_engine(FakeWorker(mib=2000), FakeWorker())
        model = make_model(engine)
        self.assertTrue(engine.unload())
        self.available_mib = 1500
        for name, (path, body) in GENERATION_REQUESTS.items():
            with self.subTest(name):
                status, text = request(model, path, body("abc"))
                error = json.loads(text)["error"]
                self.assertEqual((status, error["type"]), (503, "unavailable_error"))
                self.assertIn("2000", error["message"])
                self.assertIn("1500", error["message"])

                if name != "completion":  # /v1/completions does not stream
                    status, text = request(model, path, dict(body("abc"), stream=True))
                    self.assertEqual(status, 200)
                    self.assertIn('"unavailable_error"', text)
                    self.assertTrue(text.endswith("0\r\n\r\n"))
        self.assertEqual(self.spawns(), 1)
        self.available_mib = 2000
        self.assertEqual(request(model, *self.chat_request("abc"))[0], 200)

    def test_the_smaller_of_two_measurements_is_asked_for(self):
        def conversation_grew(worker):
            worker.mib += 500

        def another_program_started(worker):
            self.available_mib -= 500

        # What the unload gives back: 1500, then 500 because memory went elsewhere while the worker exited.
        for change, during_exit, needed in ((conversation_grew, 0, 1000), (another_program_started, 0, 1000),
                                            (another_program_started, 500, 500)):
            with self.subTest(change=change.__name__, during_exit=during_exit):
                worker = FakeWorker(mib=1000)
                engine = self.make_engine(worker, FakeWorker())
                change(worker)
                close = worker.close_stdin

                def exit_slowly():
                    if not worker.eof:
                        self.available_mib -= during_exit
                    close()

                worker.stdin.close = exit_slowly
                self.assertTrue(engine.unload())
                self.available_mib = needed - 1
                with self.assertRaises(serve_engine.NotEnoughMemory):
                    engine.call(op="reset")
                self.available_mib = needed
                engine.call(op="reset")
                self.assertTrue(engine.loaded)

    def test_memory_is_not_checked_where_it_cannot_be_read(self):
        engine = self.make_engine(FakeWorker(), FakeWorker())
        self.patch(serve_engine, "_mem_available", lambda: None)
        self.assertTrue(engine.unload())
        engine.call(op="reset")
        self.assertTrue(engine.loaded)

    def test_memory_is_not_checked_after_a_crash(self):
        crash = {"next": lambda: {"error": "device lost"}}
        engine = self.make_engine(FakeWorker(), FakeWorker(on=crash), OSError("cannot exec"), FakeWorker())
        self.assertTrue(engine.unload())
        with self.assertRaises(serve_engine.WorkerFailure):
            engine.call(op="next")
        self.assertIsNone(engine.p)
        self.available_mib = 1
        engine.call(op="reset")
        self.assertTrue(engine.loaded)

    def test_load_time_is_not_prefill_time(self):
        for ephemeral in (False, True):
            with self.subTest(ephemeral=ephemeral):
                engine = self.make_engine(FakeWorker(), FakeWorker())
                self.assertTrue(engine.unload())
                fresh = FakeWorker()
                self.popen.side_effect = lambda *a, **k: REAL_SLEEP(0.2) or fresh
                stats = {}
                list(make_model(engine).run([5, 6], {}, ephemeral=ephemeral, stats_out=stats))
                self.assertGreaterEqual(engine.load_s, 0.2)
                self.assertLess(stats["prefill_s"], 0.1)
                self.assertGreater(stats["prefill_s"], 0.0)
                list(make_model(engine).run([5, 6], {}, ephemeral=ephemeral, stats_out=stats))
                self.assertGreater(stats["prefill_s"], 0.0)  # an earlier load is not subtracted again


class TestLastUse(UnloadTestCase):
    def test_every_exit_of_a_run_marks_the_use(self):
        def forget(engine):
            engine.last_used = 0.0

        def finish(model):
            list(model.run([5], {}))

        def leave(model):
            run = model.run([5], {})
            next(run)
            run.close()

        def fail(model):
            with self.assertRaises(ValueError):
                list(model.run([5] * CAPACITY, {}))

        def fail_decoding(model):
            model.tok.decode = mock.Mock(side_effect=RuntimeError)
            with self.assertRaises(RuntimeError):
                list(model.run([5], {}))

        def preempt(model):
            model.engine.begin_fg_wait()
            with self.assertRaises(serve_engine.Preempted):
                list(model.run([5], {}, serial=0))

        for use in (finish, leave, fail, fail_decoding, preempt):
            with self.subTest(use.__name__):
                engine = self.make_engine(FakeWorker())
                model = make_model(engine)
                # Forget the mark made at the start of the run, so only one made on its exit is seen.
                model.sampling = lambda body: forget(engine) or {}
                use(model)
                self.assertGreater(engine.last_used, 0.0)

    def test_a_run_marks_the_use_before_it_waits(self):
        engine = self.make_engine(FakeWorker())
        engine.last_used = 0.0
        with engine.lock:
            run = threading.Thread(target=lambda: list(make_model(engine).run([5], {}, ephemeral=True)))
            run.start()
            self.assertTrue(wait_until(lambda: engine.last_used > 0.0))
        run.join(5)

    def test_monitoring_neither_marks_nor_loads(self):
        engine = self.make_engine(FakeWorker())
        model = make_model(engine)
        for loaded in (True, False):
            engine.last_used = 0.0
            for path in ("/v1/models", "/metrics", "/slots"):
                self.assertEqual(request(model, path)[0], 200)
            self.assertEqual(json.loads(request(model, "/health")[1]), {"status": "ok", "loaded": loaded})
            self.assertEqual(engine.last_used, 0.0)
            self.assertTrue(engine.unload())
        self.assertEqual(self.spawns(), 1)


class TestIdleThread(UnloadTestCase):
    def make_engine(self, *workers, **kwargs):
        self.patch(serve_engine.time, "sleep", lambda s: REAL_SLEEP(min(s, 0.005)))
        return super().make_engine(*workers, **kwargs)

    def test_unloads_after_the_idle_time_and_again_after_the_next_request(self):
        engine = self.make_engine(FakeWorker(), FakeWorker(), idle_timeout=0.05)
        self.assertTrue(wait_until(lambda: engine.p is None))
        list(make_model(engine).run([5], {}))
        self.assertEqual(self.spawns(), 2)
        self.assertTrue(wait_until(lambda: engine.p is None))

    def test_a_reply_longer_than_the_idle_time_is_not_cut(self):
        gate = threading.Event()
        self.addCleanup(gate.set)
        worker = FakeWorker(on={"next": lambda: gate.wait(5) and None})
        engine = self.make_engine(worker, idle_timeout=60)
        pieces = []
        run = threading.Thread(target=lambda: pieces.extend(make_model(engine).run([5], {})))
        run.start()
        self.assertTrue(wait_until(lambda: "next" in worker.ops))
        engine.idle_timeout = 0.05  # only now, so that a slow start of the run cannot be taken for idle time
        REAL_SLEEP(0.15)
        self.assertFalse(worker.eof)
        released = time.monotonic()
        gate.set()
        run.join(5)
        self.assertEqual(pieces, [("a", None), ("a", None), ("", "stop")])
        self.assertTrue(wait_until(lambda: worker.eof))
        self.assertGreaterEqual(time.monotonic() - released, 0.05)

    def test_thread_exists_only_with_the_flag_and_is_a_daemon(self):
        thread = self.patch(serve_engine.threading, "Thread")
        self.make_engine(FakeWorker())
        thread.assert_not_called()
        self.make_engine(FakeWorker(), idle_timeout=5)
        self.assertTrue(thread.call_args.kwargs["daemon"])


class TestHttp(UnloadTestCase):
    def test_unload_endpoint(self):
        gate = threading.Event()
        self.addCleanup(gate.set)
        worker = FakeWorker(on={"next": lambda: gate.wait(5) and None})
        engine = self.make_engine(worker)
        model = make_model(engine)
        run = threading.Thread(target=request, args=(model, "/v1/completions", {"prompt": "abc"}))
        run.start()
        self.assertTrue(wait_until(lambda: "next" in worker.ops))
        status, text = request(model, "/unload", {})
        self.assertEqual((status, json.loads(text)["error"]["type"]), (503, "unavailable_error"))
        gate.set()
        run.join(5)
        for _ in range(2):  # the second time it is already unloaded
            status, text = request(model, "/unload", {})
            self.assertEqual((status, json.loads(text)), (200, {"loaded": False}))
        self.assertTrue(worker.eof)

    def test_monitoring_answers_while_the_model_loads(self):
        gate = threading.Event()
        self.addCleanup(gate.set)
        engine = self.make_engine(FakeWorker(), FakeWorker(hello_gate=gate))
        model = make_model(engine)
        self.assertTrue(engine.unload())
        run = threading.Thread(target=request, args=(model, "/v1/completions", {"prompt": "abc"}))
        run.start()
        self.assertTrue(wait_until(lambda: engine.p is not None))
        self.assertFalse(json.loads(request(model, "/health")[1])["loaded"])
        for path in ("/v1/models", "/metrics", "/slots"):
            self.assertEqual(request(model, path)[0], 200)
        self.assertFalse(engine.loaded)  # all of them were answered before the worker was ready
        gate.set()
        run.join(5)
        self.assertTrue(json.loads(request(model, "/health")[1])["loaded"])

    def test_slot_actions_while_unloaded(self):
        with tempfile.TemporaryDirectory() as tmp:
            fresh = FakeWorker()
            engine = self.make_engine(FakeWorker(mib=2000), fresh)
            model = make_model(engine, slot_save_path=tmp)
            engine.prepare([1, 2, 3])
            self.assertEqual(request(model, "/slots/0?action=save", {"filename": "a"})[0], 200)
            self.assertTrue(engine.unload())

            status, text = request(model, "/slots/0?action=save", {"filename": "b"})
            self.assertEqual(status, 500)
            self.assertIn("the model is not loaded", text)
            status, text = request(model, "/slots/0?action=erase", {})
            self.assertEqual((status, json.loads(text)["n_erased"]), (200, 0))
            self.available_mib = 1500
            status, text = request(model, "/slots/0?action=restore", {"filename": "a"})
            self.assertEqual((status, json.loads(text)["error"]["type"]), (503, "unavailable_error"))
            self.assertEqual(self.spawns(), 1)

            self.available_mib = 2000
            status, text = request(model, "/slots/0?action=restore", {"filename": "a"})
            self.assertEqual((status, json.loads(text)["n_restored"]), (200, 3))
            self.assertEqual((fresh.seq, engine.tokens), ([1, 2, 3], [1, 2, 3]))

            engine.last_used = 0.0  # a restore into a loaded model is a use as well
            self.assertEqual(request(model, "/slots/0?action=restore", {"filename": "a"})[0], 200)
            self.assertGreater(engine.last_used, 0.0)


class TestFlag(unittest.TestCase):
    def parse(self, *argv):
        with mock.patch.object(serve_app, "Model") as model, \
                mock.patch.object(serve_app, "ThreadingHTTPServer") as server, \
                mock.patch.object(serve_app.Handler, "model", None), \
                mock.patch.object(os, "nice"), \
                mock.patch.object(sys, "argv", ["serve.py", *argv]), \
                contextlib.redirect_stderr(io.StringIO()):
            server.return_value.server_address = ("127.0.0.1", 8000)
            serve.main()
        return model.call_args.args[0]

    def test_idle_timeout(self):
        self.assertEqual(self.parse().idle_timeout, 0.0)
        self.assertEqual(self.parse("--idle-timeout", "1.5").idle_timeout, 1.5)
        for bad in ("-1", "nan", "inf", "soon"):
            with self.subTest(bad), self.assertRaises(SystemExit) as caught:
                self.parse("--idle-timeout=" + bad)
            self.assertEqual(caught.exception.code, 2)

    def test_it_reaches_the_engine(self):
        class Reached(Exception):
            pass

        with tempfile.TemporaryDirectory() as tmp:
            for name, text in (("config.json", '{"model_type": "qwen4"}'), ("tokenizer.json", "{}"),
                               ("chat_template.jinja", "")):
                with open(os.path.join(tmp, name), "w") as f:
                    f.write(text)
            with mock.patch("tokenizers.Tokenizer"), \
                    mock.patch.object(serve_generation, "Engine", side_effect=Reached) as engine, \
                    self.assertRaises(Reached):
                serve_generation.Model(self.parse("--model", tmp, "--idle-timeout", "1.5"))
        self.assertEqual(engine.call_args.kwargs["idle_timeout"], 1.5)


if __name__ == "__main__":
    unittest.main()
