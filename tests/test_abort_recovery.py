"""Regression tests for cache recovery after client aborts and bg-compaction takeovers.

Uses a simulated stdio worker that models engine state as a token list plus
snapshot slots, so no GPU or model file is needed.
"""
import io
import json
import os
import sys
import tempfile
import types
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import compaction  # noqa: E402
import shifter_serve.engine as serve_engine
import shifter_serve.generation as serve_generation
import shifter_serve.http_api as serve_http_api

FAKE_ENGINE = r'''
#!/usr/bin/env python3
import json, sys
state = []
snaps = {}
def reply(o):
    sys.stdout.write(json.dumps(o) + "\n")
    sys.stdout.flush()
reply({"ready": True, "capacity": 32768, "spec_k": 0, "vision": False, "caps": {"force_token": True}})
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    r = json.loads(line)
    op = r.get("op")
    if op == "reset":
        state.clear()
        reply({"pos": 0})
    elif op == "feed":
        state.extend(r["ids"])
        reply({"pos": len(state)})
    elif op == "snapshot":
        snaps[r["slot"]] = (list(state), r.get("kv", False))
        reply({"ok": True, "pos": len(state)})
    elif op == "restore":
        s = snaps.get(r["slot"])
        if s is None:
            reply({"ok": False})
        else:
            state[:] = s[0]
            reply({"ok": True, "pos": len(state)})
    elif op == "begin":
        reply({"ok": True})
    elif op == "next":
        state.append(999)
        reply({"tok": 999, "consumed": True, "pos": len(state)})
    elif op == "info":
        reply({"pos": len(state)})
    else:
        reply({"error": "unknown op " + str(op)})
'''


class TestAbortRecovery(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        model = os.path.join(self.tmp.name, "model.gguf")
        with open(model, "wb") as f:
            f.write(b"x" * 128)
        self.engine_py = os.path.join(self.tmp.name, "fake_engine.py")
        with open(self.engine_py, "w") as f:
            f.write(FAKE_ENGINE.lstrip("\n"))
        os.chmod(self.engine_py, 0o755)
        self.e = serve_engine.Engine(model, 32768, self.engine_py, cache_dir="")

    def tearDown(self):
        p = self.e.p
        if p is None:
            return
        try:
            p.kill()
            p.wait(timeout=5)
        except Exception:
            pass
        finally:
            for pipe in (p.stdin, p.stdout):
                try:
                    pipe.close()
                except Exception:
                    pass

    def test_rollback_after_aborted_decode_keeps_live_cache(self):
        prompt = list(range(100, 200))
        fed = self.e.prepare(prompt)
        self.assertEqual(fed, len(prompt))
        self.assertEqual(self.e.tokens, prompt)
        self.assertEqual(self.e.prompt_snapshot, prompt)

        # Simulate a partial decode that the client then abandons.
        self.e.call(op="begin", stop=[], temperature=0.0)
        msg = self.e.call(op="next")
        self.e.tokens.append(msg["tok"])  # what Engine.generate does on consume
        self.assertGreater(len(self.e.tokens), len(prompt))

        # Client disconnect -> run()'s finally rolls the engine back.
        self.e.rollback_to_prompt()
        self.assertEqual(self.e.tokens, prompt)
        self.assertEqual(self.e.call(op="info")["pos"], len(prompt))

        # The next request for the same conversation hits the live tier.
        fed2 = self.e.prepare(prompt + [300, 301])
        self.assertEqual(fed2, 2)
        self.assertTrue(self.e.last_cache.startswith("live@"), self.e.last_cache)

    def test_active_snapshots_survive_bg_candidate_takeover(self):
        prompt = list(range(100, 150))
        self.e.prepare(prompt)
        # Background compaction: save fg state, take over with candidate tokens.
        self.e.call(op="snapshot", slot=serve_engine.FG_SAVE_SLOT, kv=True)
        self.e.fg_saved_tokens = list(prompt)
        self.e.active = {serve_engine.ACTIVE_SYS_SLOT: list(prompt[:30])}
        self.e.call(op="feed", ids=[7, 7, 7])
        self.e.live_owner = "candidate"

        self.e.ensure_active_live()
        self.assertEqual(self.e.tokens, prompt)
        self.assertEqual(self.e.live_owner, "active")
        self.assertIn(serve_engine.ACTIVE_SYS_SLOT, self.e.active)
        self.assertEqual(self.e.call(op="info")["pos"], len(prompt))

        # A request for another conversation still gets the sys snapshot back.
        other = prompt[:30] + [500, 501, 502]
        fed = self.e.prepare(other)
        self.assertEqual(fed, 3)
        self.assertTrue(self.e.last_cache.startswith("snap@"), self.e.last_cache)

    def test_active_snapshots_cleared_when_fg_state_lost(self):
        self.e.active = {serve_engine.ACTIVE_SYS_SLOT: [1, 2, 3]}
        self.e.fg_saved_tokens = None
        self.e.live_owner = "candidate"
        self.e.ensure_active_live()
        self.assertEqual(self.e.tokens, [])
        self.assertEqual(self.e.active, {})
        self.assertEqual(self.e.live_owner, "active")

    def test_rollback_without_snapshot_is_noop(self):
        self.e.prompt_snapshot = None
        self.e.call(op="feed", ids=[1, 2, 3])
        self.e.rollback_to_prompt()  # must not raise or touch state
        self.assertEqual(self.e.call(op="info")["pos"], 3)

    def test_chunked_feed_advances_progress_base(self):
        # Regression: chunked feeds must keep the cumulative progress base in
        # sync, or the prefill display freezes at the first chunk boundary.
        prompt = list(range(100, 100 + 2 * serve_engine.FEED_CHUNK + 100))
        self.e.preempt = True
        self.e._start_progress(len(prompt), 0, "miss")
        self.e._feed_range(prompt, 0, len(prompt))
        self.assertEqual(self.e._progress_ctx["base"], len(prompt))
        self.e._finish_progress()

    def test_prefill_preemption_without_checkpoint_resets(self):
        prompt = list(range(100, 100 + 2 * serve_engine.FEED_CHUNK + 100))
        self.e.preempt = True
        n = {"calls": 0}

        def preempted():
            n["calls"] += 1
            return n["calls"] >= 2  # superseded after the second feed chunk

        with self.assertRaises(serve_engine.Preempted):
            self.e.prepare(prompt, preempted=preempted)
        self.assertEqual(self.e.tokens, [])
        self.assertIsNone(self.e.prompt_snapshot)
        self.assertEqual(self.e.call(op="info")["pos"], 0)

    def test_prefill_preemption_restores_last_checkpoint(self):
        prompt = list(range(100, 100 + 2 * serve_engine.FEED_CHUNK + 100))
        split = serve_engine.FEED_CHUNK
        self.e.preempt = True
        n = {"calls": 0}

        def preempted():
            n["calls"] += 1
            return n["calls"] >= 3  # checkpoint feed + two chunks of the tail

        with self.assertRaises(serve_engine.Preempted):
            self.e.prepare(prompt, split=split, preempted=preempted)
        # The engine rewound to the active_split checkpoint taken mid-prepare.
        self.assertEqual(self.e.tokens, prompt[:split])
        self.assertEqual(self.e.call(op="info")["pos"], split)
        self.assertIsNone(self.e.prompt_snapshot)
        self.assertIn(serve_engine.ACTIVE_SPLIT_SLOT, self.e.active)

    def test_feed_range_does_not_split_images(self):
        recorded = []
        self.e._feed_slice = lambda p, s, en, images=None: recorded.append((s, en))
        self.e.preempt = True
        prompt = list(range(3 * serve_engine.FEED_CHUNK))
        images = [{"offset": serve_engine.FEED_CHUNK - 96, "n_vis": 300,
                   "width": 8, "height": 8, "rgb_b64": ""}]
        self.e._feed_range(prompt, 0, len(prompt), images=images)
        # First chunk boundary (4096) falls inside the image span [4000, 4300)
        # and must be extended past it.
        self.assertEqual(recorded[0], (0, serve_engine.FEED_CHUNK + 204))
        self.assertEqual(recorded[1][0], serve_engine.FEED_CHUNK + 204)

    def test_no_chunking_without_preempt(self):
        # Regression: chunked feeds cost ~30% prefill throughput on the iGPU,
        # so without --preempt the prefill goes in a single feed call.
        prompt = list(range(100, 100 + 2 * serve_engine.FEED_CHUNK + 100))
        recorded = []
        self.e._feed_slice = lambda p, s, en, images=None: recorded.append((s, en))
        self.e.prepare(prompt)
        self.assertEqual(recorded, [(0, len(prompt))])
        self.e.preempt = True
        self.e.call(op="reset")
        self.e.tokens = []
        self.e.active = {}
        recorded.clear()
        self.e.prepare(prompt)
        expected_chunks = -(-len(prompt) // serve_engine.FEED_CHUNK)  # ceil
        self.assertEqual(len(recorded), expected_chunks)

    def test_custom_preempt_chunk_size(self):
        # --preempt-chunk tunes the cancellation granularity vs feed overhead.
        self.e.preempt = True
        self.e.preempt_chunk = 1000
        recorded = []
        self.e._feed_slice = lambda p, s, en, images=None: recorded.append((s, en))
        prompt = list(range(2500))
        self.e._feed_range(prompt, 0, len(prompt))
        self.assertEqual(recorded, [(0, 1000), (1000, 2000), (2000, 2500)])

    def test_prefill_preemption_rewinds_to_older_snapshot(self):
        # No checkpoint is taken in the preempted prepare, but the previous
        # prompt's rewind point lies along the new prompt: keep it, do not reset.
        p1 = list(range(100, 400))
        self.e.prepare(p1)
        answer = [7, 8, 9]
        self.e.call(op="feed", ids=answer)
        self.e.tokens = p1 + answer
        self.e.active = {}  # only the end-of-prompt rewind point is left
        p2 = p1 + answer + list(range(1000, 1000 + 2 * serve_engine.FEED_CHUNK))
        self.e.preempt = True
        n = {"calls": 0}

        def preempted():
            n["calls"] += 1
            return n["calls"] >= 1  # superseded after the first feed chunk

        with self.assertRaises(serve_engine.Preempted):
            self.e.prepare(p2, preempted=preempted)
        self.assertEqual(self.e.tokens, p1)
        self.assertEqual(self.e.call(op="info")["pos"], len(p1))
        self.assertIsNone(self.e.prompt_snapshot)
        # the next request continues from the rewind point, not from scratch
        self.assertEqual(self.e.prepare(p2), len(p2) - len(p1))
        self.assertEqual(self.e.last_cache, "live@%d" % len(p1))

    def test_handler_disconnect_rolls_back_real_model_run(self):
        class DisconnectWriter(io.BytesIO):
            def write(self, data):
                if b'"content"' in data:
                    raise BrokenPipeError("client disconnected mid SSE")
                return super().write(data)

        first_ids = list(range(100, 140))
        prompt_ids = list(first_ids)
        model = serve_generation.Model.__new__(serve_generation.Model)
        model.name = "stub"
        model.is_inkling = False
        model.is_qwen4 = False
        model.eos = self.e.eos
        model.engine = self.e
        model.tok = types.SimpleNamespace(decode=lambda ids, **kw: "x" * len(ids))
        model.compaction_config = compaction.CompactionConfig(mode="off")
        model.prepare_chat = lambda body, ephemeral=False, tkw=None: (
            "hi", list(prompt_ids), [], ({}, {}, None, 0))
        model.template_kwargs = lambda body, ephemeral=False: {}
        model.chat_reasoning_budget = lambda body, ephemeral: -1
        model.compute_splits = lambda body, ids, prep_ctx=None: (None, None, None, None)
        model.notify_turn_finished = lambda *a, **k: None
        model._count_text_tokens = lambda s: 0
        captured_stats = []
        run_model = model.run

        def capture_stats(*args, **kwargs):
            captured_stats.append(kwargs["stats_out"])
            yield from run_model(*args, **kwargs)

        model.run = capture_stats

        def handler(wfile):
            body = {"messages": [{"role": "user", "content": "hi"}],
                    "stream": True, "max_tokens": 3}
            data = json.dumps(body).encode()
            h = serve_http_api.Handler.__new__(serve_http_api.Handler)
            h.path = "/v1/chat/completions"
            h.requestline = "POST /v1/chat/completions HTTP/1.1"
            h.request_version = "HTTP/1.1"
            h.command = "POST"
            h.client_address = ("127.0.0.1", 51000)
            h.log_message = lambda *a: None
            h.headers = {"Content-Length": str(len(data))}
            h.rfile = io.BytesIO(data)
            h.wfile = wfile
            h.model = model
            return h

        handler(DisconnectWriter()).do_POST()
        self.assertTrue(self.e.lock.acquire(blocking=False), "engine lock held after disconnect")
        self.e.lock.release()
        self.assertEqual(self.e.tokens, first_ids)
        self.assertEqual(self.e.call(op="info")["pos"], len(first_ids))

        prompt_ids[:] = first_ids + [300, 301]
        out = io.BytesIO()
        handler(out).do_POST()
        data = out.getvalue()
        self.assertTrue(data.startswith(b"HTTP/1.1 200"), data[:80])
        self.assertIn(b"data: [DONE]", data)
        self.assertEqual(len(captured_stats), 2)
        self.assertIsNot(captured_stats[0], captured_stats[1])
        self.assertEqual(captured_stats[-1]["cache"], "live@%d" % len(first_ids))


class TestPreemptedHTTP(unittest.TestCase):
    """A superseded request gets an answer instead of a silent keep-alive hang."""

    def _handler(self, stream, preempt=True, seen=None):
        def run(*a, serial=None, **k):
            if seen is not None:
                seen.append(serial)
            yield "partial", None
            if serial is not None:
                yield "", None  # finish None = superseded
                return
            stats_out = k.get("stats_out")
            if stats_out is not None:
                stats_out.update({
                    "prompt_tokens": 2, "original_prompt_tokens": 2, "effective_prompt_tokens": 2,
                    "prefilled": 2, "prefill_s": 0.01, "cache": "miss", "decode_s": 0.02,
                    "tok_s": 50.0, "spec_str": "", "completion_tokens": 1, "cached_tokens": 0,
                })
            yield "", "stop"

        model = types.SimpleNamespace(
            name="stub",
            is_inkling=False,
            engine=types.SimpleNamespace(begin_fg_wait=lambda: 1, end_fg_wait=lambda: None,
                                         capacity=4096, preempt=preempt),
            prepare_chat=lambda body, ephemeral=False, tkw=None: ("hi", [1, 2], [], ({}, {}, None, 0)),
            compute_splits=lambda body, ids, prep_ctx=None: (None, None, None, None),
            run=run,
            compaction_config=compaction.CompactionConfig(mode="off"),
            _count_text_tokens=lambda s: 0,
            template_kwargs=lambda *a, **k: {},
            chat_reasoning_budget=lambda *a, **k: -1,
            notify_turn_finished=lambda *a, **k: None,
        )
        body = {"messages": [{"role": "user", "content": "hi"}], "stream": stream}
        data = json.dumps(body).encode()
        h = serve_http_api.Handler.__new__(serve_http_api.Handler)
        h.path = "/v1/chat/completions"
        h.requestline = "POST /v1/chat/completions HTTP/1.1"
        h.request_version = "HTTP/1.1"
        h.command = "POST"
        h.client_address = ("127.0.0.1", 51000)
        h.log_message = lambda *a: None
        h.headers = {"Content-Length": str(len(data))}
        h.rfile = io.BytesIO(data)
        h.wfile = io.BytesIO()
        h.model = model
        return h

    def test_stream_gets_sse_error_and_terminating_chunk(self):
        h = self._handler(stream=True)
        h.do_POST()
        out = h.wfile.getvalue()
        self.assertTrue(out.startswith(b"HTTP/1.1 200"))
        self.assertIn(b'"type": "request_superseded"', out)
        self.assertNotIn(b"[DONE]", out)
        self.assertTrue(out.endswith(b"0\r\n\r\n"))

    def test_non_stream_gets_409(self):
        h = self._handler(stream=False)
        h.do_POST()
        out = h.wfile.getvalue()
        self.assertTrue(out.startswith(b"HTTP/1.1 409"))
        self.assertIn(b"request_superseded", out)

    def test_without_preempt_flag_requests_are_not_preemptible(self):
        seen = []
        h = self._handler(stream=False, preempt=False, seen=seen)
        h.do_POST()
        self.assertEqual(seen, [None])
        self.assertTrue(h.wfile.getvalue().startswith(b"HTTP/1.1 200"))


if __name__ == "__main__":
    unittest.main()