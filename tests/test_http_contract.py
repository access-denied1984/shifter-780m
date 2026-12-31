#!/usr/bin/env python3
"""HTTP contract tests for prefill events and usage reporting in serve.py."""

import io
import json
import os
import sys
import threading
import types
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import compaction  # noqa: E402
from shifter_serve.engine import ClientGone, Engine  # noqa: E402
from shifter_serve.metrics import Metrics  # noqa: E402
from shifter_serve.generation import Model  # noqa: E402
from shifter_serve.http_api import Handler  # noqa: E402
from shifter_serve.output import parse_tool_calls as real_parse_tool_calls  # noqa: E402

CHAT_BODY = {"messages": [{"role": "user", "content": "hi"}]}
PREFILL_INFO = {
    "done": 5,
    "total": 10,
    "prompt_tokens": 10,
    "cached_tokens": 0,
    "cache": "miss",
    "percent": 50.0,
    "tok_s": 100.0,
    "elapsed_s": 0.05,
    "eta_s": 0.05,
}


def prefilling_run(*args, **kwargs):
    on_progress = kwargs.get("on_progress")
    if on_progress is not None:
        on_progress(dict(PREFILL_INFO))
    stats_out = kwargs.get("stats_out")
    if stats_out is not None:
        stats_out.update({
            "prompt_tokens": 2, "original_prompt_tokens": 2, "effective_prompt_tokens": 2,
            "prefilled": 2, "prefill_s": 0.01, "cache": "miss", "decode_s": 0.02,
            "tok_s": 50.0, "spec_str": "", "completion_tokens": 1, "cached_tokens": 0,
        })
    yield "hi", "stop"


def make_model():
    return types.SimpleNamespace(
        name="stub",
        is_inkling=False,
        engine=types.SimpleNamespace(begin_fg_wait=lambda: None, end_fg_wait=lambda: None,
                                     capacity=4096, preempt=False),
        prepare_chat=lambda body, ephemeral=False, tkw=None: ("hi", [1, 2], [], ({}, {}, None, 0)),
        compute_splits=lambda body, ids, prep_ctx=None: (None, None, None, None),
        run=prefilling_run,
        compaction_config=compaction.CompactionConfig(mode="off"),
        _count_text_tokens=lambda s: 0,
        template_kwargs=lambda *a, **k: {},
        chat_reasoning_budget=lambda *a, **k: -1,
        notify_turn_finished=lambda *a, **k: None,
    )


def post_chat(body, model=None, path="/v1/chat/completions"):
    data = json.dumps(body).encode()
    handler = Handler.__new__(Handler)
    handler.path = path
    handler.requestline = "POST %s HTTP/1.1" % path
    handler.request_version = "HTTP/1.1"
    handler.command = "POST"
    handler.client_address = ("127.0.0.1", 51000)
    handler.log_message = lambda *a: None
    handler.headers = {"Content-Length": str(len(data))}
    handler.rfile = io.BytesIO(data)
    handler.wfile = io.BytesIO()
    handler.model = model if model is not None else make_model()
    handler.do_POST()
    return handler.wfile.getvalue()


class ScriptedEngine:
    def __init__(self, runs):
        self.runs = list(runs)
        self.current = None
        self.lock = threading.Lock()
        self.capacity = 4096
        self.preempt = False
        self.stopping = False
        self.last_cached_tokens = 0
        self.last_cache = "miss"
        self.last_spec = (0, 0, 0)

    def begin_fg_wait(self):
        return None

    def end_fg_wait(self):
        return None

    def prepare(self, prompt_ids, **kwargs):
        self.current = self.runs.pop(0)
        self.last_cached_tokens = self.current["cached_tokens"]
        self.last_cache = self.current["cache"]
        return self.current["prefilled"]

    def generate(self, limit, sampling, **kwargs):
        for tok in self.current["tokens"]:
            yield tok


def make_run_model(runs, prompts):
    model = Model.__new__(Model)
    model.name = "stub"
    model.is_inkling = False
    model.is_qwen4 = False
    model.eos = {9}
    model.engine = ScriptedEngine(runs)
    model.tok = types.SimpleNamespace(
        decode=lambda ids, **kw: "".join(chr(65 + i) for i in ids))
    model.sampling = lambda body: {}
    prompt_iter = iter(prompts)
    model.prepare_chat = lambda body, ephemeral=False, tkw=None: (
        "hi", list(next(prompt_iter)), [], ({}, {}, None, 0))
    model.compute_splits = lambda body, ids, prep_ctx=None: (None, None, None, None)
    model.template_kwargs = lambda *a, **k: {}
    model.chat_reasoning_budget = lambda *a, **k: -1
    model.notify_turn_finished = lambda *a, **k: None
    model.compaction_config = compaction.CompactionConfig(mode="off")
    model._count_text_tokens = lambda text: len(text.split())
    return model


def make_interleaving_model(counts, text, post, **attrs):
    """Fake run that follows the stats_out contract, also writes a shared decoy
    (model.stats), and issues a second request after the first run's stats are set."""
    model = make_model()
    pending = list(counts)

    def run(*args, **kwargs):
        prompt, completion, cached = pending.pop(0)
        stats = {"prompt_tokens": prompt, "original_prompt_tokens": prompt,
                 "effective_prompt_tokens": prompt, "prefilled": prompt, "prefill_s": 0.0,
                 "cache": "miss", "decode_s": 0.0, "tok_s": 0.0, "spec_str": "",
                 "completion_tokens": completion, "cached_tokens": cached}
        kwargs["stats_out"].update(stats)
        model.stats = dict(stats)
        if pending:
            post(model)
        yield text, "stop"

    model.run = run
    model.__dict__.update(attrs)
    return model


def split_response(raw):
    head, body = raw.split(b"\r\n\r\n", 1)
    return head, body


def sse_events(raw):
    _, body = split_response(raw)
    events = []
    for line in body.splitlines():
        if line.startswith(b"data: "):
            payload = line[len(b"data: "):]
            if payload != b"[DONE]":
                events.append(json.loads(payload))
    return events


class TestPrefillSSE(unittest.TestCase):
    def test_prefill_progress_emits_sse_event(self):
        events = sse_events(post_chat(dict(CHAT_BODY, stream=True)))

        self.assertEqual(events[0]["choices"], [
            {"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}
        ])
        prefill = events[1]
        self.assertEqual(prefill["object"], "chat.completion.chunk")
        self.assertEqual(prefill["model"], "stub")
        self.assertTrue(prefill["id"].startswith("chatcmpl-"))
        self.assertEqual(prefill["choices"], [
            {"index": 0, "delta": {}, "finish_reason": None}
        ])
        self.assertEqual(prefill["prefill"], PREFILL_INFO)

    def test_each_prefill_opt_out_suppresses_event(self):
        variants = {
            "top_level_false": {"prefill_progress": False,
                                "stream_options": {"include_prefill": True}},
            "stream_option_false": {"prefill_progress": True,
                                   "stream_options": {"include_prefill": False}},
        }
        for name, options in variants.items():
            with self.subTest(name):
                events = sse_events(post_chat(dict(CHAT_BODY, stream=True, **options)))
                self.assertTrue(events)
                self.assertFalse(any("prefill" in event for event in events))
                self.assertEqual(events[-1]["choices"][0]["finish_reason"], "stop")


class TestUsageContract(unittest.TestCase):
    def test_stream_final_chunk_includes_usage(self):
        events = sse_events(post_chat(dict(CHAT_BODY, stream=True)))
        final = events[-1]

        self.assertEqual(final["choices"], [
            {"index": 0, "delta": {}, "finish_reason": "stop"}
        ])
        self.assertEqual(final["usage"], {
            "prompt_tokens": 2,
            "completion_tokens": 1,
            "total_tokens": 3,
            "prompt_tokens_details": {"cached_tokens": 0},
            "completion_tokens_details": {"reasoning_tokens": 0},
        })

    def test_non_stream_json_includes_usage(self):
        raw = post_chat(dict(CHAT_BODY))
        head, body = split_response(raw)
        payload = json.loads(body)

        self.assertTrue(head.startswith(b"HTTP/1.1 200"))
        self.assertEqual(payload["object"], "chat.completion")
        self.assertEqual(payload["choices"][0]["message"]["content"], "hi")
        self.assertEqual(payload["choices"][0]["finish_reason"], "stop")
        self.assertEqual(payload["usage"], {
            "prompt_tokens": 2,
            "completion_tokens": 1,
            "total_tokens": 3,
            "prompt_tokens_details": {"cached_tokens": 0},
            "completion_tokens_details": {"reasoning_tokens": 0},
        })

    def test_later_run_in_usage_gap_does_not_change_prior_usage(self):
        def usage_of(raw, stream):
            if stream:
                return sse_events(raw)[-1]["usage"]
            return json.loads(split_response(raw)[1])["usage"]

        for stream in (False, True):
            with self.subTest(stream=stream):
                model = make_run_model(
                    runs=(
                        {"tokens": [3, 4, 9], "prefilled": 2, "cached_tokens": 0, "cache": "miss"},
                        {"tokens": [5, 6, 7, 9], "prefilled": 1, "cached_tokens": 7, "cache": "live@7"},
                    ),
                    prompts=([1, 2], [1, 2, 3, 4]),
                )
                body = dict(CHAT_BODY, stream=stream)
                nested = {}
                first_call = [True]

                def parse_and_interleave(text, tools):
                    if first_call[0]:
                        first_call[0] = False
                        nested["raw"] = post_chat(dict(body), model=model)
                    return real_parse_tool_calls(text, tools)

                with mock.patch("shifter_serve.http_api.parse_tool_calls",
                                side_effect=parse_and_interleave):
                    first_raw = post_chat(dict(body), model=model)

                self.assertEqual(usage_of(nested["raw"], stream), {
                    "prompt_tokens": 4,
                    "completion_tokens": 3,
                    "total_tokens": 7,
                    "prompt_tokens_details": {"cached_tokens": 7},
                    "completion_tokens_details": {"reasoning_tokens": 0},
                })
                self.assertEqual(usage_of(first_raw, stream), {
                    "prompt_tokens": 2,
                    "completion_tokens": 2,
                    "total_tokens": 4,
                    "prompt_tokens_details": {"cached_tokens": 0},
                    "completion_tokens_details": {"reasoning_tokens": 0},
                })

    def test_inkling_stream_usage_uses_request_local_stats(self):
        post = lambda model: post_chat(dict(CHAT_BODY, stream=True), model=model)
        model = make_interleaving_model(
            [(11, 5, 3), (23, 8, 13)], "hi", post, is_inkling=True,
            prepare_chat=lambda body, ephemeral=False, tkw=None: (
                "p<|message_model|><|content_text|>", [1, 2], [], ({}, {}, None, 0)))

        raw = post(model)

        self.assertTrue(raw.startswith(b"HTTP/1.1 200"))
        self.assertEqual(sse_events(raw)[-1]["usage"], {
            "prompt_tokens": 11,
            "completion_tokens": 5,
            "total_tokens": 16,
            "prompt_tokens_details": {"cached_tokens": 3},
            "completion_tokens_details": {"reasoning_tokens": 0},
        })

    def test_raw_completion_usage_uses_request_local_stats(self):
        post = lambda model: post_chat({"prompt": "hello"}, model=model, path="/v1/completions")
        model = make_interleaving_model(
            [(11, 5, 3), (23, 8, 13)], "hi", post,
            tok=types.SimpleNamespace(
                encode=lambda text, add_special_tokens=False: types.SimpleNamespace(ids=[1, 2, 3])))

        raw = post(model)

        head, body = split_response(raw)
        self.assertTrue(head.startswith(b"HTTP/1.1 200"))
        payload = json.loads(body)
        self.assertEqual(payload["choices"][0]["text"], "hi")
        self.assertEqual(payload["usage"], {"prompt_tokens": 3, "completion_tokens": 5})
        # Same timings object as chat responses; the stub stats carry no
        # prefill/decode durations, so the rate fields stay zero.
        self.assertEqual(payload["timings"], {
            "cache_n": 3,
            "prompt_n": 11,
            "prompt_ms": 0.0,
            "prompt_per_token_ms": 0.0,
            "prompt_per_second": 0.0,
            "predicted_n": 5,
            "predicted_ms": 0.0,
            "predicted_per_token_ms": 0.0,
            "predicted_per_second": 0.0,
        })


class TestTimingsContract(unittest.TestCase):
    def test_stream_final_chunk_includes_timings(self):
        events = sse_events(post_chat(dict(CHAT_BODY, stream=True)))
        final = events[-1]

        self.assertEqual(final["choices"], [
            {"index": 0, "delta": {}, "finish_reason": "stop"}
        ])
        # prefill_s=0.01 for 2 uncached tokens, decode_s=0.02 for 1 completion
        # token: predicted rate uses predicted_n - 1 steps (the first token is
        # free, sampled from prefill's leftover logits), like llama.cpp.
        self.assertEqual(final["timings"], {
            "cache_n": 0,
            "prompt_n": 2,
            "prompt_ms": 10.0,
            "prompt_per_token_ms": 5.0,
            "prompt_per_second": 200.0,
            "predicted_n": 1,
            "predicted_ms": 20.0,
            "predicted_per_token_ms": 0.0,
            "predicted_per_second": 0.0,
        })

    def test_non_stream_json_includes_timings(self):
        payload = json.loads(split_response(post_chat(dict(CHAT_BODY)))[1])

        self.assertEqual(payload["timings"]["prompt_n"], 2)
        self.assertEqual(payload["timings"]["cache_n"], 0)
        self.assertEqual(payload["timings"]["predicted_n"], 1)

    def test_cached_tokens_and_spec_drafts(self):
        stats = {"prefilled": 4, "prefill_s": 0.2, "cached_tokens": 7,
                 "completion_tokens": 5, "decode_s": 0.4,
                 "spec_drafted": 12, "spec_accepted": 9}
        self.assertEqual(Handler._build_timings(None, stats), {
            "cache_n": 7,
            "prompt_n": 4,
            "prompt_ms": 200.0,
            "prompt_per_token_ms": 50.0,
            "prompt_per_second": 20.0,
            "predicted_n": 5,
            "predicted_ms": 400.0,
            "predicted_per_token_ms": 100.0,
            "predicted_per_second": 10.0,
            "draft_n": 12,
            "draft_n_accepted": 9,
        })


class TestMetrics(unittest.TestCase):
    def setUp(self):
        registry = mock.patch.object(Handler, "metrics", Metrics())
        registry.start()
        self.addCleanup(registry.stop)

    def scrape(self):
        handler = Handler.__new__(Handler)
        handler.path, handler.command = "/metrics/?probe=1", "GET"
        handler.requestline = "GET /metrics/?probe=1 HTTP/1.1"
        handler.request_version = "HTTP/1.1"
        handler.log_message = lambda *a: None
        handler.wfile = io.BytesIO()
        handler.do_GET()
        head, body = split_response(handler.wfile.getvalue())
        self.assertTrue(head.startswith(b"HTTP/1.1 200"))
        self.assertIn(b"Content-Type: text/plain; version=0.0.4", head)
        self.assertIn(f"Content-Length: {len(body)}".encode(), head)
        self.assertIn(b"# TYPE shifter_draft_rounds_total counter\n", body)
        self.assertIn(b"# TYPE shifter_in_flight gauge\n", body)
        return {key: float(value) for key, value in
                (line.split() for line in body.decode().splitlines() if not line.startswith("#"))}

    def test_rounds_skip_target_only_calls_and_reset(self):
        # Exercise both native generation paths with one empty speculative call.
        for ephemeral in (False, True):
            model = make_run_model([], [[1, 2]] * 2)
            e = model.engine = Engine.__new__(Engine)
            e.lock, e.preempt, e.capacity = threading.Lock(), False, 64
            e.spec_k, e.tokens, e.eos, e.active, e.generation = 3, [], [], {}, 0
            e.begin_fg_wait = e.end_fg_wait = e.ensure_active_live = lambda: None
            e.last_cache, e.last_cached_tokens = "miss", 0
            e.prepare = lambda *a, **k: 2
            e._start_progress = e._feed_slice = e._finish_progress = lambda *a, **k: None
            proposals = iter([3, 0, 2])

            def reply(op, **kwargs):
                if op == "next_spec":
                    return dict(toks=[7], consumed=[True], accepted=0, drafted=next(proposals))
                if op == "next":
                    return dict(tok=8, consumed=True)
                return dict(ok=True)

            e.call = reply
            body = dict(CHAT_BODY, max_tokens=3)
            if ephemeral:
                body["messages"] = [{"role": "system", "content": "Title generator"}]
            event = sse_events(post_chat(dict(body, stream=True), model))[-1]
            self.assertEqual(e.last_spec, (3, 0, 5))
            self.assertEqual(event["timings"]["draft_rounds"], 2)
            self.assertEqual(event["timings"]["draft_n_accepted"], 0)

            e.spec_k = 0
            raw = post_chat(body, model)
            self.assertNotIn("draft_rounds", json.loads(split_response(raw)[1])["timings"])
            self.assertEqual(e.last_draft_rounds, 0)
        totals = self.scrape()
        self.assertEqual(totals["shifter_requests_total"], 4)
        self.assertEqual(totals["shifter_draft_rounds_total"], 4)
        self.assertEqual(totals["shifter_draft_n_total"], 10)

    def test_rates_and_counts_across_endpoints(self):
        self.assertTrue(all(v == 0 for v in self.scrape().values()))
        model = make_model()
        model.tok = types.SimpleNamespace(encode=lambda *a, **kw: types.SimpleNamespace(ids=[1, 2]))
        post_chat({"prompt": "hello"}, model, "/v1/completions")
        post_chat({"input": "hello", "stream": True}, model, "/v1/responses")
        raw = post_chat(CHAT_BODY, model)
        totals = self.scrape()
        timings = json.loads(split_response(raw)[1])["timings"]
        for field in ("prompt_per_second", "predicted_per_second"):
            self.assertEqual(totals["shifter_" + field], timings[field])
        self.assertEqual(totals["shifter_prompt_n_total"], 6)
        self.assertEqual(totals["shifter_predicted_n_total"], 3)
        self.assertEqual(totals["shifter_prompt_ms_total"], 30)

    def test_failure_and_disconnect_release_in_flight(self):
        model = make_model()
        observed = []

        def disconnect(*args, **kwargs):
            observed.append(self.scrape()["shifter_in_flight"])
            raise ClientGone

        model.run = disconnect
        post_chat(CHAT_BODY, model)
        post_chat({}, path="/v1/completions")
        self.assertEqual(observed, [1])
        totals = self.scrape()
        self.assertEqual(totals["shifter_in_flight"], 0)
        self.assertEqual(totals["shifter_errors_total"], 1)
        self.assertEqual(totals["shifter_disconnects_total"], 1)
        self.assertEqual(totals["shifter_requests_total"], 2)
        self.assertEqual(totals["shifter_prompt_n_total"], 0)


if __name__ == "__main__":
    unittest.main()
