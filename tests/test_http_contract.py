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


if __name__ == "__main__":
    unittest.main()
