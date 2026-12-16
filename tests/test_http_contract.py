#!/usr/bin/env python3
"""HTTP contract tests for prefill events and usage reporting in serve.py."""

import io
import json
import os
import sys
import types
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import compaction  # noqa: E402
from shifter_serve.http_api import Handler  # noqa: E402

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
        stats={"prompt_tokens": 2, "original_prompt_tokens": 2, "effective_prompt_tokens": 2,
               "prefilled": 2, "prefill_s": 0.01, "cache": "miss", "decode_s": 0.02,
               "tok_s": 50.0, "spec_str": "", "completion_tokens": 1, "cached_tokens": 0},
        compaction_config=compaction.CompactionConfig(mode="off"),
        _count_text_tokens=lambda s: 0,
        template_kwargs=lambda *a, **k: {},
        chat_reasoning_budget=lambda *a, **k: -1,
        notify_turn_finished=lambda *a, **k: None,
    )


def post_chat(body):
    data = json.dumps(body).encode()
    handler = Handler.__new__(Handler)
    handler.path = "/v1/chat/completions"
    handler.requestline = "POST /v1/chat/completions HTTP/1.1"
    handler.request_version = "HTTP/1.1"
    handler.command = "POST"
    handler.client_address = ("127.0.0.1", 51000)
    handler.log_message = lambda *a: None
    handler.headers = {"Content-Length": str(len(data))}
    handler.rfile = io.BytesIO(data)
    handler.wfile = io.BytesIO()
    handler.model = make_model()
    handler.do_POST()
    return handler.wfile.getvalue()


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


if __name__ == "__main__":
    unittest.main()
