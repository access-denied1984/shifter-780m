#!/usr/bin/env python3
"""tool_choice "required" and a named function: thinking stays free, then exactly one call is forced."""

import io
import json
import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compaction import CompactionConfig  # noqa: E402
from shifter_serve import tool_grammar  # noqa: E402
from shifter_serve.engine import Engine  # noqa: E402
from shifter_serve.generation import Model  # noqa: E402
from shifter_serve.http_api import Handler  # noqa: E402

EOS, TRIGGER, OPEN, CLOSE, END, THINK, BODY, TEXT = range(8)
PIECES = {TRIGGER: "<tool_call>", OPEN: "<think>", CLOSE: "</think>", END: "</tool_call>", THINK: "hm ",
          BODY: "\n<function=ls>\n</function>\n", TEXT: "text"}
BASE = {"trigger": TRIGGER, "think_open": OPEN, "think_close": CLOSE}
CALL = [TRIGGER, BODY, END]
CHAT_NAMED = {"type": "function", "function": {"name": "ls"}}
RESPONSES_NAMED = {"type": "function", "name": "ls"}


class Worker:
    """serve.cpp's decode rules: a stop token comes back uncommitted and leaves nothing pending, a full
    speculative round leaves its next sample pending, and force_token is refused while one is."""

    def __init__(self, samples):
        self.samples, self.pending, self.stop = iter(samples), None, set()
        self.kv, self.saved, self.ops, self.begins = [], [], [], []

    def draw(self):
        tok, self.pending = self.pending, None
        return next(self.samples) if tok is None else tok

    def commit(self, tok):
        if tok not in self.stop:
            self.kv.append(tok)
        return tok not in self.stop

    def __call__(self, op, **kw):
        self.ops.append(op)
        if op == "begin":
            self.begins.append(kw)
            self.stop, self.pending = set(kw["stop"]), None
        elif op == "restore":
            self.kv, self.pending = list(self.saved), None
        elif op == "next":
            if "force_token" in kw and self.pending is not None:
                raise AssertionError("force_token not allowed with pending token")
            tok = kw["force_token"] if "force_token" in kw else self.draw()
            return {"tok": tok, "consumed": self.commit(tok)}
        elif op == "next_spec":
            toks, cons = [], [True]
            while cons[-1] and len(toks) < min(kw["max"], 4):
                toks.append(self.draw())
                cons.append(self.commit(toks[-1]))
            if cons[-1] and kw["max"] > 1:
                self.pending = next(self.samples)
            return {"toks": toks, "consumed": cons[1:], "drafted": len(toks) - 1, "accepted": len(toks) - 1}
        return {"ok": True}


def make_model(samples, in_think=True, spec_k=3, budget=-1):
    """A Model and an Engine over a scripted worker; the prompt is one token, or two with an open block."""
    worker = Worker(samples)
    e = Engine.__new__(Engine)
    e.eos, e.spec_k, e.capacity, e.lock, e.call = (EOS,), spec_k, 256, threading.RLock(), worker
    e.preempt, e.fg_waiting, e.last_cached_tokens, e.last_cache = False, 0, 0, "miss"
    e.caps, e.token_table = {"tool_grammar": True}, {}
    e.begin_fg_wait = e.end_fg_wait = lambda: None

    def prepare(prompt, **kw):
        e.tokens, e.prompt_snapshot = list(prompt), list(prompt)
        worker.kv, worker.saved = list(prompt), list(prompt)
        return len(prompt)
    e.prepare = prepare
    m = Model.__new__(Model)
    m.name, m.engine, m.eos, m.is_inkling, m.is_qwen4 = "stub", e, e.eos, False, True
    m.tool_grammar_base, m.tool_call_end = dict(BASE), END
    m.tok = SimpleNamespace(decode=lambda ids, **kw: "".join(PIECES[t] for t in ids))
    m.compaction_config = CompactionConfig(mode="off")
    m.reasoning_budget = budget
    prompt = ("p<think>\n", [TEXT, OPEN]) if in_think else ("p", [TEXT])
    m.prepare_chat = lambda body, ephemeral=False, tkw=None: (*prompt, [], ({}, {}, None, 0))
    m.reasoning_close_token = lambda prompt, ids, tkw: CLOSE
    m.compute_splits = lambda body, ids, prep_ctx=None: (None,) * 4
    m.template_kwargs = lambda *a, **k: {}
    m.notify_turn_finished = lambda *a, **k: None
    m._count_text_tokens = lambda text: len(text.split())
    return m


def tools(*names):
    return [{"type": "function", "function": {"name": n}} for n in names]


def post(model, path="/v1/chat/completions", wfile=None, **body):
    if path == "/v1/responses":
        body = dict({"input": "hi", "tools": [dict(RESPONSES_NAMED)]}, **body)
    else:
        body = dict({"messages": [{"role": "user", "content": "hi"}], "tools": tools("ls")}, **body)
    data = json.dumps(body).encode()
    h = Handler.__new__(Handler)
    h.path, h.command, h.requestline, h.request_version = path, "POST", "POST " + path, "HTTP/1.1"
    h.client_address, h.log_message = ("127.0.0.1", 1), lambda *a: None
    h.headers, h.rfile = {"Content-Length": str(len(data))}, io.BytesIO(data)
    h.wfile, h.model = wfile or io.BytesIO(), model
    h.do_POST()
    head, body = h.wfile.getvalue().split(b"\r\n\r\n", 1)
    return int(head.split()[1]), body


def events(body):
    return [json.loads(line[6:]) for line in body.splitlines() if line.startswith(b"data: {")]


class TestGenerateCall(unittest.TestCase):
    def run_model(self, samples, choice="required", budget=None, in_think=True, spec_k=3, **body):
        """Run a request over `samples`; returns (the reply's text, finish, stats, model, worker)."""
        m = make_model(samples, in_think, spec_k)
        w, stats = m.engine.call, {}
        pieces = list(m.run([TEXT, OPEN] if in_think else [TEXT],
                            dict({"tools": tools("ls"), "tool_choice": choice, "seed": 7}, **body),
                            reasoning_budget=None if budget is None else (budget, CLOSE), stats_out=stats))
        self.assertEqual(m.engine.tokens, w.kv)   # the prefix-cache bookkeeping is what the KV holds
        self.assertEqual(stats["spec_rounds"], w.ops.count("next_spec"))
        return "".join(p for p, _ in pieces), pieces[-1][1], stats, m, w

    def assert_reply(self, reply, toks, finish="stop"):
        text, got, stats, *_ = reply
        self.assertEqual((text, got), ("".join(PIECES[t] for t in toks), finish))
        self.assertEqual(stats["completion_tokens"], len(toks))

    def test_the_call_follows_the_close_or_a_stop_at_any_offset_of_a_round(self):
        for n in range(10):
            for last in (CLOSE, EOS):
                for spec_k in (3, 0):
                    with self.subTest(n=n, last=last, spec_k=spec_k):
                        reply = self.run_model([THINK] * n + [last, BODY, END, TEXT], spec_k=spec_k)
                        self.assert_reply(reply, [THINK] * n + [CLOSE] + CALL)
                        *_, m, w = reply
                        self.assertEqual(w.kv, [TEXT, OPEN] + [THINK] * n + [CLOSE, TRIGGER, BODY])
                        first, second = w.begins
                        self.assertEqual((first["stop"], second["stop"]), ([EOS, CLOSE], [EOS, END]))
                        self.assertEqual((first["seed"], "seed" in second), (7, False))   # the rng is not rewound
                        self.assertNotIn("grammar", first)
                        self.assertEqual(second["grammar"], dict(BASE, in_think=True, tools=[
                            {"name": "ls", "params": None, "required": []}]))
                        self.assertEqual({k: v for k, v in first.items() if k not in ("stop", "seed")},
                                         {k: v for k, v in second.items() if k not in ("stop", "grammar")})
                        self.assertEqual(w.ops[1], "next_spec" if spec_k else "next")   # speculation stays on

    def test_without_thinking_the_call_comes_first(self):
        reply = self.run_model([BODY, END, TEXT], in_think=False)
        self.assert_reply(reply, CALL)
        self.assertEqual([(b["stop"], b["seed"]) for b in reply[-1].begins], [([EOS, END], 7)])

    def test_one_call_whatever_the_choice_and_the_budget(self):
        for choice in ("required", CHAT_NAMED, RESPONSES_NAMED):
            for budget in (None, 0, 1, 2, 5, 50):
                for stop in (None, ["zzz"]):   # a stop string turns speculation off
                    with self.subTest(choice=choice, budget=budget, stop=stop):
                        n = 9 if budget in (None, 50) else budget
                        samples = [THINK] * n + ([CLOSE] if n == 9 else []) + [BODY, END, BODY, END, EOS]
                        self.assert_reply(self.run_model(samples, choice, budget, stop=stop),
                                          [THINK] * n + [CLOSE] + CALL)

    def test_max_tokens_cuts_at_every_length(self):
        full = [THINK] * 6 + [CLOSE] + CALL
        for budget in (None, 6, 50):
            samples = [THINK] * 6 + ([] if budget == 6 else [CLOSE]) + [BODY, END] + [TEXT] * 9
            for limit in range(1, len(full) + 2):
                with self.subTest(budget=budget, limit=limit):
                    self.assert_reply(self.run_model(samples, budget=budget, max_tokens=limit), full[:limit],
                                      "stop" if limit >= len(full) else "length")

    def test_a_client_stop_string_cuts_either_part(self):
        for stop, want in (("m hm", "hm "), ("<function", "hm hm hm </think><tool_call>\n")):
            text, finish, *_ = self.run_model([THINK] * 3 + [CLOSE, BODY, END], stop=stop)
            self.assertEqual((text, finish), (want, "stop"))

    def test_the_counters_cover_both_parts(self):
        _, _, stats, m, w = self.run_model([THINK] * 9 + [CLOSE] + [BODY] * 9 + [END])
        split = w.ops.index("begin", 1)
        rounds = w.ops[:split].count("next_spec"), w.ops[split:].count("next_spec")
        self.assertGreater(min(rounds), 1)
        self.assertEqual(stats["spec_rounds"], sum(rounds))
        self.assertGreater(stats["spec_drafted"], 9)   # more than either part can draft
        # /slots after the reply: every token of both parts, the forced ones included.
        self.assertEqual(m.slots_payload()[0]["next_token"][0]["n_decoded"], 9 + 1 + 1 + 9 + 1)

    def test_a_disconnect_in_either_part_rewinds_to_the_prompt(self):
        for after in range(1, 7):
            with self.subTest(after=after):
                m = make_model([THINK] * 3 + [CLOSE, BODY, END])
                run = m.run([TEXT, OPEN], {"tools": tools("ls"), "tool_choice": "required"})
                for _ in range(after):
                    next(run)
                run.close()
                self.assertEqual(m.engine.tokens, [TEXT, OPEN])
                self.assertEqual(m.engine.call.kv, [TEXT, OPEN])


class TestToolChoice(unittest.TestCase):
    def test_forms(self):
        for choice, want in (("required", (True, None)), (CHAT_NAMED, (True, "ls")), (RESPONSES_NAMED, (True, "ls"))):
            self.assertEqual(tool_grammar.forced_call(choice), want)

    def test_other_values_decode_as_auto(self):
        def begins(**body):
            m = make_model([THINK, CLOSE, TEXT, EOS])
            self.assertEqual(post(m, seed=7, **body)[0], 200)
            return m.engine.call.begins
        auto = begins()
        self.assertEqual([(b["stop"], b["grammar"]["tools"][0]["name"]) for b in auto], [([EOS], "ls")])
        self.assertEqual(set(auto[0]["grammar"]), {*BASE, "in_think", "tools"})   # nothing new for the worker
        for choice in (None, "auto", "any", 7, [], {}, {"type": "allowed_tools", "mode": "required", "tools": []}):
            with self.subTest(choice=choice):
                self.assertEqual(begins(tool_choice=choice), auto)
        self.assertNotIn("grammar", begins(tool_choice="none")[0])

    def test_a_named_function_is_the_only_one_in_the_grammar(self):
        # "a>b" cannot be written in the call form, which does not matter to a call of "ls".
        for choice in (CHAT_NAMED, RESPONSES_NAMED):
            m = make_model([CLOSE, BODY, END])
            self.assertEqual(post(m, tools=tools("a>b", "cat", "ls"), tool_choice=choice)[0], 200)
            self.assertEqual([t["name"] for t in m.engine.call.begins[-1]["grammar"]["tools"]], ["ls"])


class TestHttp(unittest.TestCase):
    SAMPLES = [THINK, CLOSE, BODY, END, BODY, END, EOS]

    def test_chat(self):
        for choice in ("required", CHAT_NAMED):
            for budget, samples in ((-1, self.SAMPLES), (1, [THINK, BODY, END, BODY, END])):
                with self.subTest(choice=choice, budget=budget):
                    _, body = post(make_model(samples, budget=budget), tool_choice=choice)
                    reply = json.loads(body)["choices"][0]
                    self.assertEqual(reply["finish_reason"], "tool_calls")
                    self.assertEqual([c["function"] for c in reply["message"]["tool_calls"]],
                                     [{"name": "ls", "arguments": "{}"}])
                    self.assertEqual((reply["message"]["reasoning_content"], reply["message"]["content"]), ("hm ", ""))

                    _, body = post(make_model(samples, budget=budget), tool_choice=choice, stream=True)
                    choices = [e["choices"][0] for e in events(body)]
                    calls = [c for ch in choices for c in ch["delta"].get("tool_calls", [])]
                    self.assertEqual([c["function"] for c in calls], [{"name": "ls", "arguments": "{}"}])
                    self.assertEqual("".join(ch["delta"].get("reasoning_content", "") for ch in choices), "hm ")
                    self.assertEqual("".join(ch["delta"].get("content", "") for ch in choices), "")
                    self.assertEqual(choices[-1]["finish_reason"], "tool_calls")

    def test_responses(self):
        for choice in ("required", RESPONSES_NAMED):
            with self.subTest(choice=choice):
                _, body = post(make_model(self.SAMPLES), "/v1/responses", tool_choice=choice)
                _, stream = post(make_model(self.SAMPLES), "/v1/responses", tool_choice=choice, stream=True)
                for reply in (json.loads(body), events(stream)[-1]["response"]):
                    self.assertEqual(reply["status"], "completed")
                    self.assertEqual([(o["type"], o.get("name")) for o in reply["output"]],
                                     [("reasoning", None), ("function_call", "ls")])

    def test_a_client_that_goes_away_mid_call_leaves_the_prompt(self):
        class Gone(io.BytesIO):
            def write(self, data):
                if b"hm " in data:
                    raise BrokenPipeError
                return super().write(data)
        m = make_model([THINK] * 9 + self.SAMPLES)
        post(m, wfile=Gone(), tool_choice="required", stream=True)
        self.assertEqual((m.engine.tokens, m.engine.call.kv), ([TEXT, OPEN], [TEXT, OPEN]))

    def test_a_call_that_cannot_be_forced_is_a_400_before_the_stream(self):
        def base(**ids):
            return lambda m: setattr(m, "tool_grammar_base", dict(BASE, **ids))
        many = {"properties": {f"p{i}": {} for i in range(tool_grammar.TOOL_GRAMMAR_MAX_PARAMS + 1)}}
        cases = {
            "no tools": dict(tools=[]),
            "no function tools": dict(tools=[{"type": "retrieval"}]),
            "a title prompt without tools": dict(tools=[], messages=[
                {"role": "system", "content": "You are a title generator"}, {"role": "user", "content": "hi"}]),
            "unknown function": dict(tool_choice={"type": "function", "function": {"name": "nope"}}),
            "no name": dict(tool_choice={"type": "function"}),
            "no name, chat form": dict(tool_choice={"type": "function", "function": {}}),
            "a name the form cannot carry": dict(tools=tools("ls", "a>b")),
            "too many parameters": dict(tools=[{"type": "function", "function": {"name": "ls", "parameters": many}}]),
            "no grammar": dict(change=lambda m: setattr(m, "tool_grammar_base", None)),
            "table refused": dict(change=lambda m: m.engine.caps.update(tool_grammar=False)),
            "no call end": dict(change=lambda m: setattr(m, "tool_call_end", None)),
            "no think close": dict(change=base(think_close=None)),
            "no think tags": dict(change=base(think_open=None, think_close=None)),
        }
        for name, case in cases.items():
            change = case.pop("change", lambda m: None)
            for stream in (False, True):
                with self.subTest(name, stream=stream):
                    m = make_model([])
                    change(m)
                    status, body = post(m, **dict({"tool_choice": "required", "stream": stream}, **case))
                    self.assertEqual(status, 400)
                    self.assertEqual(json.loads(body)["error"]["type"], "invalid_request_error")
                    self.assertEqual(m.engine.call.ops, [])
        for choice in (dict(RESPONSES_NAMED, name="nope"), {"type": "function"}):
            self.assertEqual(post(make_model([]), "/v1/responses", tool_choice=choice, stream=True)[0], 400)

    def test_without_an_open_block_the_think_tags_are_not_needed(self):
        m = make_model([BODY, END], in_think=False)
        m.tool_grammar_base = dict(BASE, think_open=None, think_close=None)
        self.assertEqual(post(m, tool_choice="required")[0], 200)


if __name__ == "__main__":
    unittest.main()
