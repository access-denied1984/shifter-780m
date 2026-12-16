import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shifter_serve.engine import Engine
from shifter_serve.generation import Model


class TestReasoningBudget(unittest.TestCase):
    def run_budget(self, samples, spec_k=4, stop=None):
        calls = []
        samples = iter(samples)
        engine = Engine.__new__(Engine)
        engine.eos, engine.spec_k, engine.capacity = {0}, spec_k, 32
        engine.lock, engine.tokens = threading.RLock(), []
        engine.last_cached_tokens, engine.last_cache = 0, "miss"
        engine.prepare = lambda *args, **kwargs: 0

        def call(op, **kwargs):
            calls.append((op, kwargs.get("force_token")))
            if op == "begin":
                return {}
            if op == "next_spec":
                toks = [next(samples)]
                return {"toks": toks, "consumed": [toks[0] != 0], "pos": len(engine.tokens) + 1,
                        "drafted": 0, "accepted": 0}
            self.assertEqual(op, "next")
            tok = kwargs["force_token"] if "force_token" in kwargs else next(samples)
            return {"tok": tok, "consumed": tok != 0, "pos": len(engine.tokens) + (tok != 0)}

        engine.call = call
        model = Model.__new__(Model)
        model.engine, model.eos = engine, engine.eos
        model.is_inkling, model.is_qwen4 = False, True
        model.sampling = lambda body: {}
        pieces = {1: "\ufffd", 2: "</think" + ">", 3: "answer"}
        model.tok = SimpleNamespace(decode=lambda ids, **kw: "".join(pieces[t] for t in ids))
        stats = {}
        output = list(model.run([], {"stop": stop} if stop else {}, reasoning_budget=(1, 2),
                                stats_out=stats))
        self.assertEqual(output[-1], ("", "stop"))
        self.assertTrue("".join(text for text, _ in output).endswith("</think" + ">answer"))
        self.assertEqual(stats["completion_tokens"], len(engine.tokens))
        return calls, engine.tokens

    def test_exhaustion_forces_one_committed_close(self):
        calls, tokens = self.run_budget([1, 3, 0])
        self.assertEqual(calls, [("begin", None), ("next", None), ("next", 2),
                                 ("next_spec", None), ("next_spec", None)])
        self.assertEqual(tokens, [1, 2, 3])

    def test_natural_close_on_last_sample_does_not_force(self):
        calls, tokens = self.run_budget([2, 3, 0])
        self.assertEqual(calls, [("begin", None), ("next", None),
                                 ("next_spec", None), ("next_spec", None)])
        self.assertEqual(tokens, [2, 3])

    def test_spec_k_zero_keeps_plain_next(self):
        calls, tokens = self.run_budget([1, 3, 0], spec_k=0)
        self.assertEqual(calls, [("begin", None), ("next", None), ("next", 2),
                                 ("next", None), ("next", None)])
        self.assertEqual(tokens, [1, 2, 3])

    def test_stop_strings_keep_plain_next(self):
        calls, tokens = self.run_budget([1, 3, 0], stop=["zzz"])
        self.assertEqual(calls, [("begin", None), ("next", None), ("next", 2),
                                 ("next", None), ("next", None)])
        self.assertEqual(tokens, [1, 2, 3])

    def test_max_tokens_is_shared_across_the_switch(self):
        calls = []
        samples = iter([1, 2, 3])
        engine = Engine.__new__(Engine)
        engine.eos, engine.spec_k, engine.tokens = {0}, 4, []

        def call(op, **kwargs):
            calls.append((op, kwargs.get("max")))
            if op == "begin":
                return {}
            if op == "next_spec":
                toks = [next(samples) for _ in range(kwargs["max"])]
                return {"toks": toks, "consumed": [True] * len(toks), "pos": 0,
                        "drafted": 0, "accepted": 0}
            return {"tok": next(samples), "consumed": True, "pos": 0}

        engine.call = call
        budget_active = lambda: False
        items = list(engine.generate(3, {}, reasoning_budget=lambda: None,
                                     budget_active=budget_active))
        self.assertEqual(items, [(1, True), (2, True), (3, True)])
        self.assertEqual(calls, [("begin", None), ("next", None), ("next_spec", 2)])

    def test_a_token_the_worker_did_not_commit_is_reported_as_such(self):
        # At the capacity edge next_spec returns a token with consumed false that isn't a stop
        # token; after the switch it must still come back as not consumed.
        engine = Engine.__new__(Engine)
        engine.eos, engine.spec_k, engine.tokens = {0}, 4, []
        replies = iter([{"tok": 2, "consumed": True, "pos": 0},
                        {"toks": [3, 3], "consumed": [True, False], "pos": 0, "drafted": 1, "accepted": 1}])
        engine.call = lambda op, **kwargs: {} if op == "begin" else next(replies)
        items = list(engine.generate(8, {}, reasoning_budget=lambda: None, budget_active=lambda: False))
        self.assertEqual(items, [(2, True), (3, True), (3, False)])
        self.assertEqual(engine.tokens, [2, 3])


STOP, CLOSE, ANSWER, THINK = 0, 2, 3, 4
PIECES = {CLOSE: "</think" + ">", ANSWER: "answer", THINK: "t"}


class FakeWorker:
    """Scripted engine worker with serve.cpp's decode semantics: `next` returns the pending
    token first and refuses force_token while one is pending; `next_spec` returns at most
    min(max, spec_k + 1) tokens (the pending token, if any, first, then accepted drafts), a stop
    token comes back unconsumed and ends the round, and a round of two or more tokens that ends
    without a stop leaves the next sample pending (with max 1 nothing is drafted, so nothing is
    left pending)."""

    def __init__(self, samples, spec_k=4):
        self.samples, self.pending, self.calls, self.spec_k = iter(samples), None, [], spec_k

    def draw(self):
        if self.pending is not None:
            tok, self.pending = self.pending, None
            return tok
        return next(self.samples)

    def __call__(self, op, **kwargs):
        if op == "begin":
            self.calls.append(("begin", None))
            return {}
        if op == "next":
            self.calls.append(("next", kwargs.get("force_token")))
            if "force_token" in kwargs:
                if self.pending is not None:
                    raise RuntimeError("force_token not allowed with pending token")
                tok = kwargs["force_token"]
            else:
                tok = self.draw()
            return {"tok": tok, "consumed": tok != STOP, "pos": 0}
        assert op == "next_spec", op
        cap = kwargs["max"]
        self.calls.append(("next_spec", cap))
        if cap < 1:
            raise AssertionError("next_spec asked for no tokens")
        toks, cons = [], []
        while len(toks) < min(cap, self.spec_k + 1):
            tok = self.draw()
            toks.append(tok)
            cons.append(tok != STOP)
            if tok == STOP:
                break
        else:
            if cap > 1:
                self.pending = next(self.samples, None)
        return {"toks": toks, "consumed": cons, "pos": 0, "drafted": len(toks) - 1, "accepted": len(toks) - 1}


class TestSpeculativeUnderBudget(unittest.TestCase):
    """Speculative rounds while thinking: capped at left - 1 so the forced close never meets a
    pending token, plain `next` for the last budget token, uncapped rounds after the close."""

    def run_model(self, samples, budget, spec_k=4):
        worker = FakeWorker(samples, spec_k)
        engine = Engine.__new__(Engine)
        engine.eos, engine.spec_k, engine.capacity = {STOP}, spec_k, 64
        engine.lock, engine.tokens = threading.RLock(), []
        engine.last_cached_tokens, engine.last_cache = 0, "miss"
        engine.prepare = lambda *args, **kwargs: 0
        engine.call = worker
        model = Model.__new__(Model)
        model.engine, model.eos = engine, engine.eos
        model.is_inkling, model.is_qwen4 = False, True
        model.sampling = lambda body: {}
        model.tok = SimpleNamespace(decode=lambda ids, **kw: "".join(PIECES[t] for t in ids))
        stats = {}
        output = list(model.run([], {}, reasoning_budget=(budget, CLOSE), stats_out=stats))
        self.assertEqual(output[-1], ("", "stop"))
        answers = engine.tokens[engine.tokens.index(CLOSE) + 1:].count(ANSWER)
        self.assertTrue("".join(text for text, _ in output).endswith(PIECES[CLOSE] + "answer" * answers))
        self.assertEqual(stats["completion_tokens"], len(engine.tokens))
        return worker.calls, engine.tokens, engine.last_spec

    def test_rounds_stay_under_the_budget_then_the_close_is_forced(self):
        calls, tokens, _ = self.run_model([THINK] * 6 + [ANSWER, ANSWER, STOP], 6)
        # A round of at most left - 1 = 5 leaves its 6th sample pending; plain `next` takes it as
        # the last budget token, so nothing is pending when the close is forced.
        self.assertEqual(calls[:4], [("begin", None), ("next_spec", 5), ("next", None), ("next", CLOSE)])
        self.assertEqual(calls[4][0], "next_spec")
        self.assertEqual(tokens, [THINK] * 6 + [CLOSE, ANSWER, ANSWER])

    def test_a_close_inside_a_round_ends_the_budget(self):
        calls, tokens, _ = self.run_model([THINK, THINK, CLOSE, ANSWER, ANSWER, STOP], 10)
        # The close came in the first round; the next round is uncapped and returns the pending stop.
        self.assertEqual(calls, [("begin", None), ("next_spec", 9), ("next_spec", 58)])
        self.assertEqual(tokens, [THINK, THINK, CLOSE, ANSWER, ANSWER])

    def test_long_thinking_and_answer_stay_on_spec_rounds(self):
        calls, tokens, (rounds, _, _) = self.run_model([THINK] * 20 + [ANSWER] * 12 + [STOP], 20)
        close = calls.index(("next", CLOSE))
        self.assertEqual([op for op, _ in calls[1:close - 1]], ["next_spec"] * (close - 2))
        self.assertEqual(calls[close - 1], ("next", None))
        self.assertEqual({op for op, _ in calls[close + 1:]}, {"next_spec"})
        self.assertGreater(len(calls) - close - 1, 1)
        # MTP statistics cover the rounds before and after the close.
        self.assertEqual(rounds, sum(op == "next_spec" for op, _ in calls))
        self.assertEqual(tokens, [THINK] * 20 + [CLOSE] + [ANSWER] * 12)

    def test_every_budget_thinks_exactly_that_long(self):
        for budget in range(1, 13):
            with self.subTest(budget=budget):
                calls, tokens, _ = self.run_model([THINK] * budget + [ANSWER, STOP], budget)
                self.assertEqual(tokens.index(CLOSE), budget)
                self.assertEqual(tokens.count(THINK), budget)
                self.assertIn(("next", CLOSE), calls)
                if budget >= 2:
                    self.assertEqual(calls[1][0], "next_spec")

    def test_without_spec_it_stays_plain(self):
        calls, tokens, _ = self.run_model([THINK] * 3 + [ANSWER, STOP], 3, spec_k=0)
        self.assertEqual({op for op, _ in calls if op != "begin"}, {"next"})
        self.assertEqual(tokens, [THINK] * 3 + [CLOSE, ANSWER])


if __name__ == "__main__":
    unittest.main()
