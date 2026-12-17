#!/usr/bin/env python3
"""How many tokens a chat request may generate (Model.run)."""

import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import serve  # noqa: E402


class TestMaxTokens(unittest.TestCase):
    def limit(self, body, prompt_len=10, capacity=64):
        """The token limit Model.run hands to Engine.generate."""
        seen = []
        engine = serve.Engine.__new__(serve.Engine)
        engine.eos, engine.spec_k, engine.capacity = {0}, 0, capacity
        engine.lock, engine.tokens = threading.RLock(), []
        engine.last_cached_tokens, engine.last_cache, engine.last_spec = 0, "miss", (0, 0, 0)
        engine.prepare = lambda *args, **kwargs: 0

        def generate(max_tokens, sampling, **kwargs):
            seen.append(max_tokens)
            yield 0
        engine.generate = generate
        model = serve.Model.__new__(serve.Model)
        model.engine, model.eos = engine, engine.eos
        model.is_inkling, model.is_qwen4 = False, True
        model.sampling = lambda body: {}
        model.tok = SimpleNamespace(decode=lambda ids, **kw: "")
        list(model.run(list(range(prompt_len)), body))
        return seen[0]

    def test_without_a_limit_the_reply_may_fill_the_context(self):
        self.assertEqual(self.limit({}), 64 - 10 - 1)
        self.assertEqual(self.limit({}, prompt_len=10, capacity=131072), 131072 - 10 - 1)

    def test_a_limit_in_the_request_holds(self):
        self.assertEqual(self.limit({"max_tokens": 5}), 5)
        self.assertEqual(self.limit({"max_completion_tokens": 7, "max_tokens": 5}), 7)

    def test_a_limit_past_the_context_stops_at_its_end(self):
        self.assertEqual(self.limit({"max_tokens": 1000}), 64 - 10 - 1)


if __name__ == "__main__":
    unittest.main()
