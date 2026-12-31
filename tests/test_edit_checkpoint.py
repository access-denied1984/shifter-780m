#!/usr/bin/env python3
"""Regression test: the checkpoint before the last question survives the tool rounds that follow it."""
import os
import sys
import types
import unittest

import jinja2

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import shifter_serve.generation as serve_generation  # noqa: E402
from test_sessions import SimWorker, make_engine  # noqa: E402

# Shows the thinking of the turns after the last question only, like templates that drop earlier thinking.
TEMPLATE = """{% set ns = namespace(q=-1) %}{% for m in messages %}{% if m.role == "user" and
not m.content.startswith("<tool_response>") %}{% set ns.q = loop.index0 %}{% endif %}{% endfor %}
{%- for m in messages %}<|im_start|>{{ m.role }}
{% if m.thinking and loop.index0 > ns.q %}({{ m.thinking }}){% endif %}{{ m.content }}<|im_end|>
{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant
{% endif %}"""


def make_model():
    model = serve_generation.Model.__new__(serve_generation.Model)
    model.is_inkling = model.is_qwen4 = False
    model.default_thinking, model.preserve_thinking = None, False
    model.template = jinja2.Environment().from_string(TEMPLATE)
    model.tok = types.SimpleNamespace(encode=lambda text, **kw: types.SimpleNamespace(ids=[ord(c) for c in text]))
    return model


class TestEditCheckpoint(unittest.TestCase):
    def setUp(self):
        self.model = make_model()
        self.worker = SimWorker()
        self.engine = make_engine([self.worker])

    def ask(self, messages):
        """Prepare the prompt of `messages`; return (its tokens, how many were read again)."""
        body = {"messages": messages}
        ids = [ord(c) for c in self.model.template.render(messages=messages, add_generation_prompt=True)]
        split, sys_split, query_split, preuser_split = self.model.compute_splits(body, ids)
        read = self.engine.prepare(ids, split=split, sys_split=sys_split, query_split=query_split,
                                   preuser_split=preuser_split)
        self.assertEqual(self.worker.seq, ids)
        self.assertFalse(self.worker.corrupt)
        return ids, read

    def test_question_edited_after_tool_rounds(self):
        history = [{"role": "user", "content": "first question " * 20}, {"role": "assistant", "content": "first answer", "thinking": "a thought"}]
        for rounds in range(3):
            for tool in ({"role": "tool", "content": "result " * 30},
                         {"role": "user", "content": "<tool_response>" + "result " * 30 + "</tool_response>"}):
                with self.subTest(rounds=rounds, role=tool["role"]):
                    self.setUp()
                    messages = history + [{"role": "user", "content": "second question"}]
                    self.ask(messages)
                    for _ in range(rounds):
                        messages = messages + [{"role": "assistant", "content": "call", "thinking": "hm"}, tool]
                        self.ask(messages)
                    before = len(self.model.template.render(messages=history + messages[2:3])) - len(
                        "<|im_start|>user\nsecond question<|im_end|>\n")
                    ids, read = self.ask(history + [{"role": "user", "content": "another question"}])
                    self.assertEqual(self.engine.last_cache, f"snap@{before}")
                    self.assertEqual(read, len(ids) - before)

    def test_last_message_that_changes_with_every_request(self):
        messages = [{"role": "user", "content": "question " * 20}]
        self.ask(messages)
        for i in range(4):
            messages = messages + [{"role": "assistant", "content": "call"}, {"role": "tool", "content": "result " * 30}]
            _, read = self.ask(messages + [{"role": "system", "content": f"{i} steps left"}])
            self.assertLess(read, 700)  # two rounds at most, not the whole loop

    def test_no_checkpoint_before_a_first_question(self):
        messages = [{"role": "user", "content": "question " * 20}, {"role": "assistant", "content": "call"},
                    {"role": "tool", "content": "result"}]
        ids = [ord(c) for c in self.model.template.render(messages=messages, add_generation_prompt=True)]
        self.assertIsNone(self.model.compute_splits({"messages": messages}, ids)[3])


if __name__ == "__main__":
    unittest.main()
