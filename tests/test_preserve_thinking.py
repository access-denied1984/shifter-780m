#!/usr/bin/env python3
"""Regression test: --no-preserve-thinking reaches a chat template whose own default is to keep thinking."""
import os
import sys
import unittest

import jinja2

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from shifter_serve.generation import Model  # noqa: E402

# The default of Qwen4's template.
TEMPLATE = jinja2.Environment().from_string("{{ 'kept' if preserve_thinking | default(true) else 'dropped' }}")


class TestPreserveThinking(unittest.TestCase):
    def render(self, body, preserve, family):
        model = Model.__new__(Model)
        model.is_qwen4, model.is_inkling = family == "qwen4", family == "inkling"
        model.default_thinking, model.preserve_thinking = None, preserve
        return TEMPLATE.render(model.template_kwargs(body))

    def test_server_default_and_request(self):
        for family in ("qwen4", "qwen3.6", "inkling"):
            for preserve, default in ((True, "kept"), (False, "dropped")):
                with self.subTest(family=family, preserve=preserve):
                    self.assertEqual(self.render({}, preserve, family), default)
                    self.assertEqual(self.render({"chat_template_kwargs": {"preserve_thinking": None}}, preserve, family),
                                     default)
                    # A request overrides the server either way.
                    for value, result in ((True, "kept"), (False, "dropped")):
                        self.assertEqual(self.render({"preserve_thinking": value}, preserve, family), result)
                        self.assertEqual(self.render({"chat_template_kwargs": {"preserve_thinking": value}}, preserve,
                                                     family), result)


if __name__ == "__main__":
    unittest.main()
