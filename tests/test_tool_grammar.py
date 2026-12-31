#!/usr/bin/env python3
"""Server side of the tool-call grammar (the automaton itself: tests/tool_grammar_test.cpp)."""

import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shifter_serve import engine as serve_engine  # noqa: E402
from shifter_serve import generation, tool_grammar  # noqa: E402

QWEN4_TOKENIZER = os.environ.get("QWEN4_TOKENIZER", "")


class TestToolGrammarTools(unittest.TestCase):
    def fn(self, name, parameters=None):
        f = {"name": name}
        if parameters is not None:
            f["parameters"] = parameters
        return {"type": "function", "function": f}

    def test_declared_parameters_and_required(self):
        tools = [self.fn("read_file", {"type": "object", "properties": {"path": {}, "limit": {}},
                                       "required": ["path", "nope"]})]
        self.assertEqual(tool_grammar.tool_grammar_tools(tools),
                         [{"name": "read_file", "params": ["path", "limit"], "required": ["path"]}])

    def params(self, schema):
        return tool_grammar.tool_grammar_tools([self.fn("f", schema)])[0]["params"]

    def test_schemas_without_properties_take_any_parameter(self):
        self.assertIsNone(self.params(None))
        self.assertIsNone(self.params({"type": "object"}))
        self.assertIsNone(self.params({"type": "object", "properties": {}}))

    def test_additional_properties_false_without_properties_takes_none(self):
        self.assertEqual(self.params({"type": "object", "additionalProperties": False}), [])
        self.assertEqual(self.params({"type": "object", "properties": {}, "additionalProperties": False}), [])

    def test_declared_properties_are_the_only_ones_unless_extras_are_allowed(self):
        self.assertEqual(self.params({"properties": {"a": {}}}), ["a"])
        self.assertEqual(self.params({"properties": {"a": {}}, "additionalProperties": False}), ["a"])
        self.assertIsNone(self.params({"properties": {"a": {}}, "additionalProperties": True}))
        self.assertEqual(tool_grammar.tool_grammar_tools([self.fn("f", {"properties": {"a": {}}, "required": ["a"],
                                                                  "additionalProperties": True})])[0]["required"], [])

    def test_too_many_parameters_disable_the_grammar(self):
        many = {f"p{i}": {} for i in range(tool_grammar.TOOL_GRAMMAR_MAX_PARAMS + 1)}
        self.assertIsNone(tool_grammar.tool_grammar_tools([self.fn("f", {"properties": many})]))

    def test_names_the_xml_form_cannot_carry_disable_the_grammar(self):
        self.assertIsNone(tool_grammar.tool_grammar_tools([self.fn("a>b")]))
        self.assertIsNone(tool_grammar.tool_grammar_tools([self.fn("f", {"properties": {"a<b": {}}})]))
        self.assertIsNone(tool_grammar.tool_grammar_tools([]))
        self.assertIsNone(tool_grammar.tool_grammar_tools([{"type": "retrieval"}]))


class TestTokenByteTable(unittest.TestCase):
    def test_byte_level_pieces_become_bytes(self):
        tj = {"model": {"type": "BPE", "vocab": {"a": 0, "Ġb": 1, "Ċ": 2, "Ã©": 3}},
              "decoder": {"type": "ByteLevel"},
              "added_tokens": [{"id": 4, "content": "<tool_call>", "special": True},
                               {"id": 5, "content": "plain", "special": False}]}
        table, special = tool_grammar.token_byte_table(tj, 6)
        self.assertEqual(table, [b"a", b" b", b"\n", "é".encode(), b"<tool_call>", b"plain"])
        self.assertEqual(special, [4, 5])   # every added token, whatever its `special` flag

    def test_other_tokenizers_have_no_table(self):
        self.assertIsNone(tool_grammar.token_byte_table({"model": {"type": "Unigram"}, "decoder": {}}, 4))

    @unittest.skipUnless(QWEN4_TOKENIZER and os.path.isfile(QWEN4_TOKENIZER), "set QWEN4_TOKENIZER")
    def test_the_table_matches_the_tokenizer(self):
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(QWEN4_TOKENIZER)
        table, special = tool_grammar.token_byte_table(json.loads(Path(QWEN4_TOKENIZER).read_text()), tok.get_vocab_size())
        text = "<tool_call>\n<function=read_file>\n<parameter=path>\nsrc/é ü 中.py\n</parameter>\n</function>\n</tool_call>"
        ids = tok.encode(text, add_special_tokens=False).ids
        self.assertEqual(b"".join(table[i] for i in ids), text.encode())
        self.assertIn(ids[0], special)


@unittest.skipUnless(QWEN4_TOKENIZER and os.path.isfile(QWEN4_TOKENIZER), "set QWEN4_TOKENIZER")
class TestInitToolGrammar(unittest.TestCase):
    def test_stops_trigger_and_added_tokens_are_special(self):
        from tokenizers import Tokenizer
        sent = {}
        m = generation.Model.__new__(generation.Model)
        m.tok = Tokenizer.from_file(QWEN4_TOKENIZER)
        m.eos = (248046, 248044)
        m.engine = SimpleNamespace(caps={"tool_grammar": True}, vocab=m.tok.get_vocab_size(),
                                   set_token_table=lambda table, special: sent.update(table=table, special=special))
        base = m._init_tool_grammar("{{- '<tool_call>\\n<function=' ~ name ~ '>\\n' -}}", True)
        self.assertEqual(base, {"trigger": 248058, "think_open": 248068, "think_close": 248069})
        self.assertTrue({248046, 248044, 248058, 248068, 248069, 248060}.issubset(sent["special"]))
        self.assertEqual(sent["table"][248058], b"<tool_call>")

    def test_no_grammar_for_another_call_form_or_when_turned_off(self):
        m = generation.Model.__new__(generation.Model)
        m.engine = SimpleNamespace(caps={"tool_grammar": True})
        self.assertIsNone(m._init_tool_grammar("<tool_call>\n{\"name\": ...}", True))
        self.assertIsNone(m._init_tool_grammar("<tool_call>\n<function=x>", False))


class TestRequestGrammar(unittest.TestCase):
    BASE = {"trigger": 7, "think_open": 8, "think_close": 9}

    def model(self, grammar_ok=True):
        m = generation.Model.__new__(generation.Model)
        m.tool_grammar_base = dict(self.BASE)
        m.engine = SimpleNamespace(grammar_ok=lambda: grammar_ok)
        return m

    def body(self, **kw):
        return dict({"tools": [{"type": "function", "function": {"name": "ls"}}]}, **kw)

    def test_a_request_with_tools_gets_the_grammar(self):
        g = self.model().tool_grammar(self.body(), [1, 2, 3])
        self.assertEqual(g, {"trigger": 7, "think_open": 8, "think_close": 9, "in_think": False,
                             "tools": [{"name": "ls", "params": None, "required": []}]})

    def test_an_open_thinking_block_at_the_end_of_the_prompt(self):
        self.assertTrue(self.model().tool_grammar(self.body(), [1, 8, 3])["in_think"])
        self.assertTrue(self.model().tool_grammar(self.body(), [8, 9, 8] + [3] * 100)["in_think"])
        self.assertFalse(self.model().tool_grammar(self.body(), [1, 8, 3, 9, 3])["in_think"])
        self.assertFalse(self.model().tool_grammar(self.body(), [1, 2, 3])["in_think"])

    def test_no_grammar_without_tools_with_tool_choice_none_or_without_the_table(self):
        self.assertIsNone(self.model().tool_grammar({}, [1]))
        self.assertIsNone(self.model().tool_grammar(self.body(tool_choice="none"), [1]))
        self.assertIsNone(self.model(grammar_ok=False).tool_grammar(self.body(), [1]))
        m = self.model()
        m.tool_grammar_base = None
        self.assertIsNone(m.tool_grammar(self.body(), [1]))


class TestBeginCarriesTheGrammar(unittest.TestCase):
    def engine(self):
        calls = []
        e = serve_engine.Engine.__new__(serve_engine.Engine)
        e.eos, e.spec_k, e.capacity = {0}, 0, 64
        e.lock, e.tokens = threading.RLock(), []
        e.last_cached_tokens, e.last_cache = 0, "miss"

        def call(op, **kw):
            calls.append((op, kw))
            return {} if op == "begin" else {"tok": 0, "consumed": False, "pos": 0}
        e.call = call
        return e, calls

    def test_generate(self):
        e, calls = self.engine()
        list(e.generate(4, {"temperature": 0}, grammar={"trigger": 7}))
        self.assertEqual(calls[0], ("begin", {"stop": [0], "temperature": 0, "grammar": {"trigger": 7}}))
        e, calls = self.engine()
        list(e.generate(4, {}))
        self.assertEqual(calls[0], ("begin", {"stop": [0]}))


class TestTokenTableOnSpawn(unittest.TestCase):
    """The table goes to the first worker and again to every replacement (Engine._recover)."""

    def setUp(self):
        f = tempfile.NamedTemporaryFile(suffix=".gguf", delete=False)
        f.write(b"x" * 16)
        f.close()
        self.model = f.name
        self.addCleanup(os.unlink, f.name)

    def test_a_replacement_worker_gets_the_table_again(self):
        hello = {"ready": True, "vocab": 2, "capacity": 128, "spec_k": 0,
                 "caps": {"force_token": True, "tool_grammar": True}}
        sent = []

        def request(self_, **req):
            sent.append(req["op"])
            return {"ok": True, "size": 2}
        with mock.patch.object(serve_engine.subprocess, "Popen", return_value=mock.Mock()), \
                mock.patch.object(serve_engine.Engine, "read", return_value=hello), \
                mock.patch.object(serve_engine.Engine, "_request", request):
            engine = serve_engine.Engine(self.model, 128, "build/engine")
            engine.set_token_table([b"a", b"b"], [])
            engine._recover("test")
        self.assertEqual(sent, ["token_table", "token_table"])
        self.assertTrue(engine.grammar_ok())


class ScriptedWorker:
    """A worker process for Engine: the hello, then one scripted reply per request line."""

    def __init__(self, hello, replies):
        self.lines = [json.dumps(hello) + "\n"]
        self.replies = list(replies)
        self.requests = []
        self.stdin = self
        self.stdout = self

    def write(self, data):
        for line in data.splitlines():
            self.requests.append(json.loads(line)["op"])
            self.lines.append(json.dumps(self.replies.pop(0)) + "\n")

    def flush(self):
        pass

    def readline(self):
        return self.lines.pop(0) if self.lines else ""

    def close(self):
        pass

    def terminate(self):
        pass

    def wait(self, timeout=None):
        return 0


class TestRefusedTokenTable(unittest.TestCase):
    """The worker's real refusal (src/serve.cpp, op token_table) turns the grammar off; the server runs on."""

    def setUp(self):
        f = tempfile.NamedTemporaryFile(suffix=".gguf", delete=False)
        f.write(b"x" * 16)
        f.close()
        self.model = f.name
        self.addCleanup(os.unlink, f.name)

    def test_the_worker_refusal_is_a_request_error_not_a_crash(self):
        hello = {"ready": True, "vocab": 3, "capacity": 128, "spec_k": 0,
                 "caps": {"force_token": True, "tool_grammar": True}}
        worker = ScriptedWorker(hello, [{"error": "token table: size 2 is not the vocabulary size 3"},
                                        {"pos": 0}])
        with mock.patch.object(serve_engine.subprocess, "Popen", return_value=worker):
            engine = serve_engine.Engine(self.model, 128, "build/engine")
            engine.set_token_table([b"a", b"b"], [])
            self.assertFalse(engine.grammar_ok())
            self.assertEqual(engine.call(op="reset"), {"pos": 0})   # the same worker serves on
        self.assertEqual(worker.requests, ["token_table", "reset"])


class TestTokenTableIsResent(unittest.TestCase):
    def test_set_token_table_sends_it_when_the_worker_can_use_it(self):
        sent = []
        e = serve_engine.Engine.__new__(serve_engine.Engine)
        e.caps, e.lock = {"tool_grammar": True}, threading.Lock()
        e.call = lambda **kw: sent.append(kw) or {"ok": True}
        e.set_token_table([b"a", b"<x>"], [1])
        self.assertEqual(sent, [{"op": "token_table", "bytes_b64": ["YQ==", "PHg+"], "special": [1]}])
        self.assertTrue(e.grammar_ok())
        e2 = serve_engine.Engine.__new__(serve_engine.Engine)
        e2.caps, sent2 = {}, []
        e2.call = lambda **kw: sent2.append(kw)
        e2.set_token_table([b"a"], [])
        self.assertEqual(sent2, [])
        self.assertFalse(e2.grammar_ok())

    def test_a_refused_table_turns_the_grammar_off_instead_of_failing(self):
        e = serve_engine.Engine.__new__(serve_engine.Engine)
        e.caps, e.lock = {"tool_grammar": True}, threading.Lock()

        def refuse(**kw):
            raise serve_engine.WorkerInputError("bad table")
        e.call = refuse
        e.set_token_table([b"a"], [])
        self.assertFalse(e.grammar_ok())


if __name__ == "__main__":
    unittest.main()
