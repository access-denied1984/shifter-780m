"""The thinking block ends at the `</think>` token, and tool calls stand between the
`<tool_call>` and `</tool_call>` tokens, not at text that spells these tags.

The real handler and Model.run over a scripted engine, with a small byte-level
tokenizer: the reply is given as control tokens and ordinary text.
"""

import json
import sys
import threading
import types
import unittest
from pathlib import Path
from unittest import mock

from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import compaction  # noqa: E402
from shifter_serve.engine import Engine  # noqa: E402
from shifter_serve.generation import Model  # noqa: E402
from shifter_serve.http_api import Handler  # noqa: E402

CLOSE = "</think" + ">"
CALL, CALL_END = "<tool_call" + ">", "</tool_call" + ">"
EOS = "<|im_end|>"
TOOLS = [{"type": "function", "function": {"name": "write", "parameters": {
    "type": "object", "properties": {"content": {"type": "string"}}}}},
    {"type": "function", "function": {"name": "write_file", "parameters": {"type": "object", "properties": {
        "path": {"type": "string"}, "content": {"type": "string"}, "mode": {"type": "integer"}}}}}]


def byte_tokenizer(added):
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    tok = Tokenizer(models.BPE(vocab={c: i for i, c in enumerate(alphabet)}, merges=[]))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.add_special_tokens([AddedToken(a, special=True, normalized=False) for a in added])
    return tok


def ordinary_ids(text):
    """The ids of text in which nothing is a control token (the byte ids are the same in every byte_tokenizer)."""
    return byte_tokenizer(()).encode(text).ids


class Token(str):
    """A piece of a scripted reply that is the control token itself, not text spelling it."""


def call_with(content):
    return [Token(CALL), f"\n<function=write>\n<parameter=content>\n{content}\n</parameter>\n</function>\n",
            Token(CALL_END)]


class ThinkCloseCase(unittest.TestCase):
    def scripted_model(self, reply, added=(EOS, CLOSE, CALL, CALL_END)):
        tok = byte_tokenizer(added)
        ids = []
        for piece in reply:
            ids += [tok.token_to_id(piece)] if isinstance(piece, Token) else ordinary_ids(piece)
        ids.append(tok.token_to_id(EOS))
        samples = iter(ids)
        engine = Engine.__new__(Engine)
        engine.eos, engine.spec_k, engine.capacity = {ids[-1]}, 0, 4096
        engine.lock, engine.tokens = threading.RLock(), []
        engine.last_cached_tokens, engine.last_cache = 0, "miss"
        engine.prepare = lambda *args, **kwargs: 0
        self.forced = []

        def call(op, **kwargs):
            if op == "begin":
                return {}
            if "force_token" in kwargs:
                self.forced.append(len(engine.tokens))
                return {"tok": kwargs["force_token"], "consumed": True, "pos": 0}
            tok_id = next(samples)
            return {"tok": tok_id, "consumed": tok_id != ids[-1], "pos": 0}

        engine.call = call
        model = Model.__new__(Model)
        model.name, model.engine, model.eos, model.tok = "stub", engine, engine.eos, tok
        model.is_inkling, model.is_qwen4 = False, True
        model.compaction_config = compaction.CompactionConfig(mode="off")
        model._count_text_tokens = len
        model.token_tags = model._find_token_tags()
        return model

    def reply(self, reply, stream, budget=None, thinking=True, tools=TOOLS, max_tokens=None, **kwargs):
        handler = Handler.__new__(Handler)
        handler.model = model = self.scripted_model(reply, **kwargs)
        if budget is not None:
            budget = (budget, model.tok.token_to_id(CLOSE))
        ctx = {"body": {"tools": tools, "max_tokens": max_tokens}, "ephemeral": False, "ids": [1], "images": [], "comp_ctx": (None, 0),
               "budget": budget, "thinking": thinking, "prompt": "", "split": None, "sys_split": None,
               "query_split": None, "preuser_split": None}
        sent = {"reasoning": "", "content": ""}

        def on_delta(kind, piece):
            sent[kind] += piece

        result = handler._chat_run(ctx, serial=None, on_delta=on_delta if stream else None)
        calls = [json.loads(c["function"]["arguments"]) for c in result["calls"]]
        if stream:
            self.assertEqual(sent, {k: result[k] for k in sent}, "streamed pieces and the final message differ")
        return result["reasoning"], result["content"], calls

    def check(self, pieces, reasoning, content, calls=(), **kwargs):
        for stream in (False, True):
            with self.subTest(stream=stream):
                self.assertEqual(self.reply(pieces, stream, **kwargs), (reasoning, content, list(calls)))


class TestCloseByToken(ThinkCloseCase):
    def test_close_in_mid_line(self):
        self.check(["I will answer.", Token(CLOSE), "Yes."], "I will answer.", "Yes.")

    def test_close_at_a_line_start(self):
        self.check(["Easy.\n", Token(CLOSE), "\n\nYes."], "Easy.\n", "Yes.")

    def test_tags_in_the_answer(self):
        answer = f"Use this:\n<think>\n...\n{CLOSE}\nand {CLOSE} too."
        self.check(["Easy.", Token(CLOSE), answer], "Easy.", answer)

    def test_a_second_close_token_is_text(self):
        self.check(["Easy.", Token(CLOSE), "a\n", Token(CLOSE), "\nb"], "Easy.", f"a\n{CLOSE}\nb")

    def test_tags_in_a_tool_argument(self):
        for content in (f"one {CLOSE} two", f"one\n{CLOSE}\ntwo", f"{CLOSE}\n{CLOSE}"):
            for before in ("I will write it.", "I will write it.\n"):
                with self.subTest(content=content, before=before):
                    self.check([before, Token(CLOSE), *call_with(content)], before, "", [{"content": content}])

    def test_spelled_tag_inside_the_thinking(self):
        thinking = f"The tag\n{CLOSE}\nends it, {CLOSE}"
        self.check([thinking, " so.", Token(CLOSE), "Done."], thinking + " so.", "Done.")

    def test_thinking_that_never_closes(self):
        self.check([f"cut\n{CLOSE}\nhere"], f"cut\n{CLOSE}\nhere", "")

    def test_a_split_character_before_the_close(self):
        with mock.patch(f"{__name__}.ordinary_ids", lambda text, ids=ordinary_ids: ids(text)[:1]):
            self.check(["\u4e2d", Token(CLOSE), "o"], "\ufffd", "o")

    def test_thinking_off(self):
        for tag in (CLOSE, Token(CLOSE)):
            self.check(["see\n", tag, "\n", *call_with(f"a\n{CLOSE}")], "", f"see\n{CLOSE}",
                       [{"content": f"a\n{CLOSE}"}], thinking=False)

    def test_tag_that_is_not_a_token_is_found_by_text(self):
        self.check([f"Easy.\n{CLOSE}Yes."], "Easy.\n", "Yes.", added=(EOS, CALL, CALL_END))


def call_text(name, **params):
    """A call between its tags, in the form of the chat template."""
    values = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in params.items())
    return f"\n<function={name}>\n{values}</function>\n"


def real_call(name, **params):
    return [Token(CALL), call_text(name, **params), Token(CALL_END)]


def quoted_call(name, **params):
    return CALL + call_text(name, **params) + CALL_END


class TestCallsByToken(ThinkCloseCase):
    QUOTE = quoted_call("write_file", path="example.txt", content="hello")
    REAL = {"path": "a.txt", "content": "x"}

    def check_answer(self, pieces, content, calls=(), **kwargs):
        """check() with thinking on and off, with and without tools in the request."""
        for tools in (TOOLS, None):
            with self.subTest(tools=bool(tools)):
                self.check(["Easy.", Token(CLOSE), *pieces], "Easy.", content, calls, tools=tools, **kwargs)
                self.check(pieces, "", content, calls, tools=tools, thinking=False, **kwargs)

    def test_quoted_call_is_content(self):
        answer = f"The format looks like this:\n{self.QUOTE}\nThat is all."
        self.check_answer([answer], answer)
        self.check_answer([self.QUOTE + "\n"], self.QUOTE)

    def test_quoted_call_is_streamed_as_it_comes(self):
        handler = Handler.__new__(Handler)
        handler.model = self.scripted_model([self.QUOTE])
        ctx = dict.fromkeys(("images", "budget", "split", "sys_split", "query_split", "preuser_split"))
        ctx.update(body={}, ephemeral=False, ids=[1], comp_ctx=(None, 0), thinking=False, prompt="")
        pieces = []
        handler._chat_run(ctx, serial=None, on_delta=lambda kind, piece: pieces.append(piece))
        self.assertEqual(pieces[:len(CALL)], list(CALL))

    def test_quoted_calls_around_a_real_one(self):
        self.check_answer([f"Like {self.QUOTE}:\n\n", *real_call("write_file", **self.REAL), f"\nor {self.QUOTE}."],
                          f"Like {self.QUOTE}:\n\n\nor {self.QUOTE}.", [self.REAL])

    def test_call_token_inside_the_thinking_is_no_call(self):
        self.check([*real_call("write_file", **self.REAL), Token(CLOSE), "Done."],
                   CALL + call_text("write_file", **self.REAL) + CALL_END, "Done.")

    def test_two_real_calls(self):
        self.check_answer(["Two. ", *real_call("write_file", **self.REAL), "\n",
                           *real_call("write", content=self.QUOTE)],
                          "Two.", [self.REAL, {"content": self.QUOTE}])

    def test_example_calls_in_an_argument(self):
        for example in (self.QUOTE, quoted_call("write_file", path="b"), quoted_call("read", file="b"),
                        f"{self.QUOTE}\n\n{self.QUOTE}\n{quoted_call('write', content='y')}"):
            for content in (f"# Format\n{example}\nEnd.\n", example):
                with self.subTest(content=content):
                    args = {"path": "doc.md", "content": content}
                    self.check(["ok", Token(CLOSE), *real_call("write_file", **args)], "ok", "", [args])
                    args["mode"] = 420
                    self.check(["ok", Token(CLOSE), *real_call("write_file", **args)], "ok", "", [args])

    def test_example_before_the_last_parameter(self):
        for example in (self.QUOTE, quoted_call("write_file", content="y", path="b"), quoted_call("read", mode="7")):
            args = {"content": f"# Format\n{example}\nEnd.", "path": "doc.md"}
            self.check(real_call("write_file", **args), "", "", [args], thinking=False)

    def test_values_that_quote_the_format(self):
        example = quoted_call("write_file", path="b", content="y")
        swapped = quoted_call("write_file", content="y", path="b")
        values = (
            swapped,
            call_text("write_file", content="y", path="b"),
            f"{example}\n\n{swapped}",
            quoted_call("write_file", content=swapped, path="c"),
            "    " + example.replace("\n", "\n    "),
            json.dumps(swapped),
            example[:40],
            "<parameter=path>\nb\n</parameter>",
            "It starts with <parameter=path> here.",
            "It ends with </parameter> here.",
            "- </parameter>\n- </function>",
            '<parameter name="a">1</parameter>\n<parameter name="b" value="2"/>',
        )
        orders = (("path", "content"), ("content", "path"), ("path", "content", "mode"), ("content", "path", "mode"))
        for value in values:
            for names in orders:
                with self.subTest(value=value, names=names):
                    params = {"path": "doc.md", "content": value, "mode": 420}
                    args = {name: params[name] for name in names}
                    self.check(real_call("write_file", **args), "", "", [args], thinking=False)

    def test_forgotten_close_of_the_last_parameter(self):
        call = call_text("write_file", **self.REAL).replace("x\n</parameter>", "x")
        self.check([Token(CALL), call, Token(CALL_END)], "", "", [self.REAL], thinking=False)

    def test_parameter_closed_twice(self):
        close = "</parameter>"
        for args in (self.REAL, {"content": "a\nb", "path": "a.txt"}):
            for again in (f"\n{close}", f"\n\n{close}", f" \n{close}", f"\n{close}\n{close}"):
                with self.subTest(args=args, again=again):
                    call = call_text("write_file", **args).replace(close, close + again)
                    self.check([Token(CALL), call, Token(CALL_END)], "", "", [args], thinking=False)

    def test_missing_required_parameter_is_not_taken_from_an_example(self):
        tools = [{"type": "function", "function": {"name": "write_file", "parameters": {
            **TOOLS[1]["function"]["parameters"], "required": ["path", "content"]}}}]
        args = {"content": f"# Format\n{quoted_call('write_file', content='y', path='b')}\nEnd."}
        self.check(real_call("write_file", **args), "", "", [args], thinking=False, tools=tools)

    def test_schema_beside_a_tool_the_grammar_cannot_carry(self):
        write = {"type": "function", "function": {"name": "write_file", "parameters": {
            **TOOLS[1]["function"]["parameters"], "required": ["path", "content"]}}}
        odd = {"type": "function", "function": {"name": "odd>name", "parameters": {"required": True}}}
        # Only the schema tells that `other` belongs to the text: the tail of some other call.
        args = {"path": "a.txt", "content": "y\n</parameter>\n<parameter=other>\nz\n</function>"}
        self.check(real_call("write_file", **args), "", "", [args], thinking=False, tools=[write, odd])

    def test_undeclared_parameter(self):
        args = {"path": "a", "other": "b"}
        self.check(real_call("write_file", **args), "", "", [args], thinking=False)

    def test_spelled_closing_tag_ends_a_call(self):
        spelled = [Token(CALL), call_text("write_file", **self.REAL) + CALL_END]
        self.check_answer([*spelled, f"\nLike {self.QUOTE}"], f"Like {self.QUOTE}", [self.REAL])
        self.check_answer([*spelled, *real_call("write", content="y")], "", [self.REAL, {"content": "y"}])
        self.check_answer([*spelled, "\nand ", Token(CALL_END)], f"and {CALL_END}", [self.REAL])

    def test_cut_call_is_content(self):
        call = call_text("write_file", path="a.txt", content="x" * 200)
        self.check(["I write.\n", Token(CALL), call], "", f"I write.\n{CALL}{call[:90]}",
                   thinking=False, max_tokens=100)
        # The example in the value is complete, the call around it is not.
        call = call_text("write_file", path="a.txt", content=self.QUOTE + "x" * 200)
        cut = call[:len(call) - 100]
        self.check([Token(CALL), call], "", CALL + cut, thinking=False, max_tokens=len(cut) + 1)

    def test_a_split_character_before_a_tag(self):
        split = "\u4e2d"
        with mock.patch(f"{__name__}.ordinary_ids",
                        lambda text, ids=ordinary_ids: ids(text)[:1] if text == split else ids(text)):
            self.check_answer(["a", split, *real_call("write_file", **self.REAL), split, Token(CALL),
                               call_text("write", content="y"), split, Token(CALL_END), "b"],
                              f"a\ufffd\ufffd{CALL}{call_text('write', content='y')}\ufffd{CALL_END}b", [self.REAL])

    def test_call_tag_that_is_not_a_token_keeps_the_text_rule(self):
        self.check(["Easy.", Token(CLOSE), "See", self.QUOTE], "Easy.", "See",
                   [{"path": "example.txt", "content": "hello"}], added=(EOS, CLOSE, CALL))


class TestBudgetFollowsTheToken(ThinkCloseCase):
    def test_spelled_tag_does_not_end_the_budget(self):
        spelled = f"a\n{CLOSE}\n"
        self.check([spelled + "bc", "Done."], spelled + "bc", "Done.", budget=len(spelled) + 2)
        self.assertEqual(self.forced, [len(spelled) + 2])

    def test_close_token_ends_the_budget(self):
        self.check(["ab", Token(CLOSE), f"a long answer with {CLOSE}"], "ab", f"a long answer with {CLOSE}", budget=4)
        self.assertEqual(self.forced, [])


if __name__ == "__main__":
    unittest.main()
