#!/usr/bin/env python3
"""Unit and template-compatibility tests for deterministic turn compaction."""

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
from shifter_serve.prompt import normalize_messages  # noqa: E402


def make_tool_turn(turn_idx, user_text, tool_outputs, tool_name="read_file", target_path="src/main.cpp"):
    msgs = [{"role": "user", "content": user_text}]
    tcs = []
    resps = []
    for j, out in enumerate(tool_outputs):
        cid = f"call_t{turn_idx}_{j}"
        tcs.append({
            "id": cid,
            "type": "function",
            "function": {
                "name": tool_name,
                "arguments": json.dumps({"path": f"{target_path}_{j}"}),
            },
        })
        resps.append({
            "role": "tool",
            "tool_call_id": cid,
            "content": out,
        })
    msgs.append({"role": "assistant", "content": "", "reasoning_content": f"Thinking on turn {turn_idx}", "tool_calls": tcs})
    msgs.extend(resps)
    msgs.append({"role": "assistant", "content": f"Completed turn {turn_idx}.", "reasoning_content": f"Done {turn_idx}"})
    return msgs


class TestTurnSegmentation(unittest.TestCase):
    def test_system_prefix_and_parallel_tools(self):
        msgs = [
            {"role": "system", "content": "You are a coding agent."},
            {"role": "developer", "content": "Follow repo rules."},
        ]
        msgs.extend(make_tool_turn(0, "Inspect files", ["A" * 1000, "B" * 1000]))
        msgs.append({"role": "user", "content": "Now fix the bug."})

        prefix_end, turns = compaction.segment_turns(msgs)
        self.assertEqual(prefix_end, 2)
        self.assertEqual(len(turns), 2)
        self.assertTrue(turns[0].is_completed)
        self.assertFalse(turns[0].has_incomplete_tools)
        self.assertEqual(len(turns[0].maskable_tools), 2)
        self.assertFalse(turns[1].is_completed)

    def test_incomplete_tool_group_not_maskable(self):
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "Run two tools"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"a"}'}},
                    {"id": "c2", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"b"}'}},
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "X" * 2000},
            # Missing c2 response (interrupted)
            {"role": "user", "content": "Cancel that, do something else."},
        ]
        _, turns = compaction.segment_turns(msgs)
        self.assertEqual(len(turns), 2)
        self.assertTrue(turns[0].has_incomplete_tools)
        self.assertEqual(len(turns[0].maskable_tools), 0)

    def test_user_wrapped_tool_response_does_not_split_turn(self):
        msgs = [
            {"role": "user", "content": "Start task"},
            {"role": "assistant", "content": "<tool_call>...</tool_call>"},
            {"role": "user", "content": "<tool_response>output here</tool_response>"},
            {"role": "assistant", "content": "Finished"},
            {"role": "user", "content": "Next task"},
        ]
        _, turns = compaction.segment_turns(msgs)
        self.assertEqual(len(turns), 2)
        self.assertEqual(turns[0].end_msg_idx, 4)


class TestCompactionPolicyAndSawtooth(unittest.TestCase):
    def test_off_mode_is_noop(self):
        cfg = compaction.CompactionConfig(mode="off", start_tokens=100, target_tokens=50, protect_tokens=20, min_savings=10)
        mgr = compaction.CompactionManager(cfg)
        msgs = [{"role": "system", "content": "sys"}] + make_tool_turn(0, "t0", ["X" * 4000]) + [{"role": "user", "content": "t1"}]
        res = mgr.apply(msgs)
        self.assertFalse(res.applied)
        self.assertIs(res.messages, msgs)

    def test_preserves_user_assistant_and_small_outputs(self):
        cfg = compaction.CompactionConfig(
            mode="mask",
            start_tokens=800,
            target_tokens=300,
            protect_tokens=150,
            min_savings=100,
            min_tool_tokens=128,
        )
        mgr = compaction.CompactionManager(cfg)
        msgs = [{"role": "system", "content": "System instructions."}]
        # Turn 0: one large output (2000 chars ~ 500 tok) and one tiny error (20 chars ~ 5 tok)
        msgs.extend(make_tool_turn(0, "Do not add external deps.", ["L" * 2400, "ok"], target_path="src/engine.cpp"))
        # Turn 1: medium output
        msgs.extend(make_tool_turn(1, "Check tests", ["M" * 2000], target_path="tests/t.py"))
        # Turn 2: active turn
        msgs.append({"role": "user", "content": "Current active prompt"})

        res = mgr.apply(msgs)
        self.assertTrue(res.applied)
        self.assertTrue(res.rebuilt)
        self.assertGreaterEqual(res.compacted_turns, 1)

        # User messages and final assistant responses preserved verbatim
        user_contents = [m["content"] for m in res.messages if m.get("role") == "user"]
        self.assertEqual(user_contents, ["Do not add external deps.", "Check tests", "Current active prompt"])
        # Small tool output ("ok") preserved verbatim
        tool_contents = [m["content"] for m in res.messages if m.get("role") == "tool"]
        self.assertIn("ok", tool_contents)
        # Large output masked with metadata
        self.assertTrue(any("Tool: read_file" in c and "Target: path=src/engine.cpp_0" in c for c in tool_contents))
        # Original input list not mutated
        self.assertEqual(msgs[3]["content"], "L" * 2400)

    def test_deterministic_evidence_preservation(self):
        cfg = compaction.CompactionConfig(
            mode="mask",
            start_tokens=700,
            target_tokens=300,
            protect_tokens=150,
            min_savings=100,
            min_tool_tokens=100,
        )
        mgr = compaction.CompactionManager(cfg)
        test_log = (
            "Command exited with code 1.\n"
            + ("running unit test case...\n" * 60)
            + "147 tests passed\n"
            + "3 tests skipped\n"
            + "1 test failed\n"
            + "Error: unexpected page version\n"
        )
        code_read = "\n".join(f"{i:04d}: // error: helper comment {i}\nint x{i} = {i};" for i in range(120))
        msgs = [{"role": "system", "content": "sys"}]
        msgs.extend(make_tool_turn(0, "Run tests", [test_log], tool_name="run_command", target_path="pytest"))
        msgs.extend(make_tool_turn(1, "Read source", [code_read], tool_name="read_file", target_path="src/page.cpp"))
        msgs.append({"role": "user", "content": "Fix the page version bug."})

        res = mgr.apply(msgs)
        self.assertTrue(res.applied)
        tool_contents = [m["content"] for m in res.messages if m.get("role") == "tool"]
        masked_test = tool_contents[0]
        self.assertIn("Status: error", masked_test)
        self.assertIn("Command exited with code 1.", masked_test)
        self.assertIn("147 tests passed", masked_test)
        self.assertIn("Error: unexpected page version", masked_test)
        # File reads should not pull code comments into Key evidence
        if len(tool_contents) > 1 and "Historical tool output omitted." in tool_contents[1]:
            self.assertNotIn("Key evidence:", tool_contents[1])

    def test_sticky_sawtooth_prefix_stability(self):
        cfg = compaction.CompactionConfig(
            mode="mask",
            start_tokens=1500,
            target_tokens=800,
            protect_tokens=500,
            min_savings=200,
            min_tool_tokens=100,
        )
        mgr = compaction.CompactionManager(cfg)
        convo = [{"role": "system", "content": "sys"}]
        for t in range(3):
            convo.extend(make_tool_turn(t, f"User {t}", ["A" * 2000]))  # ~500 tok each

        # Request 1: ~1600 est tokens -> triggers compaction on oldest turn(s)
        req1 = convo + [{"role": "user", "content": "Active 3"}]
        r1 = mgr.apply(req1)
        self.assertTrue(r1.applied)
        self.assertTrue(r1.rebuilt)
        k1 = r1.compacted_turns
        prefix1 = r1.messages[:-1]  # everything before Active 3

        # Request 2: turn 3 finishes with small output, turn 4 begins; total < start_tokens (1500)
        convo2 = convo + [
            {"role": "user", "content": "Active 3"},
            {"role": "assistant", "content": "Short reply 3"},
            {"role": "user", "content": "Active 4"},
        ]
        r2 = mgr.apply(convo2)
        self.assertTrue(r2.applied)
        self.assertFalse(r2.rebuilt)
        self.assertEqual(r2.compacted_turns, k1)
        # Exact message prefix matches r1 before the new messages!
        self.assertEqual(r2.messages[:len(prefix1)], prefix1)

        # Request 3: grow past start_tokens again -> watermark advances
        convo3 = convo + make_tool_turn(3, "Active 3", ["B" * 2400]) + make_tool_turn(4, "Active 4", ["C" * 2400]) + [
            {"role": "user", "content": "Active 5"}
        ]
        r3 = mgr.apply(convo3)
        self.assertTrue(r3.rebuilt)
        self.assertGreater(r3.compacted_turns, k1)

    def test_branch_or_edit_truncates_sticky_watermark(self):
        cfg = compaction.CompactionConfig(
            mode="mask",
            start_tokens=1200,
            target_tokens=600,
            protect_tokens=300,
            min_savings=200,
            min_tool_tokens=100,
        )
        mgr = compaction.CompactionManager(cfg)
        convo = [{"role": "system", "content": "sys"}]
        for t in range(3):
            convo.extend(make_tool_turn(t, f"User {t}", ["D" * 2000]))
        r1 = mgr.apply(convo + [{"role": "user", "content": "Q"}])
        self.assertTrue(r1.applied)

        # Edit turn 1's user message -> turn 0 stays same, turn 1 diverges
        edited = [{"role": "system", "content": "sys"}]
        edited.extend(make_tool_turn(0, "User 0", ["D" * 2000]))
        edited.extend(make_tool_turn(1, "User 1 EDITED", ["E" * 200]))
        edited.append({"role": "user", "content": "New branch"})
        r2 = mgr.apply(edited)
        self.assertEqual(r2.compacted_turns, 1)

    def test_background_candidate_plan_catchup_and_promotion(self):
        cfg = compaction.CompactionConfig(
            mode="bg_mask",
            start_tokens=2000,
            bg_start_tokens=1300,
            target_tokens=700,
            protect_tokens=400,
            min_savings=200,
            min_tool_tokens=100,
        )
        mgr = compaction.CompactionManager(cfg)
        convo = [{"role": "system", "content": "sys"}]
        for t in range(3):
            convo.extend(make_tool_turn(t, f"User {t}", ["Z" * 1800]))

        # Planning candidate must NOT mutate sticky watermark before promotion
        plan = mgr.plan_candidate(convo, allow_last_turn=True)
        self.assertIsNotNone(plan)
        self.assertGreaterEqual(plan.target_k, 1)
        pre_promote = mgr.apply(convo + [{"role": "user", "content": "Next"}])
        self.assertFalse(pre_promote.applied)

        # Simulate conversation growing while candidate prefill is in progress
        grown = convo + make_tool_turn(3, "User 3", ["W" * 800]) + [{"role": "user", "content": "User 4"}]
        eff_grown = mgr.render_for_candidate(grown, plan.target_turn_hashes)
        self.assertIsNotNone(eff_grown)
        self.assertEqual(eff_grown[:len(plan.compacted_messages)], plan.compacted_messages)

        # Simulate history divergence -> render_for_candidate returns None
        diverged = [{"role": "system", "content": "sys"}] + make_tool_turn(0, "EDITED", ["Z" * 1800]) + convo[5:]
        self.assertIsNone(mgr.render_for_candidate(diverged, plan.target_turn_hashes))

        # Promote candidate -> subsequent apply() immediately uses compacted prefix without rebuild
        mgr.promote_candidate(plan.session_key, plan.target_turn_hashes)
        post_promote = mgr.apply(grown)
        self.assertTrue(post_promote.applied)
        self.assertFalse(post_promote.rebuilt)
        self.assertEqual(post_promote.compacted_turns, plan.target_k)

    def test_session_key_for_matches_plan_candidate(self):
        cfg = compaction.CompactionConfig(
            mode="bg_mask", start_tokens=2000, bg_start_tokens=1300,
            target_tokens=700, protect_tokens=400, min_savings=200, min_tool_tokens=100,
        )
        mgr = compaction.CompactionManager(cfg)
        convo = [{"role": "system", "content": "sys"}]
        for t in range(3):
            convo.extend(make_tool_turn(t, f"User {t}", ["Z" * 1800]))
        plan = mgr.plan_candidate(convo, allow_last_turn=True)
        self.assertIsNotNone(plan)
        # The cheap key used when recording a finished turn must match the
        # planner's key so an in-flight candidate is never spuriously diverged.
        self.assertEqual(mgr.session_key_for(convo), plan.session_key)
        # An interleaved conversation must map to a different session key.
        other = [{"role": "system", "content": "sys"}] + make_tool_turn(0, "Other", ["Q" * 1800])
        self.assertNotEqual(mgr.session_key_for(other), plan.session_key)


class TestServeIntegrationAndQwen4Template(unittest.TestCase):
    def test_usage_reporting_flag(self):
        handler = Handler.__new__(Handler)
        m = types.SimpleNamespace(
            compaction_config=compaction.CompactionConfig(mode="mask", report_effective_usage=False),
            stats={
                "effective_prompt_tokens": 16000,
                "original_prompt_tokens": 32000,
                "cached_tokens": 12000,
                "completion_tokens": 120,
                "compaction": {"mode": "mask", "applied": True},
            },
            _count_text_tokens=lambda s: len(s.split()),
        )
        u_orig = handler._build_usage(m, "some thought")
        self.assertEqual(u_orig["prompt_tokens"], 32000)
        self.assertEqual(u_orig["prompt_tokens_details"]["cached_tokens"], 12000)
        self.assertEqual(u_orig["completion_tokens_details"]["reasoning_tokens"], 2)
        self.assertIn("shifter_compaction", u_orig)

        m.compaction_config.report_effective_usage = True
        u_eff = handler._build_usage(m, "some thought")
        self.assertEqual(u_eff["prompt_tokens"], 16000)

    def test_qwen4_jinja_template_renders_and_preserves_prefix(self):
        model_dir = os.path.join(ROOT, "models", "qwen4-exl3-4.17bpw")
        jinja_path = os.path.join(model_dir, "chat_template.jinja")
        tok_path = os.path.join(model_dir, "tokenizer.json")
        if not (os.path.isfile(jinja_path) and os.path.isfile(tok_path)):
            self.skipTest("Qwen4 EXL3 tokenizer/template not found")

        import re
        from jinja2.sandbox import ImmutableSandboxedEnvironment
        from tokenizers import Tokenizer

        with open(jinja_path, "r", encoding="utf-8") as f:
            tmpl_src = re.sub(r"\{%-?\s*(?:end)?generation\s*-?%\}", "", f.read())
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        env.globals["raise_exception"] = lambda msg: (_ for _ in ()).throw(ValueError(msg))
        env.filters["tojson"] = lambda v, indent=None, sort_keys=False, separators=None: json.dumps(
            v, ensure_ascii=False, indent=indent, sort_keys=sort_keys, separators=separators
        )
        tmpl = env.from_string(tmpl_src)
        tok = Tokenizer.from_file(tok_path)
        count_fn = lambda s: len(tok.encode(s, add_special_tokens=False).ids) if s else 0

        cfg = compaction.CompactionConfig(
            mode="mask", start_tokens=900, target_tokens=500, protect_tokens=300, min_savings=150, min_tool_tokens=50
        )
        mgr = compaction.CompactionManager(cfg, text_tok_fn=count_fn)
        tools = [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}}]

        convo = [{"role": "system", "content": "Be concise."}]
        for t in range(3):
            convo.extend(make_tool_turn(t, f"Task {t}", [f"line {i}\n" * 60 for i in range(2)]))

        m1 = normalize_messages(convo + [{"role": "user", "content": "Step A"}])
        r1 = mgr.apply(m1, tools=tools)
        self.assertTrue(r1.applied)
        p1 = tmpl.render(messages=r1.messages, tools=tools, add_generation_prompt=True)
        ids1 = tok.encode(p1, add_special_tokens=False).ids

        # Follow-up request below re-compaction threshold must preserve exact token prefix up to generation prompt
        m2 = normalize_messages(convo + [{"role": "user", "content": "Step A"}, {"role": "assistant", "content": "OK"}, {"role": "user", "content": "Step B"}])
        r2 = mgr.apply(m2, tools=tools)
        self.assertFalse(r2.rebuilt)
        p2 = tmpl.render(messages=r2.messages, tools=tools, add_generation_prompt=True)
        ids2 = tok.encode(p2, add_special_tokens=False).ids

        # Exact prefix match up to the last user message boundary
        p1_no_gen = tmpl.render(messages=r1.messages, tools=tools, add_generation_prompt=False)
        ids1_no_gen = tok.encode(p1_no_gen, add_special_tokens=False).ids
        self.assertEqual(ids2[:len(ids1_no_gen)], ids1_no_gen)
        self.assertLess(len(ids1), count_fn(tmpl.render(messages=m1, tools=tools, add_generation_prompt=True)))


if __name__ == "__main__":
    unittest.main()
