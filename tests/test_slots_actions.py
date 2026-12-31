#!/usr/bin/env python3
"""Contract tests for the llama.cpp-compatible POST /slots/:id_slot actions
(save/restore/erase) and the --slots / --slot-save-path gates.

The engine under test is a real Engine object whose worker process is replaced
by an in-process simulation of the snapshot ops, so no GPU or model file is
needed.
"""

import io
import json
import os
import sys
import tempfile
import threading
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import shifter_serve.engine as serve_engine  # noqa: E402
from shifter_serve.generation import Model  # noqa: E402
from shifter_serve.http_api import Handler, valid_slot_filename  # noqa: E402


def post(path, body, model):
    """Issue a POST against Handler; return (status head, parsed JSON body)."""
    data = json.dumps(body).encode() if body is not None else b""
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
    handler.model = model
    handler.do_POST()
    head, resp = handler.wfile.getvalue().split(b"\r\n\r\n", 1)
    return head, json.loads(resp)


def make_engine(tokens=None, model_fp="fp1", capacity=100, session_slots=0,
                vision=False):
    """A real Engine with its worker replaced by an in-process op simulation."""
    e = serve_engine.Engine.__new__(serve_engine.Engine)
    e.lock = threading.Lock()
    e.tokens = list(tokens or [])
    e.active = {}
    e.pinned = {}
    e.prompt_snapshot = None
    e.live_owner = "active"
    e.fg_saved_tokens = None
    e.model_fp = model_fp
    e.capacity = capacity
    e.session_slots = session_slots
    e.vision = vision
    e.fg_waiting = 0
    e.kept = []
    e.generation = 0
    e.p = object()  # non-None: the real call() would try to recover otherwise
    e.snaps = {}    # slot -> {"tokens": [...]}: the simulated snapshot slots
    e.pos = len(e.tokens)

    def fake_call(**req):
        op = req.get("op")
        if op == "snapshot":
            e.snaps[req["slot"]] = {"tokens": list(e.tokens)}
            e.pos = len(e.tokens)
            return {"ok": True, "pos": e.pos}
        if op == "restore":
            s = e.snaps.get(req["slot"])
            if s is None:
                return {"ok": False}
            e.tokens = list(s["tokens"])
            e.pos = len(e.tokens)
            return {"ok": True, "pos": e.pos}
        if op == "reset":
            e.tokens = []
            e.pos = 0
            return {"pos": 0}
        if op == "save_snapshot":
            with open(req["path"], "wb") as f:
                f.write(b"FAKEKV" + json.dumps(e.snaps[req["slot"]]["tokens"]).encode())
            return {"ok": True}
        if op == "load_snapshot":
            try:
                with open(req["path"], "rb") as f:
                    data = f.read()
                toks = json.loads(data[len(b"FAKEKV"):])
            except (OSError, ValueError):
                return {"ok": False}
            e.snaps[req["slot"]] = {"tokens": toks}
            return {"ok": True}
        if op == "free_snapshot":
            e.snaps.pop(req["slot"], None)
            return {"ok": True}
        raise AssertionError("unexpected op " + str(op))

    e.call = fake_call
    return e


def make_action_model(engine, slot_save_path="", endpoint_slots=True):
    model = Model.__new__(Model)
    model.engine = engine
    model.endpoint_slots = endpoint_slots
    model.slot_save_path = slot_save_path
    model.last_stats = None
    model.live_stats = None
    return model


class TestFilenameValidation(unittest.TestCase):
    def test_valid_names(self):
        for name in ("conv.state", "a", "state-1.kv", "convé.state", "a b",
                     "x" * 255, "中文.state"):
            self.assertTrue(valid_slot_filename(name), name)

    def test_empty_and_non_string(self):
        for name in ("", None, 123, ["a"], {"a": 1}):
            self.assertFalse(valid_slot_filename(name), repr(name))

    def test_path_separators_and_shell_illegal(self):
        for name in ("a/b", "a\\b", "a:b", "a*b", "a?b", 'a"b', "a<b", "a>b",
                     "a|b", "../x", "..", ".", "a..b"):
            self.assertFalse(valid_slot_filename(name), name)

    def test_leading_trailing_space_and_dot(self):
        for name in (" lead", "trail ", "trail.", " ."):
            self.assertFalse(valid_slot_filename(name), name)

    def test_control_characters(self):
        for name in ("a\nb", "a\x00b", "a\x1fb", "a\x7fb", "a\x80b", "a\x9fb"):
            self.assertFalse(valid_slot_filename(name), repr(name))

    def test_unicode_lookalikes_and_specials(self):
        for name in ("a\uFF0Eb", "a\u2215b", "a\u2216b", "a\uFFFD", "a\uFEFF",
                     "\ud800", "\udfff"):
            self.assertFalse(valid_slot_filename(name), repr(name))

    def test_too_long(self):
        self.assertFalse(valid_slot_filename("x" * 256))
        # 255 bytes, not 255 characters: multibyte names count bytes.
        self.assertFalse(valid_slot_filename("é" * 128))


class TestSlotsActionGates(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_no_save_path_is_501(self):
        model = make_action_model(make_engine(), slot_save_path="")
        head, payload = post("/slots/0?action=erase", None, model)
        self.assertTrue(head.startswith(b"HTTP/1.1 501"))
        self.assertEqual(payload, {"error": {
            "code": 501,
            "message": "This server does not support slots action. "
                       "Start it with `--slot-save-path`",
            "type": "not_supported_error"}})

    def test_invalid_slot_id(self):
        model = make_action_model(make_engine(), slot_save_path=self.tmp.name)
        for path in ("/slots/1", "/slots/abc", "/slots/-1",
                     "/slots/0/extra", "/slots/99"):
            head, payload = post(path + "?action=erase", None, model)
            self.assertTrue(head.startswith(b"HTTP/1.1 400"), path)
            self.assertEqual(payload, {"error": {"code": 400,
                                                 "message": "Invalid slot ID",
                                                 "type": "invalid_request_error"}}, path)

    def test_invalid_action(self):
        model = make_action_model(make_engine(), slot_save_path=self.tmp.name)
        for qs in ("", "?action=foo", "?action=", "?action=SAVE"):
            head, payload = post("/slots/0" + qs, None, model)
            self.assertTrue(head.startswith(b"HTTP/1.1 400"), qs)
            self.assertEqual(payload, {"error": {"code": 400,
                                                 "message": "Invalid action",
                                                 "type": "invalid_request_error"}}, qs)

    def test_invalid_filename(self):
        model = make_action_model(make_engine(), slot_save_path=self.tmp.name)
        for body in (None, {}, {"filename": ""}, {"filename": "../x"},
                     {"filename": "a/b"}, {"filename": 123}, {"filename": "a..b"}):
            head, payload = post("/slots/0?action=save", body, model)
            self.assertTrue(head.startswith(b"HTTP/1.1 400"), repr(body))
            self.assertEqual(payload, {"error": {"code": 400,
                                                 "message": "Invalid filename",
                                                 "type": "invalid_request_error"}}, repr(body))

    def test_busy_slot_is_503(self):
        # llama.cpp defers a task on a busy slot; shifter answers 503.
        for busy in ({"fg_waiting": 1}, {"live_stats": {"decoded": 1}}):
            engine = make_engine([1, 2])
            engine.fg_waiting = busy.get("fg_waiting", 0)
            model = make_action_model(engine, slot_save_path=self.tmp.name)
            model.live_stats = busy.get("live_stats")
            head, payload = post("/slots/0?action=erase", None, model)
            self.assertTrue(head.startswith(b"HTTP/1.1 503"), repr(busy))
            self.assertEqual(payload, {"error": {"code": 503,
                                                 "message": "no slot available",
                                                 "type": "unavailable_error"}}, repr(busy))

    def test_filename_validated_before_busy(self):
        # llama.cpp validates the filename at the route level, the busy slot at
        # task time: an invalid filename on a busy slot still answers 400.
        engine = make_engine([1, 2])
        engine.fg_waiting = 1
        model = make_action_model(engine, slot_save_path=self.tmp.name)
        head, payload = post("/slots/0?action=save", {"filename": "../x"}, model)
        self.assertTrue(head.startswith(b"HTTP/1.1 400"))
        self.assertEqual(payload["error"]["message"], "Invalid filename")

    def test_lock_held_is_503(self):
        # The race guard: a run may have taken the lock after the busy check.
        engine = make_engine([1, 2])
        model = make_action_model(engine, slot_save_path=self.tmp.name)
        self.assertTrue(engine.lock.acquire(blocking=False))
        try:
            head, payload = post("/slots/0?action=erase", None, model)
        finally:
            engine.lock.release()
        self.assertTrue(head.startswith(b"HTTP/1.1 503"))
        self.assertEqual(payload["error"]["message"], "no slot available")

    def test_post_without_id_is_404(self):
        model = make_action_model(make_engine(), slot_save_path=self.tmp.name)
        head, _ = post("/slots", None, model)
        self.assertTrue(head.startswith(b"HTTP/1.1 404"))

    def test_no_slots_flag_gates_get_only(self):
        # llama.cpp gates GET /slots on --slots but POST actions on
        # --slot-save-path alone.
        engine = make_engine([1, 2])
        model = make_action_model(engine, slot_save_path=self.tmp.name,
                                  endpoint_slots=False)
        handler = Handler.__new__(Handler)
        handler.path = "/slots"
        handler.requestline = "GET /slots HTTP/1.1"
        handler.request_version = "HTTP/1.1"
        handler.command = "GET"
        handler.client_address = ("127.0.0.1", 51000)
        handler.log_message = lambda *a: None
        handler.headers = {}
        handler.rfile = io.BytesIO(b"")
        handler.wfile = io.BytesIO()
        handler.model = model
        handler.do_GET()
        head, body = handler.wfile.getvalue().split(b"\r\n\r\n", 1)
        self.assertTrue(head.startswith(b"HTTP/1.1 501"))
        self.assertEqual(json.loads(body), {"error": {
            "code": 501,
            "message": "This server does not support slots endpoint. "
                       "Start it with `--slots`",
            "type": "not_supported_error"}})
        # The action endpoint still answers.
        head, payload = post("/slots/0?action=erase", None, model)
        self.assertTrue(head.startswith(b"HTTP/1.1 200"))
        self.assertEqual(payload, {"id_slot": 0, "n_erased": 2})


class TestSlotSave(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_save_writes_kv_and_meta(self):
        engine = make_engine([1, 2, 3])
        model = make_action_model(engine, slot_save_path=self.tmp.name)
        head, payload = post("/slots/0?action=save", {"filename": "conv.state"}, model)
        self.assertTrue(head.startswith(b"HTTP/1.1 200"))
        self.assertEqual(payload["id_slot"], 0)
        self.assertEqual(payload["filename"], "conv.state")
        self.assertEqual(payload["n_saved"], 3)
        kv_path = os.path.join(self.tmp.name, "conv.state")
        meta_path = kv_path + ".json"
        self.assertTrue(os.path.isfile(kv_path))
        self.assertTrue(os.path.isfile(meta_path))
        self.assertEqual(payload["n_written"],
                         os.path.getsize(kv_path) + os.path.getsize(meta_path))
        self.assertGreaterEqual(payload["timings"]["save_ms"], 0.0)
        with open(meta_path) as f:
            meta = json.load(f)
        self.assertEqual(meta["version"], 1)
        self.assertEqual(meta["model_fp"], "fp1")
        self.assertEqual(meta["tokens"], [1, 2, 3])
        self.assertEqual(meta["pos"], 3)
        # The scratch snapshot slot is freed again.
        self.assertNotIn(engine._action_slot(), engine.snaps)

    def test_save_empty_slot_is_500(self):
        # The worker refuses empty snapshots (pos == 0); llama.cpp would save
        # an empty state, shifter cannot.
        engine = make_engine([])
        model = make_action_model(engine, slot_save_path=self.tmp.name)
        head, payload = post("/slots/0?action=save", {"filename": "conv.state"}, model)
        self.assertTrue(head.startswith(b"HTTP/1.1 500"))
        self.assertEqual(payload, {"error": {
            "code": 500,
            "message": "Unable to save slot: the slot holds no conversation",
            "type": "server_error"}})

    def test_save_restores_fg_state_first(self):
        # A paused background candidate must not be saved as the conversation.
        engine = make_engine([99, 98])  # the candidate's tokens are live
        engine.live_owner = "candidate"
        engine.fg_saved_tokens = [1, 2, 3]
        engine.snaps[serve_engine.FG_SAVE_SLOT] = {"tokens": [1, 2, 3]}
        model = make_action_model(engine, slot_save_path=self.tmp.name)
        head, payload = post("/slots/0?action=save", {"filename": "conv.state"}, model)
        self.assertTrue(head.startswith(b"HTTP/1.1 200"))
        self.assertEqual(payload["n_saved"], 3)
        with open(os.path.join(self.tmp.name, "conv.state.json")) as f:
            self.assertEqual(json.load(f)["tokens"], [1, 2, 3])

    def test_save_vision_detail(self):
        engine = make_engine([1, 2], vision=True)
        real_call = engine.call

        def fake_call(**req):
            if req.get("op") == "save_snapshot":
                return {"ok": False}  # the worker refuses vision snapshots
            return real_call(**req)

        engine.call = fake_call
        with self.assertRaises(serve_engine.SlotSaveError) as ctx:
            engine.save_slot_state(os.path.join(self.tmp.name, "conv.state"))
        self.assertEqual(str(ctx.exception), "vision slot state cannot be saved")

    def test_action_slot_avoids_session_pairs(self):
        engine = make_engine(session_slots=2)
        action = engine._action_slot()
        for i in range(engine.session_slots + 1):
            kv, st = engine._session_pair(i)
            self.assertNotIn(action, (kv, st))


class TestSlotRestore(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def _save(self, engine, filename="conv.state", tokens=None):
        if tokens is not None:
            engine.tokens = list(tokens)
        model = make_action_model(engine, slot_save_path=self.tmp.name)
        head, payload = post("/slots/0?action=save", {"filename": filename}, model)
        self.assertTrue(head.startswith(b"HTTP/1.1 200"), payload)
        return payload

    def test_round_trip(self):
        engine = make_engine([1, 2, 3])
        self._save(engine)
        # Another conversation takes over the slot.
        engine.tokens = [7, 7]
        engine.active = {serve_engine.ACTIVE_SYS_SLOT: [7]}
        engine.prompt_snapshot = [7, 7]
        engine.fg_saved_tokens = [7]
        model = make_action_model(engine, slot_save_path=self.tmp.name)
        head, payload = post("/slots/0?action=restore", {"filename": "conv.state"}, model)
        self.assertTrue(head.startswith(b"HTTP/1.1 200"))
        self.assertEqual(payload["id_slot"], 0)
        self.assertEqual(payload["filename"], "conv.state")
        self.assertEqual(payload["n_restored"], 3)
        kv_path = os.path.join(self.tmp.name, "conv.state")
        self.assertEqual(payload["n_read"],
                         os.path.getsize(kv_path) + os.path.getsize(kv_path + ".json"))
        self.assertGreaterEqual(payload["timings"]["restore_ms"], 0.0)
        # The live state is the saved conversation again.
        self.assertEqual(engine.tokens, [1, 2, 3])
        self.assertEqual(engine.active, {})
        self.assertIsNone(engine.prompt_snapshot)
        self.assertEqual(engine.live_owner, "active")
        self.assertIsNone(engine.fg_saved_tokens)
        self.assertNotIn(engine._action_slot(), engine.snaps)

    def test_missing_file_is_400(self):
        engine = make_engine([1, 2])
        model = make_action_model(engine, slot_save_path=self.tmp.name)
        head, payload = post("/slots/0?action=restore", {"filename": "nope.state"}, model)
        self.assertTrue(head.startswith(b"HTTP/1.1 400"))
        self.assertEqual(payload, {"error": {
            "code": 400,
            "message": "Unable to restore slot: No available space in KV cache "
                       "or invalid slot save file",
            "type": "invalid_request_error"}})
        # The live state is untouched.
        self.assertEqual(engine.tokens, [1, 2])

    def test_foreign_model_is_400(self):
        engine = make_engine([1, 2], model_fp="fp1")
        self._save(engine)
        other = make_engine([9], model_fp="fp2")
        model = make_action_model(other, slot_save_path=self.tmp.name)
        head, payload = post("/slots/0?action=restore", {"filename": "conv.state"}, model)
        self.assertTrue(head.startswith(b"HTTP/1.1 400"))
        self.assertIn("invalid slot save file", payload["error"]["message"])
        self.assertEqual(other.tokens, [9])

    def test_too_big_is_400(self):
        engine = make_engine([1, 2], capacity=3)
        # Save under a large capacity, then restore into a small one.
        big = make_engine([1, 2, 3], capacity=100)
        model = make_action_model(big, slot_save_path=self.tmp.name)
        head, _ = post("/slots/0?action=save", {"filename": "conv.state"}, model)
        self.assertTrue(head.startswith(b"HTTP/1.1 200"))
        model = make_action_model(engine, slot_save_path=self.tmp.name)
        head, payload = post("/slots/0?action=restore", {"filename": "conv.state"}, model)
        self.assertTrue(head.startswith(b"HTTP/1.1 400"))
        self.assertEqual(payload["error"]["message"],
                         "Unable to restore slot: Restored prompt does not fit "
                         "in the slot context")

    def test_corrupt_meta_is_400(self):
        engine = make_engine([1, 2])
        self._save(engine)
        with open(os.path.join(self.tmp.name, "conv.state.json"), "w") as f:
            f.write("{not json")
        model = make_action_model(engine, slot_save_path=self.tmp.name)
        head, payload = post("/slots/0?action=restore", {"filename": "conv.state"}, model)
        self.assertTrue(head.startswith(b"HTTP/1.1 400"))
        self.assertIn("invalid slot save file", payload["error"]["message"])

    def test_restore_replaces_busy_candidate_safely(self):
        # A paused background candidate: ensure_active_live brings the fg
        # conversation back first, then the saved file replaces it.
        engine = make_engine([99, 98])
        engine.live_owner = "candidate"
        engine.fg_saved_tokens = [1, 2, 3]
        engine.snaps[serve_engine.FG_SAVE_SLOT] = {"tokens": [1, 2, 3]}
        self._save(make_engine([4, 5]), tokens=[4, 5])
        model = make_action_model(engine, slot_save_path=self.tmp.name)
        head, payload = post("/slots/0?action=restore", {"filename": "conv.state"}, model)
        self.assertTrue(head.startswith(b"HTTP/1.1 200"))
        self.assertEqual(payload["n_restored"], 2)
        self.assertEqual(engine.tokens, [4, 5])
        self.assertEqual(engine.live_owner, "active")


class TestSlotErase(unittest.TestCase):
    def test_erase_clears_the_conversation(self):
        engine = make_engine([1, 2, 3])
        engine.active = {serve_engine.ACTIVE_SYS_SLOT: [1]}
        engine.prompt_snapshot = [1, 2]
        model = make_action_model(engine, slot_save_path="/tmp")
        head, payload = post("/slots/0?action=erase", None, model)
        self.assertTrue(head.startswith(b"HTTP/1.1 200"))
        self.assertEqual(payload, {"id_slot": 0, "n_erased": 3})
        self.assertEqual(engine.tokens, [])
        self.assertEqual(engine.active, {})
        self.assertIsNone(engine.prompt_snapshot)
        self.assertEqual(engine.live_owner, "active")
        self.assertIsNone(engine.fg_saved_tokens)

    def test_erase_empty_slot(self):
        engine = make_engine([])
        model = make_action_model(engine, slot_save_path="/tmp")
        head, payload = post("/slots/0?action=erase", None, model)
        self.assertTrue(head.startswith(b"HTTP/1.1 200"))
        self.assertEqual(payload, {"id_slot": 0, "n_erased": 0})

    def test_erase_ignores_filename(self):
        # llama.cpp's erase takes no body; a filename in the body is ignored.
        engine = make_engine([1])
        model = make_action_model(engine, slot_save_path="/tmp")
        head, payload = post("/slots/0?action=erase", {"filename": "../evil"}, model)
        self.assertTrue(head.startswith(b"HTTP/1.1 200"))
        self.assertEqual(payload["n_erased"], 1)


if __name__ == "__main__":
    unittest.main()