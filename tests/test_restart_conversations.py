#!/usr/bin/env python3
"""Conversations that survive a restart of the server (--keep-conversations restart).

The files, limits and failures are tested on the engine with the in-process worker of
test_keep_conversations. TestProcesses starts serve.py with fake_engine.py and sends real signals."""

import glob
import http.client
import json
import os
import random
import re
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
import zlib
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for path in (ROOT, os.path.join(ROOT, "tests")):
    if path not in sys.path:
        sys.path.insert(0, path)

import shifter_serve.app as serve_app  # noqa: E402
import shifter_serve.engine as serve_engine  # noqa: E402
from shifter_serve.metrics import Metrics  # noqa: E402
import test_idle_unload as idle  # noqa: E402
from test_keep_conversations import (  # noqa: E402
    CHAT, QUESTION, KeepTestCase, KvWorker, convo, die, edited, on_the_second, refuse)

DAY = 86400


class Worker(KvWorker):
    killed = False

    def kill(self):
        if not self.eof or self.ignores_eof:
            self.killed = self.terminated = True


class RestartTestCase(KeepTestCase):
    def setUp(self):
        super().setUp()
        self.identity = "id"
        self.patch(serve_engine.Engine, "_conversations_fp", lambda engine: self.identity)

    def make_engine(self, *workers, **kwargs):
        kwargs.setdefault("keep_conversations", "restart")
        return super().make_engine(*(workers or (Worker(),)), **kwargs)

    def stopped(self, *prompts, **kwargs):
        """Answer `prompts` in a server and stop it."""
        engine = self.make_engine(session_slots=5, **kwargs)
        for prompt in prompts:
            self.ask(engine, prompt)
        engine.stop()
        self.assertIsNone(engine.p)
        return engine

    def files(self, suffix=""):
        return sorted(glob.glob(os.path.join(self.saves, "*" + suffix)))

    def on_disk(self):
        """Tokens of the conversations on disk, the last used first."""
        metas = []
        for path in self.files(".json"):
            self.assertTrue(os.path.exists(path[:-5] + ".kv"))
            with open(path) as f:
                metas.append(json.load(f))
        return [m["tokens"] for m in sorted(metas, key=lambda m: -m["updated"])]

    def write(self, i, age=0.0, tokens=None, identity="other", **extra):
        """A conversation as a server left it `age` seconds ago; `extra` goes into its .json."""
        os.makedirs(self.saves, exist_ok=True)
        base = os.path.join(self.saves, "%032x" % i)
        with open(base + ".kv", "wb"):
            pass
        with open(base + ".json", "w") as f:
            json.dump({"version": 1, "model_fp": identity, "tokens": tokens or convo(i),
                       "updated": time.time() - age, "crc32": 0, **extra}, f)
        return base

    def make_old(self, *paths, age=601):
        for path in paths:
            os.utime(path, (time.time() - age,) * 2)


class TestSaved(RestartTestCase):
    def test_the_next_server_continues_them(self):
        a, b, c = convo(1), convo(2), convo(3)
        self.stopped(a, b, c)
        self.assertEqual(self.on_disk(), [c[:-1], b[:-1], a[:-1]])
        worker = Worker()
        engine = self.make_engine(worker)
        self.assertEqual(self.kept(engine), [c[:-1], b[:-1], a[:-1]])
        self.assertEqual(worker.ops, [])  # nothing is loaded at start
        for prompt in (a, c, b):
            self.assertEqual(self.ask(engine, prompt + [8, 8, 9]), "file@19")

    def test_files_and_their_modes(self):
        umask = os.umask(0o022)
        self.addCleanup(os.umask, umask)
        self.stopped(convo(1))
        kv, meta = self.files(".kv")[0], self.files(".json")[0]
        self.assertEqual(self.files(), [meta, kv])
        self.assertRegex(os.path.basename(kv), r"^[0-9a-f]{32}\.kv$")
        self.assertEqual(kv[:-3], meta[:-5])
        self.assertEqual([stat.S_IMODE(os.stat(p).st_mode) for p in (self.saves, kv, meta)], [0o700, 0o600, 0o600])
        with open(meta) as f, open(kv, "rb") as data:
            meta = json.load(f)
            self.assertEqual(meta["crc32"], zlib.crc32(data.read()))
        self.assertEqual((meta["version"], meta["model_fp"], meta["tokens"]), (1, "id", convo(1)[:-1]))
        self.assertAlmostEqual(meta["updated"], time.time(), delta=5)

    def test_an_unload_writes_them_too_and_the_stop_only_what_is_new(self):
        engine = self.make_engine(Worker(), Worker())
        self.ask(engine, convo(1))
        self.assertTrue(engine.unload())
        self.assertEqual((self.on_disk(), self.open_saves()), ([convo(1)[:-1]], 0))
        engine.stop()
        self.assertEqual(self.spawns(), 1)
        self.assertEqual(self.on_disk(), [convo(1)[:-1]])

    def test_the_file_says_when_the_conversation_was_used_last(self):
        engine = self.make_engine()
        self.ask(engine, convo(1))
        engine.last_used -= 3 * DAY
        engine.stop()
        with open(self.files(".json")[0]) as f:
            self.assertAlmostEqual(json.load(f)["updated"], time.time() - 3 * DAY, delta=5)
        engine = self.make_engine()
        self.assertAlmostEqual(engine.kept[0]["last_used"], time.monotonic() - 3 * DAY, delta=5)

    def test_a_save_that_fails_leaves_no_files(self):
        def disk_full(*args, **kwargs):
            raise OSError("disk full")

        for name, on, write_meta in (("refused", {"save_snapshot": refuse}, None), ("worker died", {"save_snapshot": die}, None),
                                     ("disk full", {}, disk_full)):
            with self.subTest(name):
                engine = self.make_engine(Worker(on=on))
                if write_meta:
                    engine._write_meta = write_meta
                self.ask(engine, convo(1))
                engine.stop()
                self.assertEqual((engine.p, engine.kept, self.files(), self.spawns()), (None, [], [], 1))


class TestStop(RestartTestCase):
    def test_waiting_requests_do_not_interrupt_the_saves(self):
        engine = self.make_engine(session_slots=1)
        self.ask(engine, convo(1))
        self.ask(engine, convo(2))
        engine.begin_fg_wait()
        engine.stop()
        self.assertEqual(len(self.on_disk()), 2)

    def test_an_unload_under_way_makes_room(self):
        saving, stopping = threading.Event(), threading.Event()
        worker = Worker(on={"save_snapshot": lambda: saving.set() or stopping.wait(5) and None})
        engine = self.make_engine(worker, session_slots=1)
        self.ask(engine, convo(1))
        self.ask(engine, convo(2))
        unload = threading.Thread(target=engine.unload)
        unload.start()
        self.assertTrue(saving.wait(5))
        stop = threading.Thread(target=engine.stop)
        stop.start()
        self.assertTrue(idle.wait_until(lambda: engine.fg_waiting))
        stopping.set()
        unload.join(5)
        stop.join(5)
        self.assertEqual((len(self.on_disk()), worker.ops.count("save_snapshot")), (2, 2))
        self.assertFalse(worker.killed)

    def test_a_request_ends_at_the_next_token_or_chunk(self):
        for op in ("feed", "next"):
            with self.subTest(op):
                worker = Worker()
                engine = self.make_engine(worker, preempt=True, preempt_chunk=4)
                self.ask(engine, convo(1))
                worker.on[op] = lambda: setattr(engine, "stopping", True)
                done = worker.ops.count(op)
                status, text = idle.request(idle.make_model(engine), "/v1/completions", {"prompt": "x" * 30})
                self.assertEqual((status, json.loads(text)["error"]["type"]), (503, "unavailable_error"))
                self.assertEqual(worker.ops.count(op), done + 1)
                self.assertEqual(worker.seq, engine.tokens)  # what the stop saves is what the worker holds

    def test_a_queued_request_does_not_start(self):
        worker = Worker()
        engine = self.make_engine(worker)
        engine.stopping = True
        model = idle.make_model(engine)
        for path, body in idle.GENERATION_REQUESTS.values():
            self.assertEqual(idle.request(model, path, body("abc"))[0], 503)
        self.assertEqual(worker.ops, [])

    def test_no_worker_is_started(self):
        for on in ({}, {"feed": die}):
            with self.subTest(on=on):
                engine = self.make_engine(Worker(on=on), Worker())
                if not on:
                    self.assertTrue(engine.unload())
                engine.stopping = True
                with self.assertRaises(serve_engine.ServerStopping):
                    engine.call(op="feed", ids=[1])
                self.assertEqual((engine.p, self.spawns()), (None, 1))

    def busy(self, op, engine):
        """Let `op` block until the worker is killed; return an event set when it does."""
        entered, killed = threading.Event(), threading.Event()
        worker = engine.p
        worker.on[op] = lambda: entered.set() or killed.wait(5) and die()
        kill = worker.kill
        worker.kill = lambda: kill() or killed.set()
        return entered

    def test_a_worker_that_stays_busy_is_killed(self):
        self.patch(serve_engine, "STOP_WAIT_S", 0.05)
        engine = self.make_engine(Worker(), Worker(), Worker())
        self.ask(engine, convo(1))
        self.assertTrue(engine.unload())
        self.ask(engine, convo(2))
        worker, busy, answers = engine.p, self.busy("feed", engine), []
        request = threading.Thread(target=lambda: answers.append(
            idle.request(idle.make_model(engine), "/v1/completions", {"prompt": "x" * 30})))
        request.start()
        self.assertTrue(busy.wait(5))
        engine.stop()
        request.join(5)
        self.assertTrue(worker.killed)
        self.assertEqual((answers[0][0], self.spawns()), (503, 2))
        self.assertEqual(self.on_disk(), [convo(1)[:-1]])  # what the unload wrote

    def test_a_model_that_is_still_loading_is_killed(self):
        self.patch(serve_engine, "STOP_WAIT_S", 0.05)
        gate = threading.Event()
        loading = Worker(hello_gate=gate)
        loading.kill = lambda: loading.out.clear() or gate.set()
        engine, answers = self.make_engine(Worker(), loading), []
        self.assertTrue(engine.unload())
        request = threading.Thread(target=lambda: answers.append(
            idle.request(idle.make_model(engine), "/v1/completions", {"prompt": "abc"})))
        request.start()
        self.assertTrue(idle.wait_until(lambda: engine.p is loading))
        engine.stop()
        request.join(5)
        self.assertEqual((answers[0][0], engine.p, self.spawns()), (503, None, 2))

    def test_a_file_that_is_being_loaded_then_stays(self):
        self.patch(serve_engine, "STOP_WAIT_S", 0.05)
        self.stopped(convo(1))
        engine = self.make_engine()
        busy, errors = self.busy("load_snapshot", engine), []

        def ask():
            try:
                engine.prepare(convo(1) + [9])
            except serve_engine.WorkerFailure as e:
                errors.append(type(e))

        with engine.lock:
            request = threading.Thread(target=ask)
            request.start()
            self.assertTrue(busy.wait(5))
            engine.stop()
            request.join(5)
        self.assertEqual(errors, [serve_engine.ServerStopping])
        self.assertEqual(self.ask(self.make_engine(), convo(1) + [9]), "file@19")

    def test_only_this_mode_shields_the_worker_from_signals(self):
        for mode in ("off", "unload", "restart"):
            with self.subTest(mode):
                worker, masks = Worker(ignores_eof=True), []
                before = signal.pthread_sigmask(signal.SIG_BLOCK, ())
                engine = self.make_engine(Worker(), keep_conversations=mode)
                self.popen.side_effect = lambda *args, **kwargs: (
                    masks.append(signal.pthread_sigmask(signal.SIG_BLOCK, ()) - before) or worker)
                self.assertTrue(engine.unload())
                engine.call(op="reset")
                shielded = mode == "restart"
                self.assertEqual(masks, [{signal.SIGTERM, signal.SIGINT} if shielded else set()])
                self.assertEqual(signal.pthread_sigmask(signal.SIG_BLOCK, ()), before)
                self.assertTrue(engine.unload())
                self.assertEqual((worker.terminated, worker.killed), (True, shielded))


class TestLoaded(RestartTestCase):
    def test_the_file_stays_until_a_longer_save_replaces_it(self):
        self.stopped(convo(1))
        old = self.files()
        for path in self.files(".json"):  # used last two days ago
            with open(path) as f:
                meta = json.load(f)
            with open(path, "w") as f:
                json.dump(dict(meta, updated=time.time() - 2 * DAY), f)
        engine = self.make_engine()
        longer = convo(1) + [8, 8, 9]
        self.assertEqual(self.ask(engine, longer), "file@19")
        self.assertEqual((self.files(), len(engine.kept)), (old, 1))
        with open(self.files(".json")[0]) as f:
            self.assertAlmostEqual(json.load(f)["updated"], time.time(), delta=5)
        self.assertEqual(self.ask(self.make_engine(), longer), "file@19")  # the first server was killed
        engine.stop()
        self.assertEqual(self.on_disk(), [longer[:-1]])
        self.assertEqual(len(self.files()), 2)

    def test_a_damaged_file(self):
        self.stopped(convo(1))
        with open(self.files(".kv")[0], "r+b") as f:
            f.seek(5)
            byte = f.read(1)
            f.seek(5)
            f.write(bytes([byte[0] ^ 1]))
        worker = Worker()
        engine = self.make_engine(worker)
        self.assertEqual(self.ask(engine, convo(1) + [9]), "miss")
        self.assertNotIn("load_snapshot", worker.ops)
        self.assertEqual((engine.kept, self.files()), ([], []))

    def test_a_damaged_json(self):
        base = self.write(1, identity="id")
        with open(base + ".json") as f:
            good = json.load(f)
        for text in ("[]", "[" * 100000, *(json.dumps({**good, key: value}) for key, value in (
                ("tokens", 5), ("tokens", None), ("crc32", "x"), ("updated", None), ("updated", [])))):
            with self.subTest(text[:80]):
                with open(base + ".json", "w") as f:
                    f.write(text)
                self.assertEqual(self.make_engine().kept, [])

    def test_a_file_deleted_by_someone_else_is_written_again(self):
        self.stopped(convo(1))
        engine = self.make_engine()
        self.assertEqual(self.ask(engine, convo(1) + [9]), "file@19")
        engine.tokens, engine.active = convo(1), {}
        for path in self.files():
            os.remove(path)
        engine.stop()
        self.assertEqual(self.on_disk(), [convo(1)])

    def test_a_file_the_worker_refuses(self):
        for op in ("load_snapshot", "restore"):
            with self.subTest(op):
                self.stopped(convo(1))
                engine = self.make_engine(Worker(on={op: refuse}))
                self.assertEqual(self.ask(engine, convo(1) + [9]), "miss")
                self.assertEqual((engine.kept, self.files()), ([], []))

    def test_a_file_that_kills_the_worker(self):
        self.stopped(convo(1))
        engine = self.make_engine(Worker(on={"load_snapshot": die}), Worker())
        with self.assertRaises(serve_engine.WorkerFailure):
            engine.prepare(convo(1) + [9])
        self.assertEqual((engine.kept, self.files()), ([], []))
        self.assertEqual(self.ask(engine, convo(1) + [9]), "miss")

    def test_a_file_that_kills_the_server_is_never_loaded_again(self):
        self.stopped(convo(1))
        self.make_old(*self.files())  # the last use; the load that failed was just now
        engine = self.make_engine()
        with self.assertRaises(KeyboardInterrupt), \
                mock.patch.object(serve_engine, "file_crc32", side_effect=KeyboardInterrupt), \
                mock.patch.object(engine, "_drop_kept"):  # a killed server does not get to this
            engine.prepare(convo(1) + [9])
        left = self.files()
        self.assertEqual([p[-13:] for p in left], [".json.loading", left[1][-13:]])
        for _ in range(2):
            engine = self.make_engine()
            self.assertEqual((engine.kept, self.files()), ([], left))
        self.make_old(*left)
        self.make_engine()
        self.assertEqual(self.files(), [])

    def test_too_little_memory_leaves_the_file(self):
        self.stopped(convo(1))
        files = self.files()
        engine = self.make_engine()
        self.available_mib = 1000 + serve_engine.KV_SLAB_POSITIONS
        self.assertEqual(self.ask(engine, convo(1) + [9]), "miss")
        self.assertEqual((self.files(), len(engine.kept)), (files, 1))

    def test_another_identity_neither_uses_nor_deletes_it(self):
        self.stopped(convo(1))
        files = self.files()
        self.identity = "another"
        engine = self.make_engine()
        self.assertEqual(self.ask(engine, convo(1) + [9]), "miss")
        engine.stop()
        self.assertLess(set(files), set(self.files()))
        self.assertEqual(len(self.files()), 4)
        self.identity = "id"
        self.assertEqual(self.ask(self.make_engine(), convo(1) + [9]), "file@19")

    def test_a_smaller_capacity_ignores_what_does_not_fit(self):
        for i, n in enumerate((63, 64), 1):
            self.write(i, tokens=convo(i, n), identity="id")
        worker = Worker()
        worker.out[0] = json.dumps(dict(json.loads(worker.out[0]), capacity=64)) + "\n"
        self.assertEqual(self.kept(self.make_engine(worker)), [convo(1, 63)])
        self.assertEqual(len(self.files()), 4)

    def test_erase_deletes_the_files(self):
        self.stopped(convo(1), convo(2))
        engine = self.make_engine()
        self.ask(engine, convo(1) + [9])
        model = idle.make_model(engine, slot_save_path=self.cache)
        self.assertEqual(idle.request(model, "/slots/0?action=erase", {})[0], 200)
        self.assertEqual(self.on_disk(), [convo(2)[:-1]])
        self.assertEqual(len(self.files()), 2)
        self.assertEqual(idle.request(model, "/slots/0?action=erase", {})[0], 200)  # nothing is live: all of them
        self.assertEqual(self.files(), [])


class TestEditPoint(RestartTestCase):
    def setUp(self):
        super().setUp()
        engine = self.make_engine()
        self.ask(engine, CHAT, QUESTION)
        engine.stop()
        self.suffixes = [".json", ".kv", ".state"]
        self.assertEqual([os.path.splitext(p)[1] for p in self.files()], self.suffixes)

    def meta(self):
        with open(self.files(".json")[0]) as f:
            return json.load(f)

    def test_the_last_question_is_edited(self):
        files, engine = self.files(), self.make_engine()
        self.assertEqual(self.ask(engine, edited(7), QUESTION), "file@70")
        self.assertEqual((self.files(), self.kept(engine)), (files, [CHAT[:-1]]))
        engine.stop()
        self.assertEqual(self.on_disk(), [edited(7)[:-1], CHAT[:-1]])
        self.assertEqual(len(self.files(".state")), 2)
        engine = self.make_engine()
        self.assertEqual(self.ask(engine, CHAT + [9]), "file@89")
        self.assertEqual(self.ask(engine, edited(8)), "snap@70")

    def test_the_next_question_replaces_all_files(self):
        old, engine = self.files(), self.make_engine()
        self.assertEqual(self.ask(engine, CHAT + [8, 8, 9, 9], 92), "file@89")
        self.assertEqual(self.files(), old)
        engine.stop()
        self.assertEqual(len(self.files()), 3)
        self.assertFalse(set(old) & set(self.files()))
        self.assertEqual(self.ask(self.make_engine(), CHAT + [8, 8, 7]), "file@92")

    def test_the_json_and_the_mode(self):
        meta, state = self.meta(), self.files(".state")[0]
        with open(state, "rb") as f:
            self.assertEqual(meta["state_crc32"], zlib.crc32(f.read()))
        self.assertEqual((meta["version"], meta["edit_pos"]), (1, QUESTION))
        self.assertEqual(stat.S_IMODE(os.stat(state).st_mode), 0o600)

    def test_a_json_without_it(self):
        """As an older server writes it when it has used the conversation; the .state is then a fragment."""
        meta = {k: v for k, v in self.meta().items() if k not in ("edit_pos", "state_crc32")}
        with open(self.files(".json")[0], "w") as f:
            json.dump(meta, f)
        self.make_old(*self.files())
        engine = self.make_engine()
        self.assertEqual([os.path.splitext(p)[1] for p in self.files()], [".json", ".kv"])
        self.assertEqual(self.ask(engine, CHAT + [9]), "file@89")
        self.assertEqual(self.ask(engine, edited(7)), "miss")

    def test_a_damaged_json(self):
        good = self.meta()
        for key, value in (("edit_pos", "x"), ("state_crc32", [])):
            with self.subTest(key):
                with open(self.files(".json")[0], "w") as f:
                    json.dump({**good, key: value}, f)
                self.assertEqual(self.make_engine().kept, [])

    def damage(self):
        with open(self.files(".state")[0], "a") as f:
            f.write(" ")

    def test_a_damaged_or_missing_state(self):
        for change in (self.damage, lambda: os.remove(self.files(".state")[0])):
            for prompt, label in ((CHAT + [9], "file@89"), (edited(7), "miss")):
                with self.subTest(change=change, label=label):
                    for path in self.files():
                        os.remove(path)
                    self.setUp()
                    change()
                    worker = Worker()
                    engine = self.make_engine(worker)
                    self.assertEqual(self.ask(engine, prompt), label)
                    self.assertEqual(worker.ops.count("load_snapshot"), 1)
                    # The conversation stays, without its edit point.
                    self.assertEqual((self.files(".state"), len(self.files())), ([], 2))
                    self.assertNotIn("edit_pos", self.meta())
                    self.assertEqual(self.ask(self.make_engine(), CHAT + [9]), "file@89")

    def test_a_state_that_kills_the_worker(self):
        engine = self.make_engine(Worker(on={"load_snapshot": on_the_second(die)}), Worker())
        with self.assertRaises(serve_engine.WorkerFailure):
            engine.prepare(edited(7))
        self.assertEqual((engine.kept, self.files()), ([], []))
        self.assertEqual(self.ask(engine, edited(7)), "miss")

    def test_a_save_that_fails(self):
        def disk_full(*args, **kwargs):
            raise OSError("disk full")

        for name, hook, suffixes in (("refused", refuse, [".json", ".kv"]), ("worker died", die, [".json", ".kv"]),
                                     ("no .json", None, [])):
            with self.subTest(name):
                for path in self.files():
                    os.remove(path)
                engine = self.make_engine(Worker(on={"save_snapshot": on_the_second(hook)} if hook else {}))
                if not hook:
                    engine._write_meta = disk_full
                self.ask(engine, CHAT, QUESTION)
                engine.stop()
                self.assertEqual([os.path.splitext(p)[1] for p in self.files()], suffixes)

    def test_erase_and_age_delete_it(self):
        engine = self.make_engine()
        self.ask(engine, edited(7), QUESTION)
        engine.erase_slot_state()  # the live one has no files: all go
        self.assertEqual(self.files(), [])
        self.setUp()
        engine = self.make_engine(kept_max_age=0.0)
        self.assertEqual((engine.kept, self.files()), ([], []))


class TestSweep(RestartTestCase):
    def test_at_start_in_every_mode(self):
        for mode in ("off", "unload", "restart"):
            with self.subTest(mode):
                bases = [self.write(i, age=i * 60) for i in range(1, 7)]
                self.make_engine(keep_conversations=mode)
                self.assertEqual(self.files(".json"), [b + ".json" for b in bases[:4]])
                self.assertEqual(self.files(".kv"), [b + ".kv" for b in bases[:4]])

    def test_a_week_unused(self):
        self.write(1, age=7 * DAY + 60)
        young = self.write(2, age=7 * DAY - 60)
        self.make_engine(keep_conversations="unload")
        self.assertEqual(self.files(), [young + ".json", young + ".kv"])

    def assert_expires(self, mode):
        self.patch(serve_engine, "KEPT_CHECK_S", 0.02)
        self.write(1, age=100, identity="id")  # listed by a server in restart mode
        self.write(2, age=100)  # another model's
        young = self.write(3, age=10)
        engine = self.make_engine(keep_conversations=mode, kept_max_age=101)
        self.assertTrue(engine.unload())
        with engine.lock:  # a request, a load or a save is under way
            time.sleep(1.2)
            self.assertEqual(len(self.files()), 6)
        self.assertTrue(idle.wait_until(lambda: len(self.files()) == 2 and not engine.kept))
        self.assertEqual(self.files(), [young + ".json", young + ".kv"])
        self.assertEqual((engine.p, self.spawns()), (None, 1))

    def test_too_old_while_the_server_runs(self):
        self.assert_expires("restart")

    def test_too_old_after_the_mode_was_switched_off(self):
        self.assert_expires("off")

    def test_a_conversation_that_is_already_too_old_is_not_written(self):
        engine = self.make_engine(kept_max_age=100)
        self.ask(engine, convo(1))
        engine.last_used -= 101
        engine.stop()
        self.assertEqual(self.files(), [])
        self.assertIn("unused for too long", sys.stderr.getvalue())

    def test_after_a_save(self):
        engine = self.make_engine(session_slots=1)
        self.ask(engine, convo(1))
        self.ask(engine, convo(2))
        others = [self.write(i, age=-60) for i in range(11, 14)]  # another server used these meanwhile
        engine.stop()
        self.assertEqual(self.on_disk()[3:], [convo(2)[:-1]])
        self.assertEqual(self.kept(engine), [convo(2)[:-1]])
        self.assertTrue(all(os.path.exists(b + ".kv") for b in others))

    def test_fragments_and_foreign_names(self):
        whole = self.write(1)
        cut = self.write(2)
        with open(cut + ".json", "w") as f:  # a power loss
            f.write('{"version": 1, "tok')
        names = ["%032x%s" % (i, s) for i, s in enumerate((
            ".kv", ".kv.tmp", ".state", ".state.tmp", ".json", ".json.tmp", ".json.loading"), 16)]
        foreign = ["mine.kv", "%032x.txt" % 1, "%031x.kv" % 1, "%032X.kv" % 0xABC]
        for name in names + foreign + [os.path.basename(whole) + ".json.tmp"]:
            with open(os.path.join(self.saves, name), "w"):
                pass
        before = self.files()
        self.make_engine(keep_conversations="off")
        self.assertEqual(self.files(), before)  # a server may be writing them now
        self.make_old(*before)
        self.make_engine(keep_conversations="off")
        self.assertEqual({os.path.basename(p) for p in self.files()},
                         {*foreign, os.path.basename(whole) + ".json", os.path.basename(whole) + ".kv"})


class TestRandom(RestartTestCase):
    def test_the_worker_always_holds_the_prompt(self):
        labels = set()
        for seed in range(10):
            with self.subTest(seed=seed):
                self.run_random(random.Random(seed), labels)
        self.assertLessEqual({"file", "session", "live", "miss"}, labels)

    def run_random(self, rng, labels):
        def start():
            engine = self.make_engine(session_slots=rng.randrange(3))
            self.popen.side_effect = lambda *args, **kwargs: Worker()
            return engine

        engine = start()
        convos = [convo(tag, rng.choice((4, 30, 90))) for tag in range(1, 7)]
        for _ in range(40):
            action = rng.random()
            if action < 0.6:
                i = rng.randrange(len(convos))
                question = max(0, len(convos[i]) - rng.randrange(2, 5))
                before = convos[i][:question]
                labels.add(self.ask(engine, convos[i], question).split("@")[0])
                convos[i] = convos[i] + rng.choice(([1, 1], [8] * 3)) + [9]
                if rng.random() < 0.2:  # an edited question
                    convos[i] = before + [7, 6, 7]
                elif rng.random() < 0.2:  # an edited history
                    convos[i] = convos[i][:rng.randrange(3, len(convos[i]))] + [7]
            elif action < 0.8:
                engine.unload()
            else:
                if rng.random() < 0.8:  # otherwise the server is killed
                    engine.stop()
                for path in self.files():
                    if rng.random() < 0.05:
                        os.remove(path)
                engine = start()
            whole = {p[:-3] for p in self.files(".kv")} & {p[:-5] for p in self.files(".json")}
            self.assertLessEqual(len(whole), serve_engine.MAX_KEPT)


class TestIdentity(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name
        os.makedirs(os.path.join(self.dir, "models", "exl3"))
        self.model = self.file("models/m-00001-of-00002.gguf")
        self.args = {"--capacity": "100", "--mmproj": self.file("mmproj.gguf"), "--mtp-file": self.file("mtp")}
        self.engine = self.file("engine")

    def file(self, name, mtime=1):
        path = os.path.join(self.dir, name)
        with open(path, "w") as f:
            f.write("same size")
        os.utime(path, (mtime, mtime))
        return path

    def identity(self, model=None, model_fp="fp", **args):
        engine = serve_engine.Engine.__new__(serve_engine.Engine)
        engine.model_fp = model_fp
        options = {"--model": model or self.model, **self.args, **{"--" + k: v for k, v in args.items()}}
        engine.cmd = [self.engine, "--serve", *(x for option in options.items() for x in option)]
        return engine._conversations_fp()

    def test_what_it_depends_on(self):
        first = self.identity()
        self.assertEqual(self.identity(), first)
        self.assertEqual(self.identity(capacity="50"), first)
        self.assertNotEqual(self.identity(model_fp="other"), first)
        self.assertNotEqual(self.identity(device="1"), first)
        for name in ("ENGINE_KV_Q8", "QWEN4_QSA_WINDOW", "QWEN36_FA_SLICE", "EXL3_MOE_RES"):
            with mock.patch.dict(os.environ, {name: "1"}):
                self.assertNotEqual(self.identity(), first)
        os.mkdir(os.path.join(self.dir, "spv"))
        self.file("spv/gemm.spv")
        self.assertNotEqual(self.identity(), first)
        first = self.identity()
        # Same name and size, other content.
        for name in ("models/m-00001-of-00002.gguf", "engine", "spv/gemm.spv", "mmproj.gguf", "mtp"):
            with self.subTest(name):
                self.file(name, mtime=2)
                self.assertNotEqual(self.identity(), first)
                self.file(name)
                self.assertEqual(self.identity(), first)

    def test_files_that_are_not_on_the_command_line(self):
        directory = os.path.dirname(self.file("models/exl3/a.safetensors"))
        for model, name in ((self.model, "models/m-00002-of-00002.gguf"), (self.model, "models/engram-Q8_0.gguf_file"),
                            (directory, "models/exl3/b.safetensors"), (directory, "models/engram-Q8_0.gguf_file")):
            with self.subTest(name):
                self.file(name)
                first = self.identity(model)
                self.file(name, mtime=2)
                self.assertNotEqual(self.identity(model), first)


class TestFlag(unittest.TestCase):
    parse = idle.TestFlag.parse

    def setUp(self):
        for signum in (signal.SIGTERM, signal.SIGINT):
            self.addCleanup(signal.signal, signum, signal.getsignal(signum))

    def test_restart_needs_a_cache_dir(self):
        self.assertEqual(self.parse("--keep-conversations", "restart").keep_conversations, "restart")
        with self.assertRaises(SystemExit) as caught:
            self.parse("--keep-conversations", "restart", "--cache-dir", "")
        self.assertEqual(caught.exception.code, 2)

    def test_max_age(self):
        self.assertEqual(self.parse("--conversation-max-age", "0.5").conversation_max_age, 0.5)
        for bad in ("0", "-1", "nan", "inf"):
            with self.subTest(bad), self.assertRaises(SystemExit):
                self.parse("--conversation-max-age", bad)

    def test_the_other_modes_leave_the_signals_alone(self):
        with mock.patch.object(signal, "signal") as install:
            for mode in ("off", "unload"):
                self.parse("--keep-conversations", mode)
            install.assert_not_called()
            self.parse("--keep-conversations", "restart")
            self.assertEqual({call.args[0] for call in install.call_args_list}, {signal.SIGTERM, signal.SIGINT})

    def test_a_signal_raises_only_while_the_model_loads(self):
        # An exception from a handler can get lost in the code it interrupts, so a server that runs checks a flag.
        for model in (None, mock.Mock()):
            with self.subTest(model=model), mock.patch.object(signal, "signal") as install, \
                    mock.patch.object(serve_app.Handler, "model", model):
                check = serve_app._handle_stop_signals()
                check()
                handler = install.call_args.args[1]
                if model is None:
                    with self.assertRaises(SystemExit):
                        handler(signal.SIGTERM, None)
                else:
                    handler(signal.SIGTERM, None)
                handler(signal.SIGTERM, None)
                with self.assertRaises(SystemExit):  # also when the first one got lost
                    check()

    def test_the_stop_waits_for_the_last_answers(self):
        metrics = Metrics()
        metrics.begin()
        answer = threading.Timer(0.1, metrics.end, ("errors",))
        with mock.patch.object(serve_app.Handler, "metrics", metrics), mock.patch.object(serve_app.Handler, "model"):
            answer.start()
            serve_app._stop(mock.Mock())
        self.assertEqual(metrics.in_flight(), 0)


class Server:
    """serve.py with fake_engine.py, in a process group of its own as under a supervisor or a shell."""

    def __init__(self, test, mode="restart", ready=True, stderr=None, reply=2, **sleep):
        self.dir = test.dir
        self.log_path = os.path.join(self.dir, "ops")
        open(self.log_path, "w").close()
        env = dict(os.environ, FAKE_LOG=self.log_path, FAKE_SLEEP=json.dumps(sleep), FAKE_REPLY=str(reply))
        with open(os.path.join(self.dir, "stderr"), "w") as log:
            self.p = subprocess.Popen(
                [sys.executable, os.path.join(ROOT, "serve.py"), "--model", os.path.join(self.dir, "model"),
                 "--engine", os.path.join(ROOT, "tests", "fake_engine.py"), "--port", "0", "--spec-k", "0",
                 "--cache-dir", os.path.join(self.dir, "cache"), "--keep-conversations", mode],
                env=env, stdout=subprocess.DEVNULL, stderr=stderr or log, text=True, start_new_session=True)
        test.addCleanup(self.kill)
        self.test = test
        if ready:
            self.port = self.wait_for_port()

    def wait_for_port(self):
        if self.p.stderr:
            return int(re.search(r"\(port (\d+)\)", next(line for line in self.p.stderr if "(port" in line))[1])
        self.wait_until(lambda: "(port" in self.stderr())
        return int(re.search(r"\(port (\d+)\)", self.stderr())[1])

    def stderr(self):
        with open(os.path.join(self.dir, "stderr")) as f:
            return f.read()

    def ops(self):
        with open(self.log_path) as f:
            return [line.split()[1] for line in f]

    def wait_until(self, condition):
        self.test.assertTrue(idle.wait_until(lambda: condition() or self.p.poll() is not None, 10), self.stderr())
        self.test.assertTrue(condition(), self.stderr())

    def signal(self, signum):
        os.killpg(self.p.pid, signum)

    def kill(self):
        try:
            self.signal(signal.SIGKILL)
        except ProcessLookupError:
            pass
        self.p.wait(10)
        if self.p.stderr:
            self.p.stderr.close()

    def wait(self):
        """The exit code; the worker must be gone as well."""
        code = self.p.wait(10)
        with open(self.log_path) as f:
            for pid in {int(line.split()[0]) for line in f}:
                self.test.assertTrue(idle.wait_until(lambda: not self.alive(pid)), "the worker is left")
        return code

    @staticmethod
    def alive(pid):
        try:
            with open(f"/proc/{pid}/stat") as f:
                return f.read().rsplit(")", 1)[1].split()[0] != "Z"
        except OSError:
            return False

    def post(self, path, body):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            connection.request("POST", path, json.dumps(body))
            response = connection.getresponse()
            return response.status, response.read().decode()
        finally:
            connection.close()

    def get(self, path):
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}{path}", timeout=10) as response:
            return response.read().decode()

    def chat(self, *texts, **extra):
        messages = [{"role": "user", "content": text} for text in texts]
        return self.post("/v1/chat/completions", dict(messages=messages, **extra))

    def cached(self, *texts):
        """Tokens of the conversation that were not read again."""
        status, text = self.chat(*texts)
        self.test.assertEqual(status, 200, text)
        return json.loads(text)["timings"]["cache_n"]


class TestProcesses(unittest.TestCase):
    A, B = "a " * 2100, "b " * 2100  # one token per word, and two before each message

    @classmethod
    def setUpClass(cls):
        from tokenizers import Tokenizer, models, pre_tokenizers
        words = ["?", "x", "a", "b", "go", "more"]
        cls.tokenizer = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="?"))
        cls.tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
        cls.tokenizer.add_special_tokens(["<|im_start|>", "<|im_end|>"])  # a real tokenizer has control tokens

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name
        model = os.path.join(self.dir, "model")
        os.mkdir(model)
        self.tokenizer.save(os.path.join(model, "tokenizer.json"))
        template = ("{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }} {% endfor %}"
                    "{% if add_generation_prompt %}go{% endif %}")
        for name, text in (("config.json", '{"model_type": "qwen4"}'), ("chat_template.jinja", template)):
            with open(os.path.join(model, name), "w") as f:
                f.write(text)

    def files(self, suffix):
        return glob.glob(os.path.join(self.dir, "cache", "conversations", "*" + suffix))

    def saved(self):
        """First word of every conversation on disk."""
        tokens = []
        for path in self.files(".json"):
            with open(path) as f:
                tokens.append(json.load(f)["tokens"][2])
        return sorted(tokens)

    def test_sigterm_twice_to_the_group_then_a_second_server_and_ctrl_c(self):
        server = Server(self, save_snapshot=0.2)
        self.assertEqual(server.cached(self.A), 0)
        server.signal(signal.SIGTERM)
        server.wait_until(lambda: "save_snapshot" in server.ops())
        server.signal(signal.SIGTERM)
        self.assertEqual(server.wait(), 0)
        self.assertEqual(server.ops()[-1], "eof")  # the worker ended by itself
        self.assertEqual((len(self.files(".json")), len(self.files(".kv"))), (1, 1))

        server = Server(self)
        self.assertNotIn("load_snapshot", server.ops())
        self.assertEqual(server.cached(self.A, "more"), 2102)
        server.signal(signal.SIGINT)
        self.assertEqual(server.wait(), 0)
        self.assertEqual((len(self.files(".json")), len(self.files(".kv"))), (1, 1))

        self.assertEqual(Server(self).cached(self.A, "more", "more"), 2105)

    def test_the_last_question_is_edited_after_a_restart(self):
        server = Server(self)
        self.assertEqual(server.cached(self.A, "more"), 0)
        server.signal(signal.SIGTERM)
        self.assertEqual(server.wait(), 0)
        self.assertEqual(len(self.files(".state")), 1)
        self.assertEqual(Server(self).cached(self.A, "b"), 2102)

    def test_a_stream_is_open_and_a_request_queued(self):
        server, answers = Server(self, reply=1000, next=0.02), {}

        def ask(name, **extra):
            answers[name] = server.chat(getattr(self, name), **extra)

        requests = [threading.Thread(target=ask, args=("A",), kwargs={"stream": True}),
                    threading.Thread(target=ask, args=("B",))]
        requests[0].start()
        server.wait_until(lambda: server.ops().count("next") > 2)
        requests[1].start()
        server.wait_until(lambda: "shifter_in_flight 2" in server.get("/metrics"))
        server.signal(signal.SIGTERM)
        self.assertEqual(server.wait(), 0)
        for request in requests:
            request.join(5)
        status, text = answers["A"]
        self.assertEqual(status, 200)
        self.assertIn('"unavailable_error"', text.strip().rsplit("\n", 1)[-1])
        status, text = answers["B"]
        self.assertEqual((status, json.loads(text)["error"]["type"]), (503, "unavailable_error"))
        self.assertEqual(self.saved(), [2])
        self.assertEqual(Server(self).cached(self.A, "more"), 2102)

    def test_while_the_model_loads(self):
        server = Server(self, ready=False, hello=30)
        server.wait_until(lambda: "start" in server.ops())
        started = time.monotonic()
        server.signal(signal.SIGTERM)
        self.assertEqual(server.wait(), 0)
        self.assertLess(time.monotonic() - started, 3)

    def test_sigkill_during_a_save(self):
        server = Server(self, save_snapshot=0.1)
        server.chat(self.A)
        # The answer is out a moment before the request counts as finished.
        server.wait_until(lambda: server.post("/unload", {})[0] == 200)
        server.chat(self.B)
        server.signal(signal.SIGTERM)
        server.wait_until(lambda: self.files(".kv.tmp"))
        server.signal(signal.SIGKILL)
        self.assertEqual(server.wait(), -signal.SIGKILL)
        server = Server(self)
        self.assertEqual(server.cached(self.A, "more"), 2102)
        self.assertEqual(server.cached(self.B, "more"), 0)

    def test_a_later_ctrl_c_gives_up(self):
        server = Server(self, save_snapshot=30)
        server.chat(self.A)
        server.signal(signal.SIGINT)
        server.wait_until(lambda: self.files(".kv.tmp"))
        server.signal(signal.SIGINT)  # the same Ctrl-C, delivered twice
        time.sleep(1.1)
        self.assertIsNone(server.p.poll())
        server.signal(signal.SIGINT)
        self.assertEqual(server.wait(), 130)
        self.assertEqual(self.files(".json"), [])

    def test_the_reader_of_stderr_is_gone(self):
        server = Server(self, stderr=subprocess.PIPE)
        server.chat(self.A)
        server.p.stderr.close()
        server.signal(signal.SIGINT)
        self.assertEqual(server.wait(), 0)
        self.assertEqual(self.saved(), [2])

    def test_unload_mode_dies_of_the_signal(self):
        server = Server(self, mode="unload")
        server.chat(self.A)
        server.signal(signal.SIGTERM)
        self.assertEqual(server.wait(), -signal.SIGTERM)
        self.assertEqual(self.files(""), [])


if __name__ == "__main__":
    unittest.main()
