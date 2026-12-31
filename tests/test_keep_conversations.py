#!/usr/bin/env python3
"""Conversations kept in files while the model is unloaded (--keep-conversations).

The fake worker of test_idle_unload also gets a KV cache here: one token per position, stale beyond the
end of the sequence. A state-only restore is refused when the KV below it holds other tokens."""

import itertools
import json
import os
import random
import stat
import sys
import tempfile
import time
import types
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for path in (ROOT, os.path.join(ROOT, "tests")):
    if path not in sys.path:
        sys.path.insert(0, path)

import shifter_serve.engine as serve_engine  # noqa: E402
import shifter_serve.generation as serve_generation  # noqa: E402
import test_idle_unload as idle  # noqa: E402

MIN_TOKENS = 8
POS_BYTES = 1 << 20  # 1 MiB per token


class KvWorker(idle.FakeWorker):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        hello = json.loads(self.out[0])
        self.out[0] = json.dumps(dict(hello, kv_pos_bytes=POS_BYTES)) + "\n"
        self.kv, self.foreign, self.dies_in_save = [], [], False

    def handle(self, req):
        op, slot, start = req["op"], req.get("slot"), len(self.seq)
        if op == "snapshot":
            self.snaps[slot] = (list(self.seq), self.kv[:start] if req["kv"] else None)
        elif op == "restore":
            seq, kv = self.snaps.get(slot, (None, None))
            if seq is None:
                return {"ok": False}
            if kv is not None:
                self.kv[:len(kv)] = kv
            elif self.kv[:len(seq)] != seq:
                self.foreign.append(slot)
                return {"ok": False}
            self.seq = list(seq)
        elif op == "free_snapshot":
            self.snaps.pop(slot, None)
        elif op == "trim_kv":
            return {"ok": True, "committed": req["keep"]}
        elif op == "save_snapshot":
            with open(req["path"] + ".tmp", "w") as f:
                json.dump(self.snaps[slot], f)
            if self.dies_in_save:
                raise BrokenPipeError
            os.replace(req["path"] + ".tmp", req["path"])
        else:
            reply = super().handle(req)
            if op == "reset":
                self.kv = []
            self.kv[start:len(self.seq)] = self.seq[start:]
            return reply
        return {"ok": True, "pos": len(self.seq)}


def refuse():
    return {"ok": False}


def die():
    raise BrokenPipeError


def on_the_second(hook):
    """A hook for the second call of an op: a conversation is saved and loaded as its .kv, then its .state."""
    calls = itertools.count(1)
    return lambda: hook() if next(calls) == 2 else None


def convo(tag, n=20):
    return [tag * 1000 + i for i in range(n)]


QUESTION = 70  # where the last question of CHAT starts
CHAT = convo(1, 90)


def edited(tag):
    """CHAT with another last question."""
    return CHAT[:QUESTION] + [tag] * 15


def open_files(engine):
    return [part["file"] for rec in engine.kept for part in (rec, rec["edit"]) if part and part["file"]]


class KeepTestCase(idle.UnloadTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cache = tmp.name
        self.saves = os.path.join(tmp.name, "conversations")
        self.patch(serve_engine, "SESSION_MIN_TOKENS", MIN_TOKENS)

    def make_engine(self, *workers, **kwargs):
        kwargs.setdefault("cache_dir", self.cache)
        engine = super().make_engine(*workers, **kwargs)
        self.addCleanup(self.close_files, engine)
        return engine

    @staticmethod
    def close_files(engine):
        for file in open_files(engine):
            file.close()

    def ask(self, engine, prompt, question=None):
        """Answer `prompt` (two reply tokens) and return the cache label. Its last question starts at `question`."""
        engine.prepare(prompt, split=len(prompt) - 1, preuser_split=question)
        self.assert_holds(engine, prompt)
        list(engine.generate(5, {}))
        engine.last_used = time.monotonic()  # as Model.run() does
        return engine.last_cache

    def assert_holds(self, engine, prompt):
        self.assertEqual((engine.p.seq, engine.p.kv[:len(prompt)], engine.p.foreign), (prompt, prompt, []))
        self.assertEqual(engine.tokens, prompt)

    @staticmethod
    def start_candidate(engine):
        """Leave the engine as background compaction does when it pauses: another sequence is live."""
        engine.call(op="snapshot", slot=serve_engine.FG_SAVE_SLOT, kv=True)
        engine.fg_saved_tokens = list(engine.tokens)
        engine.call(op="reset")
        engine.call(op="feed", ids=convo(9))
        engine.live_owner = "candidate"

    def open_saves(self):
        """Files of the conversations directory that this process holds open."""
        links = []
        for fd in os.listdir("/proc/self/fd"):
            try:
                links.append(os.readlink(f"/proc/self/fd/{fd}"))
            except OSError:
                pass
        return sum(link.startswith(self.saves) for link in links)

    def assert_nothing_left(self, engine):
        self.assertEqual(os.listdir(self.saves) if os.path.exists(self.saves) else [], [])
        self.assertEqual(self.open_saves(), len(open_files(engine)))

    def kept(self, engine):
        return [r["tokens"] for r in engine.kept]


class TestSave(KeepTestCase):
    def test_live_and_parked_come_back_without_their_last_reply(self):
        fresh = KvWorker()
        engine = self.make_engine(KvWorker(), fresh, session_slots=2)
        a, b, c = convo(1), convo(2), convo(3)
        for prompt in (a, b, c):
            self.ask(engine, prompt)
        self.assertTrue(engine.unload())
        # The live one first, then the parked ones, most recently used first; each at its checkpoint.
        self.assertEqual(self.kept(engine), [c[:-1], b[:-1], a[:-1]])
        for prompt in (a, c, b):
            # The client renders the reply differently (8, 8 instead of 1, 1).
            self.assertEqual(self.ask(engine, prompt + [8, 8, 9]), "file@19")
        self.assertEqual(self.kept(engine), [])
        self.assertEqual(self.spawns(), 2)

    def test_without_a_usable_checkpoint_it_is_taken_where_it_stands(self):
        for checkpoint in (None, 3):
            with self.subTest(checkpoint=checkpoint):
                engine = self.make_engine(KvWorker())
                prompt = convo(1)
                engine.prepare(prompt, split=checkpoint)
                if checkpoint is None:
                    engine.active = {}
                list(engine.generate(5, {}))
                self.assertTrue(engine.unload())
                self.assertEqual(self.kept(engine), [prompt + [1, 1]])

    def test_a_background_candidate_is_not_what_is_saved(self):
        engine = self.make_engine(KvWorker())
        a = convo(1)
        self.ask(engine, a)
        self.start_candidate(engine)
        self.assertTrue(engine.unload())
        self.assertEqual(self.kept(engine), [a[:-1]])

    def assert_not_saved(self, prompt, change):
        engine = self.make_engine(KvWorker(), KvWorker())
        engine.prepare(prompt, split=len(prompt) - 1)
        change(engine)
        self.assertTrue(engine.unload())
        self.assertEqual((engine.kept, self.open_saves(), self.spawns()), ([], 0, 1))
        self.assertEqual(sys.stderr.getvalue().count("not saved"), 1)
        self.available_mib = 1e6
        engine.prepare(prompt + [9])
        self.assertEqual(engine.last_cache, "miss")

    def test_what_is_not_saved_does_not_stop_the_unload(self):
        cases = {
            "short": (convo(1, MIN_TOKENS - 1), {}),
            "image": (convo(1)[:-3] + [(5, "sha"), 6, 7], {}),
            "snapshot": (convo(1), {"snapshot": refuse}),
            "gpu memory": (convo(1), {"snapshot": lambda: {"error": "out of GPU memory"}}),
            "save": (convo(1), {"save_snapshot": refuse}),
        }
        for name, (prompt, on) in cases.items():
            with self.subTest(name):
                self.assert_not_saved(prompt, lambda engine: engine.p.on.update(on))

    def test_too_little_memory(self):
        def change(engine):  # the KV copy takes 19 MiB; the worker holds 1000
            self.available_mib = 1000 + 19 + serve_engine.SESSION_MIN_FREE_MIB - 1

        self.assert_not_saved(convo(1), change)

    def test_too_little_disk_space(self):
        self.patch(serve_engine.shutil, "disk_usage", lambda path: types.SimpleNamespace(free=(2 * 19 + serve_engine.KEPT_MIN_DISK_MIB - 1) << 20))
        self.assert_not_saved(convo(1), lambda engine: None)

    def test_a_directory_that_cannot_be_made(self):
        with open(self.saves, "w"):
            pass
        self.assert_not_saved(convo(1), lambda engine: None)

    def test_just_enough_memory_and_disk(self):
        engine = self.make_engine(KvWorker())
        self.ask(engine, convo(1))
        self.available_mib = 1000 + 19 + serve_engine.SESSION_MIN_FREE_MIB
        self.patch(serve_engine.shutil, "disk_usage", lambda path: types.SimpleNamespace(free=(2 * 19 + serve_engine.KEPT_MIN_DISK_MIB) << 20))
        self.assertTrue(engine.unload())
        self.assertEqual(len(engine.kept), 1)

    def test_one_that_is_not_saved_does_not_keep_the_others_from_it(self):
        engine = self.make_engine(KvWorker(), session_slots=2)
        a, b = convo(1), convo(2)
        self.ask(engine, a)
        self.ask(engine, b)
        outcomes = [{"ok": False}, None]
        engine.p.on["save_snapshot"] = lambda: outcomes.pop(0)
        self.assertTrue(engine.unload())
        self.assertEqual(self.kept(engine), [a[:-1]])

    def test_a_parked_copy_that_does_not_restore(self):
        engine = self.make_engine(KvWorker(), session_slots=1)
        a, b = convo(1), convo(2)
        self.ask(engine, a)
        self.ask(engine, b)
        del engine.p.snaps[engine._session_pair(0)[1]]
        self.assertTrue(engine.unload())
        self.assertEqual(self.kept(engine), [b[:-1]])

    def test_a_refused_parked_copy_stays_when_the_unload_stops(self):
        engine = self.make_engine(KvWorker(), session_slots=2)
        a, b = convo(1), convo(2)
        self.ask(engine, a)
        self.ask(engine, b)

        def disk_usage(path):
            engine.fg_waiting = 1
            return types.SimpleNamespace(free=0)

        self.patch(serve_engine.shutil, "disk_usage", disk_usage)
        self.patch(engine, "_save_live", lambda last_used: None)
        self.assertFalse(engine.unload())
        engine.fg_waiting = 0
        self.assertEqual(self.ask(engine, b + [1, 1, 9]), "live@19")
        self.assertEqual(self.ask(engine, a + [8, 8, 9]), "session@19")

    def test_the_live_kv_does_not_grow_into_memory_that_is_not_there(self):
        self.patch(serve_engine, "KV_SLAB_POSITIONS", 20)
        for missing, saved in ((1, 1), (0, 2)):
            with self.subTest(missing=missing):
                engine = self.make_engine(KvWorker(), session_slots=1)
                self.ask(engine, convo(1, 100))
                self.ask(engine, convo(2))
                # The live KV grows from 20 to 102 positions, and up to a slab more, for the parked conversation.
                self.available_mib = 1000 + 102 + serve_engine.SESSION_MIN_FREE_MIB - missing
                self.assertTrue(engine.unload())
                self.assertEqual(len(engine.kept), saved)

    def test_off_and_no_cache_dir_write_nothing(self):
        for kwargs in ({"keep_conversations": "off"}, {"cache_dir": ""}):
            with self.subTest(**kwargs):
                worker = KvWorker()
                engine = self.make_engine(worker, KvWorker(), session_slots=1, **kwargs)
                self.ask(engine, convo(1))
                self.ask(engine, convo(2))
                before = list(worker.ops)
                self.assertTrue(engine.unload())
                self.assertEqual(worker.ops, before)
                self.assertEqual(os.listdir(self.cache), [])
                self.assertEqual(self.ask(engine, convo(2) + [9]), "miss")

    def test_the_memory_measurement_starts_after_the_saves(self):
        # Another program takes 500 MiB during the save: loading still needs 1000.
        def program_starts():
            self.available_mib -= 500

        engine = self.make_engine(KvWorker(mib=1000, on={"save_snapshot": program_starts}))
        self.ask(engine, convo(1))
        self.assertTrue(engine.unload())
        self.assertEqual(engine.unloaded_mib, 1000)


class TestInterrupted(KeepTestCase):
    def test_a_request_stops_the_unload_between_two_conversations(self):
        a, b, c = convo(1), convo(2), convo(3)

        def waiting(engine):
            engine.fg_waiting = 1

        def marked(engine):
            engine.last_used = time.monotonic()

        for arrive, during, order in itertools.product((waiting, marked), (1, 2, 3), ((b, a, c), (c, b, a))):
            with self.subTest(arrive.__name__, during=during, first=order[0][0]):
                worker = KvWorker()
                engine = self.make_engine(worker, session_slots=2)
                for prompt in (a, b, c):
                    self.ask(engine, prompt)
                self.start_candidate(engine)

                def save():
                    if worker.ops.count("save_snapshot") == during:
                        arrive(engine)

                worker.on["save_snapshot"] = save
                self.assertFalse(engine.unload())
                engine.fg_waiting = 0
                self.assertTrue(engine.loaded)
                self.assertFalse(worker.eof)
                self.assertEqual(self.kept(engine), [c[:-1], b[:-1], a[:-1]][:during])
                self.assertEqual(len(engine.sessions), 3 - during)
                self.assertEqual((engine.live_owner, engine.prompt_snapshot), ("active", None))
                self.assertEqual(worker.seq, engine.tokens)
                self.assertNotIn(engine._action_slot(), worker.snaps)
                for prompt in order:
                    self.assertRegex(self.ask(engine, prompt + [1, 1, 9]), r"^(file|live|session)@")

    def test_the_next_unload_does_not_write_the_same_again(self):
        worker = KvWorker()
        engine = self.make_engine(worker, session_slots=1)
        self.ask(engine, convo(1))

        def arrive():
            engine.fg_waiting = 1

        worker.on["save_snapshot"] = arrive
        self.assertFalse(engine.unload())
        engine.fg_waiting = 0
        self.assertTrue(engine.unload())
        self.assertEqual(worker.ops.count("save_snapshot"), 1)
        self.assertEqual(len(engine.kept), 1)


class TestWorkerDies(KeepTestCase):
    def test_at_any_step_it_is_not_started_again(self):
        for step in itertools.count(1):
            with self.subTest(step=step):
                worker = KvWorker()
                engine = self.make_engine(worker, KvWorker(), session_slots=1)
                self.ask(engine, convo(1))
                self.ask(engine, convo(2))
                self.start_candidate(engine)
                last_step = len(worker.ops) + step
                handle = worker.handle
                worker.handle = lambda req: die() if len(worker.ops) == last_step else handle(req)
                self.assertTrue(engine.unload())
                self.assertEqual((engine.p, self.spawns()), (None, 1))
                self.assert_nothing_left(engine)
                for prompt in (convo(1), convo(2)):
                    label = "file@19" if prompt[:-1] in self.kept(engine) else "miss"
                    self.assertEqual(self.ask(engine, prompt + [9]), label)
            if len(worker.ops) < last_step:
                break
        self.assertGreater(step, 10)

    def test_in_the_middle_of_a_file(self):
        worker = KvWorker()
        engine = self.make_engine(worker, KvWorker(), session_slots=1)
        a, b = convo(1), convo(2)
        self.ask(engine, a)
        self.ask(engine, b)

        def die_in_the_second():
            worker.dies_in_save = worker.ops.count("save_snapshot") == 2
            engine.fg_waiting = int(worker.dies_in_save)  # a request does not stop this unload any more

        worker.on["save_snapshot"] = die_in_the_second
        self.assertTrue(engine.unload())
        engine.fg_waiting = 0
        self.assertEqual((self.kept(engine), self.spawns()), ([b[:-1]], 1))
        self.assert_nothing_left(engine)
        self.assertEqual(self.ask(engine, b + [9]), "file@19")

    def test_after_a_finished_save(self):
        engine = self.make_engine(KvWorker(), KvWorker())
        self.ask(engine, convo(1))
        engine.p.on["free_snapshot"] = die
        self.assertTrue(engine.unload())
        self.assertEqual(self.ask(engine, convo(1) + [9]), "file@19")

    def test_the_stall_watchdog_kills_it_during_a_save(self):
        self.patch(serve_engine.time, "sleep", lambda s: idle.REAL_SLEEP(0.005))
        killed = idle.threading.Event()
        worker = KvWorker(on={"save_snapshot": lambda: killed.wait(5) and die()})
        worker.kill = killed.set
        engine = self.make_engine(worker, KvWorker(), stall_timeout=0.05)
        self.ask(engine, convo(1))
        self.assertTrue(engine.unload())
        self.assertTrue(killed.is_set())
        self.assertEqual((engine.p, engine.kept, self.spawns()), (None, [], 1))


class TestFiles(KeepTestCase):
    def test_they_have_no_name_and_the_directory_is_private(self):
        names = []
        engine = self.make_engine(KvWorker(), session_slots=1)
        self.ask(engine, convo(1))
        self.ask(engine, convo(2))
        handle = engine.p.handle

        def spy(req):
            if req["op"] == "save_snapshot":
                names.append(req["path"])
            return handle(req)

        engine.p.handle = spy
        self.assertTrue(engine.unload())
        self.assertEqual({os.path.dirname(n) for n in names}, {self.saves})
        self.assertEqual(len(set(names)), 2)
        self.assertEqual(stat.S_IMODE(os.stat(self.saves).st_mode), 0o700)
        self.assert_nothing_left(engine)
        self.assertEqual(self.open_saves(), 2)
        for rec in engine.kept:
            self.assertFalse(os.get_inheritable(rec["file"].fileno()))

    def test_leftovers_of_a_killed_server_are_removed_at_start(self):
        os.mkdir(self.saves)
        now = time.time()
        saves = ["%032x.kv" % i for i in range(3)]
        for name, age in ((saves[0], 700), (saves[1] + ".tmp", 700), (saves[2] + ".tmp", 500), ("mine.kv", 700)):
            with open(os.path.join(self.saves, name), "w"):
                pass
            os.utime(os.path.join(self.saves, name), (now - age, now - age))
        self.make_engine(KvWorker(), keep_conversations="off")
        self.assertEqual(set(os.listdir(self.saves)), {saves[2] + ".tmp", "mine.kv"})


class TestRecords(KeepTestCase):
    def test_at_most_four_and_the_least_recently_used_goes_first(self):
        workers = [KvWorker() for _ in range(3)]
        engine = self.make_engine(*workers, session_slots=5)
        convos = [convo(tag) for tag in range(1, 8)]
        for prompt in convos[:6]:
            self.ask(engine, prompt)
        self.assertTrue(engine.unload())
        self.assertEqual(self.kept(engine), [p[:-1] for p in (convos[5], convos[4], convos[3], convos[2])])
        self.assertEqual(workers[0].ops.count("save_snapshot"), 4)  # none is written only to be dropped
        self.ask(engine, convos[6])
        self.assertTrue(engine.unload())
        self.assertEqual(self.kept(engine), [p[:-1] for p in (convos[5], convos[4], convos[3], convos[6])])
        self.assert_nothing_left(engine)

    def test_a_longer_version_replaces_its_prefix(self):
        engine = self.make_engine(KvWorker(), KvWorker())
        a = convo(1)
        self.ask(engine, a)

        def arrive():
            engine.fg_waiting = 1

        engine.p.on["save_snapshot"] = arrive
        self.assertFalse(engine.unload())
        engine.fg_waiting = 0
        engine.p.on.clear()
        longer = a + [1, 1, 9, 9]
        self.assertEqual(self.ask(engine, longer), "live@19")
        self.assertEqual(self.kept(engine), [a[:-1]])
        self.assertTrue(engine.unload())
        self.assertEqual(self.kept(engine), [longer[:-1]])
        self.assert_nothing_left(engine)


class TestLoad(KeepTestCase):
    def unloaded(self, *workers, **kwargs):
        """An engine that was unloaded with convo(1) live."""
        engine = self.make_engine(KvWorker(), *workers, **kwargs)
        self.ask(engine, convo(1))
        self.assertTrue(engine.unload())
        return engine

    def test_only_a_strict_prefix_matches(self):
        engine = self.unloaded(KvWorker())
        self.assertEqual(self.ask(engine, convo(1)[:-1]), "miss")
        self.assertEqual(len(engine.kept), 1)
        edited = convo(1, 10) + [7] * 15
        self.assertEqual(self.ask(engine, edited), "miss")

    def test_a_longer_system_prompt_on_the_gpu_wins(self):
        engine = self.unloaded(KvWorker())
        engine.call(op="reset")
        engine.call(op="feed", ids=convo(1) + [8])
        engine.call(op="snapshot", slot=0, kv=True)
        engine.pinned = {0: {"tokens": convo(1) + [8], "key": "k", "last_used": 0.0}}
        self.assertEqual(self.ask(engine, convo(1) + [8, 9]), "pinned@21")
        self.assertEqual(len(engine.kept), 1)

    def test_a_failed_reload_keeps_the_record(self):
        engine = self.unloaded(OSError("cannot exec"), KvWorker())
        prompt = convo(1) + [9]
        with self.assertRaises(serve_engine.WorkerFailure):
            engine.prepare(prompt)
        self.available_mib = 999
        engine.unloaded_mib = 1000
        with self.assertRaises(serve_engine.NotEnoughMemory):
            engine.prepare(prompt)
        self.available_mib = 1e6
        self.assertEqual(self.ask(engine, prompt), "file@19")
        self.assertEqual(self.open_saves(), 0)
        self.assertEqual(engine.p.snaps.keys() & {engine._action_slot()}, set())

    def test_a_file_that_does_not_load_is_not_tried_again(self):
        failures = {
            "load": {"load_snapshot": refuse},
            "restore": {"restore": refuse},
            "gpu memory": {"load_snapshot": lambda: {"error": "out of GPU memory allocating snapshot kv"}},
        }
        for name, on in failures.items():
            with self.subTest(name):
                worker = KvWorker(on=on)
                engine = self.unloaded(worker)
                self.assertEqual(self.ask(engine, convo(1) + [9]), "miss")
                self.assertEqual((engine.kept, self.open_saves(), self.spawns()), ([], 0, 2))
                self.assertNotIn(engine._action_slot(), worker.snaps)

    def test_a_worker_that_dies_loading_it(self):
        engine = self.unloaded(KvWorker(on={"load_snapshot": die}), KvWorker())
        with self.assertRaises(serve_engine.WorkerFailure):
            engine.prepare(convo(1) + [9])
        self.assertEqual((engine.kept, self.open_saves()), ([], 0))
        self.assertEqual(self.ask(engine, convo(1) + [9]), "miss")

    def test_too_little_memory_for_the_copy_reads_the_prompt(self):
        worker = KvWorker()
        engine = self.unloaded(worker)
        self.available_mib = 1000 + serve_engine.KV_SLAB_POSITIONS  # one slab, but not the margins
        self.assertEqual(self.ask(engine, convo(1) + [9]), "miss")
        self.assertNotIn("load_snapshot", worker.ops)
        self.assertEqual(len(engine.kept), 1)

    def test_memory_for_the_copy_and_for_what_the_live_kv_lacks(self):
        self.patch(serve_engine, "KV_SLAB_POSITIONS", 1)
        margin = serve_engine.KV_GROW_MARGIN_MIB + serve_engine.SESSION_MIN_FREE_MIB
        for live, needed in ((None, 2 * 19), (convo(2), 19)):
            for missing, label in ((1, "miss"), (0, "file@19")):
                with self.subTest(needed=needed, missing=missing):
                    engine = self.unloaded(KvWorker())
                    if live:
                        self.ask(engine, live)
                    self.available_mib = 1000 + needed + margin - missing
                    self.assertEqual(self.ask(engine, convo(1) + [9]), label)

    def test_a_failed_load_over_another_live_conversation(self):
        engine = self.unloaded(KvWorker(on={"load_snapshot": refuse}))
        self.ask(engine, convo(2))
        self.assertEqual(self.ask(engine, convo(1) + [9]), "miss")

    def test_the_live_conversation_is_parked_first(self):
        engine = self.unloaded(KvWorker(), session_slots=1)
        self.ask(engine, convo(2))
        self.assertEqual(self.ask(engine, convo(1) + [9]), "file@19")
        self.assertEqual(self.ask(engine, convo(2) + [8, 8, 9]), "session@19")

    def test_it_can_be_rewound_to_what_the_file_held(self):
        engine = self.unloaded(KvWorker(), preempt=True, preempt_chunk=4)
        prompt = convo(1) + [1, 1] + [9] * 20
        with self.assertRaises(serve_engine.Preempted):
            engine.prepare(prompt, split=len(prompt) - 1, preempted=lambda: True)
        self.assertEqual(self.ask(engine, prompt), "live@19")

        engine = self.unloaded(KvWorker())
        self.assertEqual(self.ask(engine, convo(1)), "file@19")
        self.assertEqual(self.ask(engine, convo(1) + [8, 8, 9]), "snap@19")

    def test_the_loaded_kv_is_not_asked_for_again(self):
        self.patch(serve_engine, "KV_SLAB_POSITIONS", 1)
        engine = self.unloaded(KvWorker())
        engine.call(op="reset")
        engine.pinned = {0: {"tokens": convo(5), "key": "k", "last_used": 0.0}}
        # Loading needs 2 x 19 positions, the rest of the prompt 30. All 49 of it would not fit.
        self.available_mib = 1000 + 40 + serve_engine.KV_GROW_MARGIN_MIB + serve_engine.SESSION_MIN_FREE_MIB
        self.assertEqual(self.ask(engine, convo(1)[:-1] + [9] * 30), "file@19")
        self.assertIn(0, engine.pinned)

    def test_a_title_request_that_loads_the_model_does_not_lose_them(self):
        engine = self.unloaded(KvWorker(), KvWorker())
        list(engine.run_ephemeral([5, 6, 7], 3, {}))
        self.assertEqual(self.spawns(), 2)
        self.assertTrue(engine.unload())
        self.assertEqual(self.ask(engine, convo(1) + [9]), "file@19")


class TestEditPoint(KeepTestCase):
    def unloaded(self, *workers, on=None, **kwargs):
        """An engine that was unloaded with CHAT live."""
        engine = self.make_engine(KvWorker(on=on), *workers, **kwargs)
        self.ask(engine, CHAT, QUESTION)
        self.assertTrue(engine.unload())
        self.assertEqual(self.kept(engine), [CHAT[:-1]])
        return engine

    def test_the_last_question_is_edited(self):
        engine = self.unloaded(KvWorker(), KvWorker())
        self.assertEqual(self.ask(engine, edited(7), QUESTION), "file@70")
        self.assertEqual(self.ask(engine, edited(8), QUESTION), "snap@70")
        self.assertTrue(engine.unload())
        self.assertEqual(self.ask(engine, edited(9), QUESTION), "file@70")

    def test_the_first_version_is_still_there_after_an_edit(self):
        engine = self.unloaded(KvWorker(), KvWorker())
        self.assertEqual(self.ask(engine, edited(7), QUESTION), "file@70")
        self.assertTrue(engine.unload())
        self.assertEqual(self.ask(engine, CHAT + [9]), "file@89")
        self.assertEqual(self.kept(engine), [edited(7)[:-1]])

    def test_a_pin_of_nearly_the_same_length_wins(self):
        for pin, label in ((QUESTION - MIN_TOKENS, "pinned"), (QUESTION - MIN_TOKENS - 1, "file@70")):
            with self.subTest(pin=pin):
                engine = self.unloaded(KvWorker())
                engine.call(op="reset")
                engine.call(op="feed", ids=CHAT[:pin])
                engine.call(op="snapshot", slot=0, kv=True)
                engine.pinned = {0: {"tokens": CHAT[:pin], "key": "k", "last_used": 0.0}}
                self.assertTrue(self.ask(engine, edited(7)).startswith(label))

    def test_the_next_question_and_then_an_edit(self):
        for question, label in ((None, "snap@70"), (92, "snap@92")):
            with self.subTest(question=question):
                engine = self.unloaded(KvWorker())
                longer = CHAT + [8, 8, 9, 9]
                self.assertEqual(self.ask(engine, longer, question), "file@89")
                self.assertEqual(self.ask(engine, (longer[:92] if question else CHAT[:70]) + [7] * 5), label)

    def test_after_tool_rounds(self):
        engine = self.make_engine(KvWorker(), KvWorker())
        self.ask(engine, CHAT, QUESTION)
        self.ask(engine, CHAT + [1, 1] + [5] * 20, QUESTION)
        self.assertTrue(engine.unload())
        self.assertEqual(self.ask(engine, edited(7), QUESTION), "file@70")

    def test_a_preempted_prefill_goes_back_to_it(self):
        engine = self.unloaded(KvWorker(), preempt=True, preempt_chunk=4)
        with self.assertRaises(serve_engine.Preempted):
            engine.prepare(edited(7), preempted=lambda: True)
        self.assertEqual(engine.p.seq, CHAT[:QUESTION])
        self.assertEqual(self.ask(engine, edited(8)), "live@70")

    def test_the_whole_conversation_wins_over_the_edit_point_of_another(self):
        engine = self.unloaded(KvWorker(), KvWorker())
        self.ask(engine, edited(7), QUESTION)
        self.assertTrue(engine.unload())
        self.assertEqual(self.ask(engine, edited(7) + [9]), "file@84")

    def test_only_a_checkpoint_worth_it_is_saved(self):
        for name, change in (
                ("another history", lambda engine: engine.active.update({serve_engine.ACTIVE_PREU_SLOT: convo(2, 70)})),
                ("the end", lambda engine: engine.active.update({serve_engine.ACTIVE_PREU_SLOT: CHAT[:-1]})),
                ("short", lambda engine: self.patch(serve_engine, "SESSION_MIN_TOKENS", QUESTION + 1))):
            with self.subTest(name):
                engine = self.make_engine(KvWorker())
                self.ask(engine, CHAT, QUESTION)
                change(engine)
                self.assertTrue(engine.unload())
                self.assertEqual((self.kept(engine), engine.kept[0]["edit"]), ([CHAT[:-1]], None))

    def test_a_parked_conversation_has_none(self):
        engine = self.make_engine(KvWorker(), session_slots=1)
        self.ask(engine, convo(2, 90), QUESTION)
        self.ask(engine, CHAT, QUESTION)
        self.assertTrue(engine.unload())
        self.assertEqual([rec["edit"] and rec["edit"]["pos"] for rec in engine.kept], [QUESTION, None])

    def test_a_save_that_fails_keeps_the_conversation(self):
        def die_in_the_file():
            self.saving.dies_in_save = True

        for hook in (refuse, die, die_in_the_file):
            with self.subTest(hook.__name__):
                self.saving = KvWorker(on={"save_snapshot": on_the_second(hook)})
                engine = self.make_engine(self.saving, KvWorker())
                self.ask(engine, CHAT, QUESTION)
                self.assertTrue(engine.unload())
                self.assertEqual(self.saving.ops.count("save_snapshot"), 2)
                self.assertIsNone(engine.kept[0]["edit"])
                self.assert_nothing_left(engine)
                self.assertEqual(self.ask(engine, CHAT + [9]), "file@89")

    def test_a_worker_that_reports_a_failure_is_not_used_again(self):
        def fail():
            engine.fg_waiting = 1  # a request arrives, so the unload stops after this save
            return {"error": "device lost"}

        engine = self.make_engine(KvWorker(on={"save_snapshot": on_the_second(fail)}), KvWorker())
        self.ask(engine, CHAT, QUESTION)
        engine.unload()
        engine.fg_waiting = 0
        self.assertEqual(self.ask(engine, CHAT + [9]), "file@89")
        self.assertEqual(self.spawns(), 2)

    def test_a_state_that_does_not_load(self):
        out_of_memory = {"error": "out of GPU memory allocating snapshot"}
        for hook in (refuse, lambda: out_of_memory):
            for prompt, label in ((CHAT + [9], "file@89"), (edited(7), "miss")):
                with self.subTest(hook=hook(), label=label):
                    engine = self.unloaded(KvWorker(on={"load_snapshot": on_the_second(hook)}))
                    self.assertEqual(self.ask(engine, prompt), label)
                    self.assertNotIn(serve_engine.ACTIVE_PREU_SLOT, engine.active)
                    # The conversation itself did load. It stays if this was an edit, and is used up otherwise.
                    self.assertEqual([rec["edit"] for rec in engine.kept], [None] * (label == "miss"))
                    self.assertEqual(self.ask(engine, edited(8)), "miss")
                    self.close_files(engine)

    def test_a_state_that_does_not_restore(self):
        engine = self.unloaded(KvWorker(on={"restore": on_the_second(refuse)}))
        self.assertEqual(self.ask(engine, edited(7)), "miss")
        self.assertNotIn(serve_engine.ACTIVE_PREU_SLOT, engine.active)

    def test_a_worker_that_dies_loading_it(self):
        engine = self.unloaded(KvWorker(on={"load_snapshot": on_the_second(die)}), KvWorker())
        with self.assertRaises(serve_engine.WorkerFailure):
            engine.prepare(edited(7))
        self.assertEqual((engine.kept, self.open_saves()), ([], 0))
        self.assertEqual(self.ask(engine, edited(7)), "miss")


class TestDiskPin(KeepTestCase):
    def test_one_that_runs_out_of_memory_does_not_leave_its_slot_in_use(self):
        worker = KvWorker()
        engine = self.make_engine(worker)
        prefixes = [convo(tag, 300) for tag in (1, 2, 3)]
        for prefix in prefixes:
            engine.prepare(prefix + [7, 7], sys_split=300)
        self.assertEqual(len(engine.pinned), 2)

        def out_of_memory():  # the worker has given up the old content of the slot by then
            worker.snaps.pop(engine._choose_pin_slot(), None)
            return {"error": "out of GPU memory allocating snapshot kv"}

        worker.on["load_snapshot"] = out_of_memory
        engine.prepare(prefixes[0] + [8, 8])
        self.assertEqual(engine.last_cache, "miss")
        for prefix in prefixes[1:]:
            engine.prepare(prefix + [9, 9])
            self.assert_holds(engine, prefix + [9, 9])


class TestErase(KeepTestCase):
    def interrupted(self):
        """An engine holding files of conversations 1 (also live) and 2, still loaded."""
        engine = self.make_engine(KvWorker(), session_slots=1)
        self.ask(engine, convo(1))
        self.ask(engine, convo(2))

        def arrive():
            engine.fg_waiting = int(engine.p.ops.count("save_snapshot") == 2)

        engine.p.on["save_snapshot"] = arrive
        self.assertFalse(engine.unload())
        engine.fg_waiting = 0
        self.assertEqual(self.kept(engine), [convo(2)[:-1], convo(1)[:-1]])
        return engine

    def test_only_the_live_conversation_when_it_is_known(self):
        engine = self.interrupted()
        live = engine.kept[1]["file"]
        model = idle.make_model(engine, slot_save_path=self.cache)
        status, text = idle.request(model, "/slots/0?action=erase", {})
        self.assertEqual((status, json.loads(text)["n_erased"]), (200, 19))
        self.assertEqual(self.kept(engine), [convo(2)[:-1]])
        self.assertTrue(live.closed)
        self.assert_nothing_left(engine)

    def test_all_when_it_is_not(self):
        def unload(engine):
            self.assertTrue(engine.unload())

        def another_became_live(engine):
            self.ask(engine, convo(3))

        for change in (unload, another_became_live):
            with self.subTest(change.__name__):
                engine = self.interrupted()
                change(engine)
                engine.erase_slot_state()
                self.assertEqual((engine.kept, self.open_saves(), self.spawns()), ([], 0, 1))


class TestFlag(unittest.TestCase):
    parse = idle.TestFlag.parse

    def test_choices(self):
        self.assertEqual(self.parse().keep_conversations, "unload")
        self.assertEqual(self.parse("--keep-conversations", "off").keep_conversations, "off")
        with self.assertRaises(SystemExit):
            self.parse("--keep-conversations", "always")

    def test_it_reaches_the_engine(self):
        class Reached(Exception):
            pass

        with tempfile.TemporaryDirectory() as tmp:
            for name in ("config.json", "tokenizer.json", "chat_template.jinja"):
                with open(os.path.join(tmp, name), "w") as f:
                    f.write('{"model_type": "qwen4"}')
            with mock.patch("tokenizers.Tokenizer"), \
                    mock.patch.object(serve_generation, "Engine", side_effect=Reached) as engine, \
                    self.assertRaises(Reached):
                serve_generation.Model(self.parse("--model", tmp, "--keep-conversations", "off"))
        self.assertEqual(engine.call_args.kwargs["keep_conversations"], "off")


class TestRandom(KeepTestCase):
    def test_the_worker_always_holds_the_prompt(self):
        labels = set()
        for seed in range(12):
            with self.subTest(seed=seed):
                self.run_random(random.Random(seed), labels)
        self.assertLessEqual({"file", "session", "live", "snap", "miss"}, labels)

    def run_random(self, rng, labels):
        engine = self.make_engine(KvWorker(), session_slots=rng.randrange(3))
        self.popen.side_effect = lambda *args, **kwargs: KvWorker()
        convos = [convo(tag, rng.choice((4, 30, 90))) for tag in range(1, 7)]
        for _ in range(60):
            action = rng.random()
            if action < 0.6:
                i = rng.randrange(len(convos))
                question = max(0, len(convos[i]) - rng.randrange(2, 5))
                before = convos[i][:question]
                labels.add(self.ask(engine, convos[i], question).split("@")[0])
                reply = [1, 1] if rng.random() < 0.7 else [8] * 3
                convos[i] = convos[i] + reply + [9]
                if rng.random() < 0.2:
                    convos[i] = before + [7, 6, 7]
                elif rng.random() < 0.1:
                    convos[i] = convos[i][:rng.randrange(3, len(convos[i]))] + [7]
            elif action < 0.7:
                list(engine.run_ephemeral([5, 6, 7], 3, {}))
            else:
                self.random_unload(engine, rng)
            self.assertLessEqual(len(engine.kept), serve_engine.MAX_KEPT)
            self.assertEqual(self.open_saves(), len(open_files(engine)))
        self.close_files(engine)

    def random_unload(self, engine, rng):
        if engine.p is None:
            return
        worker, spawns = engine.p, self.spawns()

        def arrive():
            engine.fg_waiting = 1

        fate = rng.choice(({}, {}, {rng.choice(("save_snapshot", "snapshot", "restore")): arrive},
                           {"save_snapshot": lambda: refuse() if rng.random() < 0.5 else None},
                           {"save_snapshot": lambda: die() if rng.random() < 0.5 else None}))
        worker.on.update(fate)
        unloaded = engine.unload()
        self.assertEqual((engine.p is None, worker.foreign), (unloaded, []))
        self.assertEqual(self.spawns(), spawns)
        engine.fg_waiting = 0
        worker.on.clear()


if __name__ == "__main__":
    unittest.main()
