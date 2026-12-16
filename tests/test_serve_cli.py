#!/usr/bin/env python3
"""CLI path, default, and import-side-effect checks for serve.py."""

import contextlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SERVE_SCRIPT = ROOT / "serve.py"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import serve  # noqa: E402

HELP_FLAGS = ("--model", "--engine", "--cache-dir")

# Run in a fresh interpreter so the import happens after the probes are armed.
IMPORT_PROBE = r'''
import json
import os
import socketserver
import subprocess
import sys
import threading

sys.path.insert(0, sys.argv[1])
report = {
    "popen": 0,
    "thread_starts": 0,
    "servers": 0,
    "nice_calls": [],
    "threads_before": threading.active_count(),
}
real_nice = os.nice
report["nice_before"] = real_nice(0)

def record_nice(increment):
    report["nice_calls"].append(increment)
    return real_nice(0)

os.nice = record_nice

def fake_popen(*args, **kwargs):
    report["popen"] += 1
    raise RuntimeError("serve import started a subprocess")

subprocess.Popen = fake_popen

def fake_thread_start(self):
    report["thread_starts"] += 1
    raise RuntimeError("serve import started a thread")

threading.Thread.start = fake_thread_start

def fake_server_init(self, *args, **kwargs):
    report["servers"] += 1
    raise RuntimeError("serve import constructed a server")

socketserver.TCPServer.__init__ = fake_server_init

error = None
try:
    import serve
except BaseException as exc:
    error = "%s: %s" % (type(exc).__name__, exc)

report["error"] = error
report["module_file"] = getattr(sys.modules.get("serve"), "__file__", None)
report["threads_after"] = threading.active_count()
report["nice_after"] = real_nice(0)
print(json.dumps(report))
'''


@contextlib.contextmanager
def chdir(path):
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


class TestServeHelp(unittest.TestCase):
    def run_help(self, cwd):
        return subprocess.run(
            [sys.executable, str(SERVE_SCRIPT), "--help"],
            cwd=str(cwd), capture_output=True, text=True, timeout=60,
        )

    def assert_help(self, result):
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertRegex(result.stdout, r"(?m)^usage:")
        for flag in HELP_FLAGS:
            self.assertRegex(result.stdout, r"(?m)^\s+" + re.escape(flag) + r"\b")
        self.assertNotIn("starting server on", result.stderr)

    def test_help_from_repo_root(self):
        self.assert_help(self.run_help(ROOT))

    def test_help_with_absolute_path_from_other_cwd(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assert_help(self.run_help(tmp))


class TestServeDefaults(unittest.TestCase):
    def run_main(self, argv=()):
        module = sys.modules[serve.main.__module__]
        captured = {}

        class FakeModel:
            def __init__(self, args):
                captured["args"] = args
                self.name = "fake-model"

        class FakeServer:
            def __init__(self, address, handler):
                captured["address"] = address
                self.server_address = address

            def serve_forever(self):
                captured["served"] = True

        handler_cls = getattr(module, "Handler", None)
        missing = object()
        saved_model = getattr(handler_cls, "model", missing)
        try:
            with mock.patch.object(module, "Model", FakeModel), \
                    mock.patch.object(module, "ThreadingHTTPServer", FakeServer), \
                    mock.patch.object(os, "nice", return_value=0), \
                    mock.patch.object(sys, "argv", ["serve.py", *argv]), \
                    contextlib.redirect_stderr(io.StringIO()):
                serve.main()
        finally:
            if handler_cls is not None:
                if saved_model is missing:
                    if hasattr(handler_cls, "model"):
                        delattr(handler_cls, "model")
                else:
                    handler_cls.model = saved_model
        self.assertTrue(captured.get("served"), "main() did not reach serve_forever")
        return captured

    def assert_defaults(self, captured):
        args = captured["args"]
        expected_model = ROOT / "models" / "Qwen3.6-35B-A3B-SQ4.gguf"
        expected_engine = ROOT / "build" / "engine"
        self.assertTrue(os.path.isabs(args.model))
        self.assertEqual(os.path.realpath(args.model), os.path.realpath(expected_model))
        self.assertTrue(os.path.isabs(args.engine))
        self.assertEqual(os.path.realpath(args.engine), os.path.realpath(expected_engine))
        expected_cache = os.path.join(os.path.expanduser("~"), ".cache", "shifter-780m")
        self.assertEqual(os.path.normpath(args.cache_dir), os.path.normpath(expected_cache))

    def test_defaults_from_repo_root(self):
        self.assert_defaults(self.run_main())

    def test_defaults_do_not_depend_on_cwd(self):
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
            self.assert_defaults(self.run_main())


class TestServeImport(unittest.TestCase):
    def probe_import(self, cwd):
        result = subprocess.run(
            [sys.executable, "-c", IMPORT_PROBE, str(ROOT)],
            cwd=str(cwd), capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def assert_clean_import(self, report):
        self.assertIsNone(report["error"])
        self.assertEqual(report["popen"], 0)
        self.assertEqual(report["thread_starts"], 0)
        self.assertEqual(report["servers"], 0)
        self.assertEqual(report["nice_calls"], [])
        self.assertEqual(report["threads_after"], report["threads_before"])
        self.assertEqual(report["nice_after"], report["nice_before"])
        self.assertIsNotNone(report["module_file"])
        self.assertEqual(Path(report["module_file"]).resolve(), SERVE_SCRIPT.resolve())

    def test_import_from_repo_root_has_no_side_effects(self):
        self.assert_clean_import(self.probe_import(ROOT))

    def test_import_with_absolute_path_from_other_cwd_has_no_side_effects(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assert_clean_import(self.probe_import(tmp))


if __name__ == "__main__":
    unittest.main()
