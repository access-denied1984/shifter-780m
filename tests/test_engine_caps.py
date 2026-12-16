import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import serve
import shifter_serve.engine as serve_engine


class TestEngineCaps(unittest.TestCase):
    def setUp(self):
        f = tempfile.NamedTemporaryFile(suffix=".gguf", delete=False)
        f.write(b"x" * 16)
        f.close()
        self.model = f.name
        self.addCleanup(os.unlink, f.name)

    def start(self, hello):
        """Build an Engine against a fake worker that answers with `hello`."""
        self.proc = mock.Mock()
        with mock.patch.object(serve_engine.subprocess, "Popen", return_value=self.proc), \
                mock.patch.object(serve_engine.Engine, "read", return_value=hello):
            return serve.Engine(self.model, 128, "build/engine")

    @staticmethod
    def hello(**extra):
        reply = {"ready": True, "vocab": 100, "capacity": 128, "mtp": True,
                 "spec_k": 3, "vision": False}
        reply.update(extra)
        return reply

    def test_stale_engine_is_refused_with_rebuild_hint(self):
        with self.assertRaises(RuntimeError) as ctx:
            self.start(self.hello())
        message = str(ctx.exception)
        self.assertIn("build/engine", message)
        self.assertIn("Rebuild with: make -j$(nproc)", message)
        self.proc.terminate.assert_called_once_with()
        self.proc.wait.assert_called_once_with(timeout=5)

    def test_engine_without_force_token_cap_is_refused(self):
        with self.assertRaises(RuntimeError):
            self.start(self.hello(caps={}))

    def test_capable_engine_starts(self):
        engine = self.start(self.hello(caps={"force_token": True}))
        self.assertEqual(engine.capacity, 128)
        self.assertEqual(engine.spec_k, 3)
        self.proc.kill.assert_not_called()


if __name__ == "__main__":
    unittest.main()
