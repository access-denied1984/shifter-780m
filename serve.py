#!/usr/bin/env python3
"""OpenAI-compatible server for the shifter-780m engine.

  .venv/bin/python serve.py --model models/Qwen3.6-35B-A3B-SQ4.gguf [--port 8000]
                            [--capacity 204800] [--host 127.0.0.1]
  .venv/bin/python serve.py --model models/inkling2/Inkling-2-Mini-SHI4.gguf \
                            --draft models/inkling2/Inkling-2-Mini-DSpark.gguf

Endpoints: GET /v1/models (max_model_len gives --capacity), POST /v1/chat/completions (stream or not),
POST /v1/completions (raw prompt). The tokenizer and chat template are the
ones embedded in the checkpoint. One request runs at a time; the engine keeps
the last prompt's state, so a follow-up turn only prefills its new tokens.
"""
import argparse
import base64
import hashlib
import io
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request
import uuid
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools"))
import sqref  # noqa: E402  (GGUF + embedded resources)
from compaction import (  # noqa: E402
    CompactionConfig,
    CompactionManager,
    CompactionResult,
    DEFAULT_BG_CHUNK,
    DEFAULT_MIN_FREE_MIB,
    DEFAULT_MIN_SAVINGS,
    DEFAULT_MIN_TOOL_TOKENS,
    DEFAULT_PROTECT_TOKENS,
    DEFAULT_START_TOKENS,
    DEFAULT_TARGET_TOKENS,
)

HERE = os.path.dirname(os.path.abspath(__file__))
QWEN_EOS = (248046, 248044)     # <|im_end|>, <|endoftext|>
INKLING_EOS = (200006, 199999)  # <|content_model_end_sampling|>, <|endoftext|>
QWEN4_IMAGE_TOKEN_ID = 248056   # <|image_pad|>
DEFAULT_IMAGE_MIN_PIXELS = 65536
DEFAULT_IMAGE_MAX_TOKENS = 4096


PIN_SLOTS = 2          # full KV+state slots in GPU VRAM for reusable system+tools prefixes
MAX_DISK_PINS = 4      # max persistent prefix caches kept on disk
PIN_MIN_TOKENS = 256   # ignore tiny background prompts (e.g. title generation)
PIN_MAX_TOKENS = 32768 # cap pinned KV VRAM (~640 MiB max per slot)
ACTIVE_SYS_SLOT = PIN_SLOTS + 0
ACTIVE_QUERY_SLOT = PIN_SLOTS + 1
ACTIVE_SPLIT_SLOT = PIN_SLOTS + 2
ACTIVE_PREU_SLOT = PIN_SLOTS + 7  # state-only snapshot before the last user message
EPHEMERAL_SAVE_SLOT = PIN_SLOTS + 3
CAND_SLOT = PIN_SLOTS + 4
FG_SAVE_SLOT = PIN_SLOTS + 5
PROMPT_SAVE_SLOT = PIN_SLOTS + 6  # state-only rewind point at end-of-prompt (abort recovery)
# Fixed slots stay below the parked-conversation slots of PR #23: it takes a
# pair per conversation plus one spare pair growing up from PIN_SLOTS+8, so
# +6/+7 here can never collide for any --session-slots N.
SESSION_BASE_SLOT = PIN_SLOTS + 8  # --session-slots: (KV, split-state) slot pairs of parked conversations
SESSION_MIN_TOKENS = 2048  # shorter conversations are cheap to prefill again
SESSION_MIN_FREE_MIB = 1024  # do not park a conversation when host memory is this low
FEED_CHUNK = 4096          # max tokens per engine feed call, so long prefills stay preemptible
BG_MAX_SESSIONS = 8    # conversational sessions tracked for background compaction
DEFAULT_CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "shifter-780m")


class ClientGone(Exception):
    """The HTTP client closed the connection mid-response (session switch, reload)."""


class Preempted(Exception):
    """A newer foreground request arrived; this one is no longer wanted."""


def _http_url(host, port):
    host = host or "0.0.0.0"
    if ":" in host:
        host = f"[{host}]"
    return f"http://{host}:{port}/v1"


def _mem_available_mib():
    try:
        with open("/proc/meminfo", "r") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return None


def model_fingerprint(path):
    h = hashlib.sha256()
    if os.path.isdir(path):
        for fname in ("config.json", "quantization_config.json", "model.safetensors.index.json"):
            fp = os.path.join(path, fname)
            if os.path.isfile(fp):
                st = os.stat(fp)
                h.update(f"{fname}:{st.st_size}:".encode())
                with open(fp, "rb") as f:
                    h.update(f.read(65536))
        for fname in sorted(os.listdir(path)):
            if fname.endswith(".safetensors"):
                st = os.stat(os.path.join(path, fname))
                h.update(f"{fname}:{st.st_size};".encode())
        return h.hexdigest()[:32]
    st = os.stat(path)
    h.update(f"{st.st_size}:".encode())
    with open(path, "rb") as f:
        h.update(f.read(65536))
    return h.hexdigest()[:32]


def prefix_key(model_fp, tokens):
    h = hashlib.sha256()
    h.update(f"{model_fp}:{len(tokens)}:".encode())
    h.update(",".join(map(str, tokens)).encode())
    return h.hexdigest()[:24]


class WorkerInputError(ValueError):
    """The worker rejected this request before changing its state."""


class WorkerFailure(RuntimeError):
    """The worker died, its pipes broke, or it reported an unsafe error."""


# Worker error replies verified to reject a request before it changes any worker
# state (see src/serve.cpp); every other error retires the worker.
WORKER_INPUT_ERRORS = (
    "context capacity exceeded",
    "next before any feed",
    "next_spec before any feed",
    "unknown op ",
    "[json.exception.parse_error",
    "token table: ",
)


# Reply fields the generator reads, checked at the command boundary so a short
# reply cannot desync live bookkeeping; other ops read only optional fields.
NEEDED_REPLY_FIELDS = {"next": ("tok", "consumed"), "next_spec": ("toks", "consumed")}


def _is_worker_input_error(message):
    return any(marker in message for marker in WORKER_INPUT_ERRORS)


class Engine:
    """The C++ worker process and the token sequence its state holds."""

    def __init__(self, model, capacity, engine, cache_dir=None, draft="", engram="", mmproj="", spec_k=3, mtp_vocab=65536, eos=QWEN_EOS,
                 session_slots=0, session_max_tokens=32768, stall_timeout=0.0,
                 preempt=False, preempt_chunk=FEED_CHUNK):
        self.preempt = bool(preempt)  # --preempt: a newer foreground request stops the one in flight
        self.preempt_chunk = max(1, int(preempt_chunk))  # --preempt-chunk: tokens per feed call while preempting
        cmd = [engine, "--model", model, "--serve", "--capacity", str(capacity)]
        if draft:
            cmd += ["--draft", draft]
        if engram:
            cmd += ["--engram", engram]
        if mmproj:
            cmd += ["--mmproj", mmproj]
        if spec_k > 0:
            cmd += ["--spec-k", str(spec_k), "--mtp-vocab", str(mtp_vocab)]
        self.cmd = cmd  # a replacement worker reuses the exact original argv
        self.p = None
        self.generation = 0  # advances on every worker retirement
        self.broken_reason = None
        self.capacity = 0
        self.vocab = 0
        self.spec_k = 0
        self.vision = False
        self.eos = tuple(eos)
        self.model_fp = model_fingerprint(model)
        if draft:
            self.model_fp = hashlib.sha256((self.model_fp + ":" + model_fingerprint(draft)).encode()).hexdigest()[:32]
        if engram:
            self.model_fp = hashlib.sha256((self.model_fp + ":" + model_fingerprint(engram)).encode()).hexdigest()[:32]
        if mmproj:
            self.model_fp = hashlib.sha256((self.model_fp + ":" + model_fingerprint(mmproj)).encode()).hexdigest()[:32]
        self.cache_dir = cache_dir or ""
        self.tokens = []      # sequence the engine state has consumed
        self.active = {}      # slot -> tokens strictly along the current valid KV prefix
        self.pinned = {}      # slot -> {"tokens": [...], "key": str, "last_used": float} (GPU KV+state)
        self.disk_pins = {}   # key -> {"tokens": [...], "kv_path": str, "meta_path": str, "updated": float}
        self.last_cache = "miss"
        self.last_cached_tokens = 0
        self.last_spec = (0, 0, 0)  # (rounds, accepted, drafted)
        self._progress_ctx = None
        self.lock = threading.Lock()
        self.live_owner = "active"  # "active" | "candidate"
        self.fg_saved_tokens = None
        self.prompt_snapshot = None  # tokens at the end of the last prepared prompt (rollback point)
        self.fg_waiting = 0
        self.fg_serial = 0           # bumped per foreground request; decode/prefill loops watch it
        self._fg_wait_lock = threading.Lock()
        self.session_slots = max(0, int(session_slots))
        self.session_max_tokens = int(session_max_tokens)
        self.sessions = {}    # slot pair -> {"tokens", "split", "last_used"}: conversations parked on the GPU
        self.stall_timeout = float(stall_timeout)
        self._busy_since = None  # monotonic time of the last worker output while a reply is awaited
        self.kv_row_bytes = 512
        self.caps = {}
        self.token_table = None  # {"bytes_b64", "special"}: resent to every replacement worker
        self._spawn()
        if self.kv_row_bytes != 512:
            # A snapshot only loads into an engine with the KV format that wrote it (ENGINE_KV_Q8).
            self.model_fp = hashlib.sha256(f"{self.model_fp}:kv{self.kv_row_bytes}".encode()).hexdigest()[:32]
        if self.stall_timeout > 0:
            threading.Thread(target=self._stall_watchdog, daemon=True).start()
        if self.cache_dir:
            self._load_disk_cache()

    def _spawn(self):
        """Start the worker and consume its startup hello."""
        try:
            self.p = subprocess.Popen(self.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                      text=True, bufsize=1)
        except OSError as e:
            self.p = None
            raise WorkerFailure(f"engine failed to start: {e}") from None
        try:
            hello = self.read()
            self.capacity, self.vocab, self.spec_k, self.vision = self._parse_hello(hello, self.cmd[0])
            self.kv_row_bytes = int(hello.get("kv_row_bytes", 512))
            # Optional protocol features: a stale binary only loses what needs them.
            self.caps = dict(hello.get("caps") or {})
            if self.token_table is not None and self.caps.get("tool_grammar"):
                self._send_token_table(self._request)
        except WorkerInputError as e:
            # An error reply is never a hello; report it as the startup failure.
            self._retire_worker()
            raise WorkerFailure(f"engine failed to start: {e}") from None
        except BaseException:
            self._retire_worker()
            raise

    @staticmethod
    def _parse_hello(hello, engine="build/engine"):
        """Validate the hello fields the server consumes."""
        if not hello.get("ready"):
            raise WorkerFailure(f"engine failed to start: {hello}")
        # Any future engine protocol feature the server depends on: add a key under
        # caps in src/serve.cpp and check it here the same way.
        if not (hello.get("caps") or {}).get("force_token"):
            raise WorkerFailure(
                f"engine binary {engine} is stale: it lacks force_token support (reasoning budget). "
                f"Rebuild with: make -j$(nproc)")
        try:
            return int(hello["capacity"]), int(hello.get("vocab", 0)), int(hello.get("spec_k", 0)), bool(hello.get("vision", False))
        except (KeyError, TypeError, ValueError) as e:
            raise WorkerFailure(f"engine sent an invalid hello {hello!r}: {e}") from None

    def _retire_worker(self):
        """Terminate and reap the worker, then close its pipes."""
        p = self.p
        self.p = None
        self._busy_since = None
        if p is None:
            return
        try:
            p.terminate()
            p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            try:
                p.kill()
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                sys.stderr.write("engine: worker survived kill; not reaped\n")
            except OSError:
                pass
        except OSError:
            pass
        for pipe in (p.stdin, p.stdout):
            try:
                pipe.close()
            except (OSError, ValueError):
                pass

    def _recover(self, reason):
        """Retire the failed worker, start a replacement and drop state it owned.

        Callers hold Engine.lock; the generation advances even if the restart
        fails, and the failed request is not replayed.
        """
        self.generation += 1
        self.tokens = []
        self.active = {}
        self.pinned = {}  # GPU snapshot slots died with the worker process
        self.sessions = {}
        self.live_owner = "active"
        self.fg_saved_tokens = None
        self.prompt_snapshot = None
        self._retire_worker()
        self.broken_reason = str(reason)
        sys.stderr.write(f"engine: retired worker ({reason})\n")
        try:
            self._spawn()
        except WorkerFailure as e:
            self.broken_reason = f"{reason}; restart failed: {e}"
            sys.stderr.write(f"engine: restart failed ({e}); next request retries\n")
        else:
            self.broken_reason = None
            sys.stderr.write(f"engine: restarted worker (generation {self.generation})\n")

    def _request(self, **req):
        """Send one request and read its reply; no recovery, so restart can reuse it."""
        p = self.p
        if p is None:
            raise WorkerFailure(self.broken_reason or "engine process is not running")
        self._busy_since = time.monotonic()
        try:
            p.stdin.write(json.dumps(req) + "\n")
            p.stdin.flush()
        except (OSError, ValueError) as e:
            raise WorkerFailure(f"engine write failed: {e}") from None
        return self.read()

    def set_token_table(self, table, special):
        """Give the worker (and every replacement) the token bytes its tool-call grammar matches."""
        self.token_table = {"bytes_b64": [base64.b64encode(b).decode() for b in table], "special": list(special)}
        if self.caps.get("tool_grammar"):
            self._send_token_table(self.call)

    def _send_token_table(self, send):
        """A worker that refuses the table goes on without the tool-call grammar."""
        try:
            send(op="token_table", **self.token_table)
        except WorkerInputError as e:
            self.caps["tool_grammar"] = False
            sys.stderr.write(f"engine: token table refused ({e}); tool calls are not constrained\n")

    def grammar_ok(self):
        return bool(self.caps.get("tool_grammar")) and self.token_table is not None

    def call(self, **req):
        if self.p is None:
            self._recover("engine process is not running")
            if self.p is None:
                raise WorkerFailure(self.broken_reason or "engine process is not running")
        try:
            msg = self._request(**req)
            missing = [f for f in NEEDED_REPLY_FIELDS.get(req.get("op"), ()) if f not in msg]
            if missing:
                raise WorkerFailure(
                    f"engine reply to {req.get('op')} is missing {', '.join(missing)}: {msg}")
            return msg
        except WorkerInputError:
            # A rejection can follow a reset, restore or earlier feed chunk that
            # the server never recorded, so live bookkeeping is dropped and the
            # next request resets and refeeds instead of reusing a stale prefix.
            self.tokens = []
            self.active = {}
            self.live_owner = "active"
            self.fg_saved_tokens = None
            raise
        except WorkerFailure as e:
            self._recover(e)
            raise

    def begin_fg_wait(self):
        with self._fg_wait_lock:
            self.fg_waiting += 1
            self.fg_serial += 1
            return self.fg_serial

    def end_fg_wait(self):
        with self._fg_wait_lock:
            self.fg_waiting = max(0, self.fg_waiting - 1)

    def ensure_active_live(self):
        """Restore foreground KV+state if the engine currently holds a background candidate."""
        if self.live_owner != "candidate":
            return
        if self.fg_saved_tokens is not None:
            res = self.call(op="restore", slot=FG_SAVE_SLOT)
            if res.get("ok"):
                # The restore puts back the fg conversation's KV over [0, len(tokens)),
                # so the state-only `active` snapshots taken along it are valid again:
                # keep them instead of forcing a fresh prefill after every bg candidate.
                self.tokens = list(self.fg_saved_tokens)
                self.live_owner = "active"
                return
        self.call(op="reset")
        self.tokens = []
        self.active = {}
        self.prompt_snapshot = None  # the end-of-prompt rewind point died with the state
        self.live_owner = "active"

    def _start_progress(self, prompt_tokens, cached_tokens, cache_label, progress_cb=None):
        """Initialize per-prefill progress state across one or more `feed` calls."""
        now = time.monotonic()
        self._progress_ctx = {
            "base": 0,
            "total": max(0, prompt_tokens - cached_tokens),
            "prompt_tokens": prompt_tokens,
            "cached_tokens": cached_tokens,
            "cache": cache_label,
            "t0": now,
            "max_done": 0,
            "emitted": False,
            "last_stderr": now - 1.0,
            "cb": progress_cb,
        }

    def _emit_progress_info(self, done, total, elapsed, force_stderr=False):
        ctx = self._progress_ctx
        if total > 0:
            done = min(max(0, done), total)
            pct = 100.0 * done / total
        else:
            done = 0
            pct = 100.0
        if ctx is not None:
            done = max(ctx["max_done"], done)
            ctx["max_done"] = done
            if total > 0:
                pct = 100.0 * done / total
        tok_s = (done / elapsed) if elapsed > 0.0 else 0.0
        eta = ((total - done) / tok_s) if (tok_s > 0.0 and total > done) else 0.0
        now = time.monotonic()
        if ctx is None or force_stderr or (now - ctx["last_stderr"]) >= 0.95:
            sys.stderr.write(
                f"prefill: {done}/{total} tokens ({pct:.0f}%, {tok_s:.0f} tok/s, {elapsed:.1f}s, ETA {eta:.1f}s)\n"
            )
            sys.stderr.flush()
            if ctx is not None:
                ctx["last_stderr"] = now
        if ctx is not None:
            ctx["emitted"] = True
            cb = ctx.get("cb")
            if cb is not None:
                try:
                    cb({
                        "done": done,
                        "total": total,
                        "prompt_tokens": ctx["prompt_tokens"],
                        "cached_tokens": ctx["cached_tokens"],
                        "cache": ctx["cache"],
                        "percent": round(pct, 1),
                        "tok_s": round(tok_s, 1),
                        "elapsed_s": round(elapsed, 2),
                        "eta_s": round(eta, 2),
                    })
                except (OSError, ClientGone):
                    # Client closed the HTTP stream early; disable further SSE writes
                    # while continuing to drain engine stdout until `feed` finishes.
                    ctx["cb"] = None

    def _finish_progress(self, completed=True):
        ctx = self._progress_ctx
        if (ctx is not None and completed and ctx["emitted"]
                and ctx["total"] > 0 and ctx["max_done"] < ctx["total"]):
            elapsed = max(1e-3, time.monotonic() - ctx["t0"])
            self._emit_progress_info(ctx["total"], ctx["total"], elapsed, force_stderr=True)
        self._progress_ctx = None

    def _on_progress(self, msg):
        ctx = self._progress_ctx
        done = int(msg.get("done", 0))
        total = int(msg.get("total", 0))
        if ctx is not None:
            done += ctx["base"]
            total = ctx["total"]
            elapsed = max(1e-3, time.monotonic() - ctx["t0"])
        else:
            elapsed = max(1e-3, float(msg.get("seconds", 0.0)))
        self._emit_progress_info(done, total, elapsed)

    def read(self):
        p = self.p
        if p is None:
            raise WorkerFailure(self.broken_reason or "engine process is not running")
        while True:
            try:
                line = p.stdout.readline()
            except (OSError, ValueError) as e:
                raise WorkerFailure(f"engine read failed: {e}") from None
            if not line:
                raise WorkerFailure("engine exited")
            if self._busy_since is not None:
                self._busy_since = time.monotonic()
            try:
                msg = json.loads(line)
            except ValueError:
                raise WorkerFailure(f"engine sent malformed output: {line[:200]!r}") from None
            if not isinstance(msg, dict):
                raise WorkerFailure(f"engine sent unexpected output: {line[:200]!r}")
            if msg.get("progress"):
                self._on_progress(msg)
                continue
            self._busy_since = None  # any reply, an error included, ends the wait
            if "error" in msg:
                err = str(msg["error"])
                if _is_worker_input_error(err):
                    raise WorkerInputError(err)
                raise WorkerFailure(err)
            return msg

    def _stall_watchdog(self):
        """Kill a worker that stops answering (a GPU hang that never reports device loss).

        Every reply and every prefill progress line (sent at least every 0.5 s while feeding)
        resets the clock; the blocked read then sees EOF and the normal recovery restarts it."""
        while True:
            time.sleep(5)
            t, p = self._busy_since, self.p
            if t is None or p is None or time.monotonic() - t <= self.stall_timeout:
                continue
            sys.stderr.write(f"engine: no reply for {self.stall_timeout:.0f} s, killing the worker\n")
            self._busy_since = None
            try:
                p.kill()
            except OSError:
                pass

    def _choose_pin_slot(self):
        for slot in range(PIN_SLOTS):
            if slot not in self.pinned:
                return slot
        return min(self.pinned, key=lambda s: self.pinned[s]["last_used"])

    def _write_meta(self, meta_path, tokens, updated):
        tmp = meta_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"version": 1, "model_fp": self.model_fp, "pos": len(tokens),
                       "tokens": tokens, "updated": updated}, f)
        os.replace(tmp, meta_path)

    def _prune_disk_cache(self):
        if len(self.disk_pins) <= MAX_DISK_PINS:
            return
        pinned_keys = {rec.get("key") for rec in self.pinned.values()}
        order = sorted(self.disk_pins.items(), key=lambda kv: kv[1]["updated"])
        for key, rec in order:
            if len(self.disk_pins) <= MAX_DISK_PINS:
                break
            if key in pinned_keys:
                continue
            for p in (rec["kv_path"], rec["meta_path"]):
                try:
                    os.remove(p)
                except OSError:
                    pass
            del self.disk_pins[key]

    def _save_pin_to_disk(self, slot, tokens, key):
        if not self.cache_dir or not all(isinstance(t, int) for t in tokens):
            return
        try:
            os.makedirs(self.cache_dir, exist_ok=True)
            kv_path = os.path.join(self.cache_dir, f"{key}.kv")
            meta_path = os.path.join(self.cache_dir, f"{key}.json")
            t0 = time.time()
            res = self.call(op="save_snapshot", slot=slot, path=kv_path)
            if not res.get("ok"):
                return
            now = time.time()
            self._write_meta(meta_path, tokens, now)
            self.disk_pins[key] = {"tokens": list(tokens), "kv_path": kv_path,
                                   "meta_path": meta_path, "updated": now}
            self._prune_disk_cache()
            mib = os.path.getsize(kv_path) / (1024 * 1024)
            sys.stderr.write(f"cache: saved pinned@{len(tokens)} to {kv_path} ({mib:.1f} MiB, {now - t0:.2f} s)\n")
        except OSError as e:
            sys.stderr.write(f"cache: save warning: {e}\n")

    def _touch_disk_pin(self, key):
        rec = self.disk_pins.get(key)
        if not rec:
            return
        now = time.time()
        rec["updated"] = now
        try:
            self._write_meta(rec["meta_path"], rec["tokens"], now)
        except OSError:
            pass

    def _load_disk_cache(self):
        if not os.path.isdir(self.cache_dir):
            return
        candidates = []
        for fn in os.listdir(self.cache_dir):
            if not fn.endswith(".json"):
                continue
            key = fn[:-5]
            meta_path = os.path.join(self.cache_dir, fn)
            kv_path = os.path.join(self.cache_dir, f"{key}.kv")
            if not os.path.isfile(kv_path):
                continue
            try:
                with open(meta_path) as f:
                    meta = json.load(f)
                if (meta.get("version") != 1 or meta.get("model_fp") != self.model_fp or
                        not isinstance(meta.get("tokens"), list)):
                    continue
                toks = meta["tokens"]
                pos = len(toks)
                if not (PIN_MIN_TOKENS <= pos <= PIN_MAX_TOKENS and pos < self.capacity):
                    continue
                if prefix_key(self.model_fp, toks) != key:
                    continue
                candidates.append((float(meta.get("updated", 0.0)), key, toks, kv_path, meta_path))
            except Exception:
                continue
        candidates.sort(reverse=True)
        for updated, key, toks, kv_path, meta_path in candidates:
            self.disk_pins[key] = {"tokens": toks, "kv_path": kv_path,
                                   "meta_path": meta_path, "updated": updated}
        for _, key, toks, kv_path, _ in candidates[:PIN_SLOTS]:
            slot = self._choose_pin_slot()
            t0 = time.time()
            res = self.call(op="load_snapshot", slot=slot, path=kv_path)
            if res.get("ok"):
                self.pinned[slot] = {"tokens": list(toks), "key": key, "last_used": time.monotonic()}
                mib = os.path.getsize(kv_path) / (1024 * 1024)
                sys.stderr.write(f"cache: loaded pinned@{len(toks)} from {kv_path} ({mib:.1f} MiB, {time.time() - t0:.2f} s)\n")
            else:
                self.disk_pins.pop(key, None)

    def _session_pair(self, i):
        return SESSION_BASE_SLOT + 2 * i, SESSION_BASE_SLOT + 2 * i + 1

    def _drop_session(self, i):
        self.sessions.pop(i, None)
        for slot in self._session_pair(i):
            self.call(op="free_snapshot", slot=slot)

    def _park_live(self, prompt, keep=None):
        """Before another conversation replaces the live one, copy the live KV+state (and the state
        at its longest checkpoint, normally the end of the last prompt) into a free slot pair, so a
        client alternating between conversations does not prefill each one again on every switch.
        `keep` is the parked conversation about to be resumed: it is never evicted."""
        live = self.tokens
        n = len(live)
        if (not self.session_slots or self.live_owner != "active" or n < SESSION_MIN_TOKENS
                or n > self.session_max_tokens):
            return
        if len(prompt) > n and prompt[:n] == live:
            return  # continues the live conversation
        ckpt_slot, ckpt = max(self.active.items(), key=lambda kv: len(kv[1]), default=(None, None))
        if ckpt is not None and len(prompt) > len(ckpt) and prompt[:len(ckpt)] == ckpt:
            return  # same conversation, resumed from its own checkpoint
        free = _mem_available_mib()
        if free is not None and free < SESSION_MIN_FREE_MIB:
            sys.stderr.write(f"session: not parking {n} tokens, only {free:.0f} MiB available\n")
            return
        # session_slots + 1 pairs: one is always free, so parking never overwrites `keep`.
        i = next(k for k in range(self.session_slots + 1) if k not in self.sessions)
        kv_slot, st_slot = self._session_pair(i)
        t0 = time.time()
        self.call(op="snapshot", slot=kv_slot, kv=True)
        rec = {"tokens": list(live), "split": None, "last_used": time.monotonic()}
        if ckpt is not None and SESSION_MIN_TOKENS <= len(ckpt) < n:
            if self.call(op="restore", slot=ckpt_slot).get("ok"):
                self.call(op="snapshot", slot=st_slot, kv=False)
                rec["split"] = list(ckpt)
                self.tokens = list(ckpt)
                self.active = {s: t for s, t in self.active.items() if len(t) <= len(ckpt)}
        self.sessions[i] = rec
        sys.stderr.write(f"session: parked {n} tokens in pair {i} ({time.time() - t0:.2f} s)\n")
        while len(self.sessions) - (keep in self.sessions) > self.session_slots:
            old = min((k for k in self.sessions if k != keep), key=lambda k: self.sessions[k]["last_used"])
            self._drop_session(old)

    def _resume_session(self, i, use_split):
        """Make parked conversation i live again; return its reusable prefix length (0 on failure)."""
        rec = self.sessions[i]
        kv_slot, st_slot = self._session_pair(i)
        ok = self.call(op="restore", slot=kv_slot).get("ok")
        if ok and use_split:
            ok = self.call(op="restore", slot=st_slot).get("ok")  # state at the checkpoint, KV kept
        self._drop_session(i)
        return len(rec["split"] if use_split else rec["tokens"]) if ok else 0

    @staticmethod
    def _raw_ids(toks):
        return [t[0] if isinstance(t, tuple) else t for t in toks]

    @staticmethod
    def _slice_images(images, start, end):
        if not images:
            return []
        out = []
        for im in images:
            s0 = im["offset"]
            s1 = s0 + im["n_vis"]
            if s1 <= start or s0 >= end:
                continue
            if s0 < start or s1 > end:
                raise RuntimeError("image span cannot cross feed chunk boundary")
            out.append({"offset": s0 - start, "width": im["width"],
                        "height": im["height"], "rgb_b64": im["rgb_b64"]})
        return out

    def _feed_slice(self, prompt_keys, start, end, images=None):
        ids = self._raw_ids(prompt_keys[start:end])
        imgs = self._slice_images(images, start, end)
        if imgs:
            return self.call(op="feed", ids=ids, images=imgs)
        return self.call(op="feed", ids=ids)

    def _feed_range(self, prompt, start, end, images=None, preempted=None, base=0):
        """Feed [start, end) so a newer request can preempt a long prefill
        between chunks (only with --preempt). Without preemption the whole
        range goes in a single feed call: chunking costs ~30% prefill
        throughput on the iGPU. Chunk boundaries never split an image span."""
        pos = start
        chunk = self.preempt_chunk if self.preempt else end - start
        while pos < end:
            stop = min(pos + chunk, end)
            if stop < end:
                for im in (images or ()):
                    s1 = im["offset"] + im["n_vis"]
                    if im["offset"] < stop < s1:
                        stop = min(s1, end)
            self._feed_slice(prompt, pos, stop, images=images)
            pos = stop
            if self._progress_ctx is not None:
                # Engine progress is relative to the current feed call; keep the
                # running total so chunked prefills report cumulative progress.
                self._progress_ctx["base"] = base + (pos - start)
            if preempted is not None and preempted():
                raise Preempted

    def prepare(self, prompt, split=None, sys_split=None, query_split=None, preuser_split=None,
                progress_cb=None, images=None, preempted=None):
        """Bring the engine to the state after `prompt`; return tokens prefilled.

        Uses four cache tiers:
        1. `self.tokens` (live KV+GDN state of the previous request)
        2. `self.active` (fast state-only snapshots along the current valid KV prefix)
        3. `self.pinned` (GPU-resident KV+GDN snapshots of large system+tools prefixes,
           preloaded at startup and surviving session clears / background requests)
        4. `self.disk_pins` (additional persisted KV+GDN prefixes on disk, loaded on demand)
        """
        self.ensure_active_live()
        self.fg_saved_tokens = None
        if len(prompt) >= self.capacity:
            raise ValueError(f"prompt of {len(prompt)} tokens exceeds capacity {self.capacity}")
        if split is None or not 0 < split <= len(prompt):
            split = len(prompt)

        # Pick the longest strict prefix match; break ties live > active > pinned > disk.
        best_len, best_pri, best_kind, best_ref = 0, -1, "miss", None
        if self.tokens and len(prompt) > len(self.tokens) and prompt[:len(self.tokens)] == self.tokens:
            best_len, best_pri, best_kind, best_ref = len(self.tokens), 4, "live", None
        for slot, toks in self.active.items():
            n = len(toks)
            if n < len(prompt) and (n > best_len or (n == best_len and 3 > best_pri)):
                if prompt[:n] == toks:
                    best_len, best_pri, best_kind, best_ref = n, 3, "active", slot
        pinned_keys = set()
        for slot, rec in self.pinned.items():
            pinned_keys.add(rec.get("key"))
            toks = rec["tokens"]
            n = len(toks)
            if n < len(prompt) and (n > best_len or (n == best_len and 2 > best_pri)):
                if prompt[:n] == toks:
                    best_len, best_pri, best_kind, best_ref = n, 2, "pinned", slot
        for key, rec in self.disk_pins.items():
            if key in pinned_keys:
                continue
            toks = rec["tokens"]
            n = len(toks)
            if n < len(prompt) and (n > best_len or (n == best_len and 1 > best_pri)):
                if prompt[:n] == toks:
                    best_len, best_pri, best_kind, best_ref = n, 1, "disk", key

        for i, rec in self.sessions.items():
            for kind, toks in (("session", rec["tokens"]), ("session_split", rec["split"])):
                n = len(toks or ())
                if 0 < n < len(prompt) and n > best_len and prompt[:n] == toks:
                    best_len, best_pri, best_kind, best_ref = n, 2, kind, i

        if best_kind != "live":
            self._park_live(prompt, keep=best_ref if best_kind.startswith("session") else None)
        if best_kind in ("session", "session_split"):
            self.active = {}
            done = self._resume_session(best_ref, best_kind == "session_split")
            if done:
                self.last_cache = f"session@{done}"
            else:
                self.call(op="reset")
                self.last_cache = "miss"
        elif best_kind == "disk":
            rec = self.disk_pins[best_ref]
            slot = self._choose_pin_slot()
            res = self.call(op="load_snapshot", slot=slot, path=rec["kv_path"])
            if res.get("ok"):
                self.pinned[slot] = {"tokens": list(rec["tokens"]), "key": best_ref,
                                     "last_used": time.monotonic()}
                self.call(op="restore", slot=slot)
                done = best_len
                self._touch_disk_pin(best_ref)
                self.active = {}
                self.last_cache = f"disk@{done}"
            else:
                self.disk_pins.pop(best_ref, None)
                self.call(op="reset")
                done = 0
                self.active = {}
                self.last_cache = "miss"
        elif best_kind == "live":
            done = best_len
            self.last_cache = f"live@{done}"
        elif best_kind == "active":
            self.call(op="restore", slot=best_ref)
            done = best_len
            self.active = {s: t for s, t in self.active.items() if len(t) <= done}
            self.last_cache = f"snap@{done}"
        elif best_kind == "pinned":
            self.call(op="restore", slot=best_ref)
            done = best_len
            self.pinned[best_ref]["last_used"] = time.monotonic()
            self._touch_disk_pin(self.pinned[best_ref].get("key"))
            self.active = {}
            self.last_cache = f"pinned@{done}"
        else:
            self.call(op="reset")
            done = 0
            self.active = {}
            self.last_cache = "miss"

        # Ordered checkpoints to capture while advancing from `done` to `len(prompt)`.
        def crosses_image(pos):
            return any(im["offset"] < pos < im["offset"] + im["n_vis"] for im in (images or ()))

        checkpoints = {}
        if sys_split and done < sys_split < len(prompt) and not crosses_image(sys_split):
            if PIN_MIN_TOKENS <= sys_split <= PIN_MAX_TOKENS:
                checkpoints[sys_split] = "pin"
            elif sys_split >= 64:
                checkpoints[sys_split] = "active_sys"
        if (preuser_split and done < preuser_split < len(prompt)
                and preuser_split not in checkpoints and not crosses_image(preuser_split)
                and preuser_split >= 64):
            checkpoints[preuser_split] = "active_preuser"
        if (query_split and done < query_split < len(prompt)
                and query_split not in checkpoints and not crosses_image(query_split)):
            checkpoints[query_split] = "active_query"
        if done < split <= len(prompt) and split not in checkpoints and not crosses_image(split):
            checkpoints[split] = "active_split"

        fed = 0
        completed = False
        last_ck = None  # (slot, tokens) of the most recent checkpoint taken in this prepare
        self._start_progress(len(prompt), done, self.last_cache, progress_cb=progress_cb)
        try:
            for pos in sorted(checkpoints):
                kind = checkpoints[pos]
                if done < pos:
                    self._feed_range(prompt, done, pos, images=images, preempted=preempted, base=fed)
                    fed += pos - done
                    self._progress_ctx["base"] = fed
                    done = pos
                if kind == "pin":
                    slot = self._choose_pin_slot()
                    toks = list(prompt[:done])
                    key = prefix_key(self.model_fp, toks)
                    self.call(op="snapshot", slot=slot, kv=True)
                    self.pinned[slot] = {"tokens": toks, "key": key, "last_used": time.monotonic()}
                    self._save_pin_to_disk(slot, toks, key)
                    last_ck = (slot, toks)
                elif kind == "active_sys":
                    self.call(op="snapshot", slot=ACTIVE_SYS_SLOT, kv=False)
                    self.active[ACTIVE_SYS_SLOT] = list(prompt[:done])
                    last_ck = (ACTIVE_SYS_SLOT, list(prompt[:done]))
                elif kind == "active_preuser":
                    self.call(op="snapshot", slot=ACTIVE_PREU_SLOT, kv=False)
                    self.active[ACTIVE_PREU_SLOT] = list(prompt[:done])
                    last_ck = (ACTIVE_PREU_SLOT, list(prompt[:done]))
                elif kind == "active_query":
                    self.call(op="snapshot", slot=ACTIVE_QUERY_SLOT, kv=False)
                    self.active[ACTIVE_QUERY_SLOT] = list(prompt[:done])
                    last_ck = (ACTIVE_QUERY_SLOT, list(prompt[:done]))
                elif kind == "active_split":
                    self.call(op="snapshot", slot=ACTIVE_SPLIT_SLOT, kv=False)
                    self.active[ACTIVE_SPLIT_SLOT] = list(prompt[:done])
                    last_ck = (ACTIVE_SPLIT_SLOT, list(prompt[:done]))

            if done < len(prompt):
                self._feed_range(prompt, done, len(prompt), images=images, preempted=preempted, base=fed)
                fed += len(prompt) - done
            completed = True
        except Preempted:
            # A newer request superseded this one. The KV over prompt[:done] is
            # consistent, so any snapshot taken along that prefix (a checkpoint of
            # this prepare, an older `active` one, or the previous end-of-prompt
            # rewind point) is still valid: rewind to the longest one, so the next
            # request (often this conversation, edited) does not prefill it all again.
            cands = [(s, t) for s, t in self.active.items()]
            if last_ck is not None:
                cands.append(last_ck)
            if self.prompt_snapshot is not None:
                cands.append((PROMPT_SAVE_SLOT, self.prompt_snapshot))
            for slot, toks in sorted(cands, key=lambda c: len(c[1]), reverse=True):
                if 0 < len(toks) <= done and prompt[:len(toks)] == toks:
                    if self.call(op="restore", slot=slot).get("ok"):
                        self.tokens = list(toks)
                        self.active = {s: t for s, t in self.active.items()
                                       if len(t) <= len(toks) and prompt[:len(t)] == t}
                        self.prompt_snapshot = None
                        sys.stderr.write(f"chat: preempted during prefill, rewound to {len(toks)} tokens\n")
                        raise
            self.call(op="reset")
            self.tokens = []
            self.active = {}
            self.prompt_snapshot = None
            raise
        finally:
            self._finish_progress(completed=completed)
        self.tokens = list(prompt)
        # Snapshot the recurrent state at the exact end of the prompt (state-only:
        # decode writes KV only at positions >= len(prompt), so the prefix KV stays
        # valid). If the client disconnects mid-decode, rollback_to_prompt() rewinds
        # to here and the live cache survives the discarded partial answer.
        self.prompt_snapshot = list(prompt)
        if not self.call(op="snapshot", slot=PROMPT_SAVE_SLOT, kv=False).get("ok"):
            self.prompt_snapshot = None
        self.last_cached_tokens = max(0, len(prompt) - fed)
        return fed

    def rollback_to_prompt(self):
        """Rewind the engine to the end-of-prompt state after an aborted decode.

        A client that switches sessions/reloads mid-stream leaves a partial answer
        in the live KV+state that the client then throws away. Restoring the
        state-only end-of-prompt snapshot keeps `self.tokens` equal to the real
        conversation, so the next request still hits the live prefix cache.
        """
        if self.prompt_snapshot is None:
            return
        if self.call(op="restore", slot=PROMPT_SAVE_SLOT).get("ok"):
            self.tokens = list(self.prompt_snapshot)
        else:
            self.call(op="reset")
            self.tokens = []
            self.active = {}
            self.prompt_snapshot = None

    def run_ephemeral(self, prompt, max_tokens, sampling, allow_spec=True, progress_cb=None, images=None):
        """Run a one-shot utility request (e.g. session title) without caching it
        or clobbering the active conversation or pinned system prompts."""
        self.ensure_active_live()
        self.fg_saved_tokens = None
        if len(prompt) >= self.capacity:
            raise ValueError(f"prompt of {len(prompt)} tokens exceeds capacity {self.capacity}")
        saved_live = False
        saved_tokens = self.tokens
        saved_active = self.active
        gen = self.generation
        self.last_spec = (0, 0, 0)
        self.last_cached_tokens = 0
        if 0 < len(self.tokens) <= PIN_MAX_TOKENS:
            self.call(op="snapshot", slot=EPHEMERAL_SAVE_SLOT, kv=True)
            saved_live = True
        try:
            self.call(op="reset")
            self.last_cache = "ephemeral"
            completed = False
            self._start_progress(len(prompt), 0, self.last_cache, progress_cb=progress_cb)
            try:
                self._feed_slice(prompt, 0, len(prompt), images=images)
                completed = True
            finally:
                self._finish_progress(completed=completed)
            self.call(op="begin", stop=list(self.eos), **sampling)
            if self.spec_k > 0 and allow_spec:
                emitted = rounds = accepted = drafted = 0
                while emitted < max_tokens:
                    msg = self.call(op="next_spec", max=max_tokens - emitted)
                    toks, cons = msg["toks"], msg["consumed"]
                    rounds += 1
                    accepted += msg.get("accepted", 0)
                    drafted += msg.get("drafted", 0)
                    self.last_spec = (rounds, accepted, drafted)
                    for tok, c in zip(toks, cons):
                        emitted += 1
                        yield tok
                        if not c:
                            return
            else:
                for _ in range(max_tokens):
                    msg = self.call(op="next")
                    yield msg["tok"]
                    if not msg["consumed"]:
                        break
        finally:
            # A worker restart retired the saved slot and the live bookkeeping.
            if self.generation == gen:
                if saved_live:
                    self.call(op="restore", slot=EPHEMERAL_SAVE_SLOT)
                    self.tokens = saved_tokens
                    self.active = saved_active
                else:
                    self.tokens = []
                    self.active = {}

    def generate(self, max_tokens, sampling, allow_spec=True, reasoning_budget=None,
                 budget_active=None, budget_left=None, grammar=None):
        """Yield generated token ids. A stop token is yielded last, not consumed;
        the caller may stop iterating at any point.

        With reasoning_budget (a zero-arg callable returning None or a token id to
        force) every item is (token id, consumed). While budget_active (a zero-arg
        callable) is true, decoding is plain `next`, or speculative rounds when
        budget_left (a zero-arg callable returning the tokens left) says two or more
        are left: each round is then capped at left - 1, because a round can leave one
        sampled token pending and the worker refuses force_token while one is, so the
        last budget token (the pending one, if any) goes through plain `next` before
        the close is forced. Once the budget is inactive, decoding falls through to
        uncapped speculative rounds for the rest of the reply.

        grammar (Model.tool_grammar) constrains tool calls in every sampled and drafted token."""
        self.last_spec = (0, 0, 0)
        self.call(op="begin", stop=list(self.eos), **sampling, **({"grammar": grammar} if grammar else {}))
        emitted = rounds = accepted = drafted = 0
        use_spec = self.spec_k > 0 and allow_spec

        def spec_round(cap):
            nonlocal rounds, accepted, drafted
            msg = self.call(op="next_spec", max=cap)
            toks, cons = msg["toks"], msg["consumed"]
            for tok, c in zip(toks, cons):
                if c:
                    self.tokens.append(tok)
            rounds += 1
            accepted += msg.get("accepted", 0)
            drafted += msg.get("drafted", 0)
            self.last_spec = (rounds, accepted, drafted)
            return list(zip(toks, cons))

        if reasoning_budget is not None:
            while emitted < max_tokens:
                force = reasoning_budget()
                left = budget_left() if budget_left is not None else 0
                if use_spec and force is None and left >= 2:
                    for tok, c in spec_round(min(max_tokens - emitted, left - 1)):
                        emitted += 1
                        yield tok, c
                        if not c:
                            return
                else:
                    msg = self.call(op="next", force_token=force) if force is not None else self.call(op="next")
                    if msg["consumed"]:
                        self.tokens.append(msg["tok"])
                    emitted += 1
                    yield msg["tok"], msg["consumed"]
                    if not msg["consumed"]:
                        return
                if budget_active is not None and not budget_active():
                    break
        if use_spec:
            while emitted < max_tokens:
                for tok, c in spec_round(max_tokens - emitted):
                    emitted += 1
                    yield (tok, c) if reasoning_budget is not None else tok
                    if not c:
                        return
        else:
            while emitted < max_tokens:
                msg = self.call(op="next")
                if msg["consumed"]:
                    self.tokens.append(msg["tok"])
                emitted += 1
                item = (msg["tok"], msg["consumed"]) if reasoning_budget is not None else msg["tok"]
                yield item
                if not msg["consumed"]:
                    return


TOOL_RE = re.compile(r"<tool_call>\s*<function=([^>\n]+)>(.*?)</function>\s*</tool_call>", re.S)
PARAM_RE = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", re.S)

# The Qwen XML tool-call form a template must write for the tool-call grammar (src/tool_grammar.hpp).
TOOL_XML_RE = re.compile(r"<tool_call>(?:\\n|\n)<function=")
TOOL_GRAMMAR_MAX_PARAMS = 64  # ToolSpec::kMaxParams


def _byte_decoder():
    """GPT-2 byte-level BPE: the unicode character each byte is spelled with -> the byte."""
    bs = [*range(ord("!"), ord("~") + 1), *range(ord("\xa1"), ord("\xac") + 1), *range(ord("\xae"), ord("\xff") + 1)]
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def token_byte_table(tokenizer_json, vocab):
    """(bytes per token id, added token ids) of a byte-level BPE tokenizer, or None for any other kind.

    The worker's tool-call grammar matches token bytes, so it needs this table once per worker."""
    model, decoder = tokenizer_json.get("model") or {}, tokenizer_json.get("decoder") or {}
    if model.get("type") != "BPE" or decoder.get("type") != "ByteLevel":
        return None
    dec = _byte_decoder()
    table, added_ids = [b""] * vocab, []
    for piece, tid in (model.get("vocab") or {}).items():
        if 0 <= tid < vocab:
            try:
                table[tid] = bytes(dec[ch] for ch in piece)
            except KeyError:
                return None
    for added in tokenizer_json.get("added_tokens") or []:
        tid = added.get("id", -1)
        if 0 <= tid < vocab:
            table[tid] = added["content"].encode()
            added_ids.append(tid)
    return table, added_ids


def tool_grammar_tools(tools):
    """The grammar's tool list for a request's `tools`, or None when calls cannot be constrained
    (no function tools, too many parameters, or a name the Qwen XML form cannot carry).

    A tool's parameters are its schema's `properties` (any name with `additionalProperties: true`);
    without `properties`, any name (none with `additionalProperties: false`)."""
    out = []
    for t in tools or []:
        if not isinstance(t, dict) or t.get("type", "function") != "function":
            continue
        fn = t.get("function") if isinstance(t.get("function"), dict) else t
        name = fn.get("name")
        if not isinstance(name, str) or not name or any(c in name for c in ">\n"):
            return None
        schema = fn.get("parameters") if isinstance(fn.get("parameters"), dict) else {}
        props = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
        extra = schema.get("additionalProperties")
        if props and extra is not True:
            params = [k for k in props if isinstance(k, str)]
            if len(params) > TOOL_GRAMMAR_MAX_PARAMS or any(not k or any(c in k for c in ">\n<") for k in params):
                return None
        elif extra is False:
            params = []
        else:
            params = None   # any parameter name
        required = [r for r in schema.get("required") or [] if isinstance(r, str) and params and r in params]
        out.append({"name": name, "params": params, "required": required})
    return out or None


def _is_string_schema(sch):
    """True when a JSON schema accepts a string: type "string" (alone or in a type list), an
    anyOf/oneOf branch that does, or an untyped enum of strings."""
    if not isinstance(sch, dict):
        return False
    t = sch.get("type")
    if t == "string" or (isinstance(t, list) and "string" in t):
        return True
    if any(_is_string_schema(b) for k in ("anyOf", "oneOf") for b in sch.get(k) or []):
        return True
    return t is None and bool(sch.get("enum")) and all(isinstance(e, str) for e in sch["enum"])


def _string_params(tools):
    """{tool name: names of its parameters whose schema accepts a string}."""
    out = {}
    for t in tools or []:
        fn = t.get("function", t) if isinstance(t, dict) else {}
        if not isinstance(fn, dict):
            continue
        props = (fn.get("parameters") or {}).get("properties") or {}
        out[fn.get("name")] = {k for k, sch in props.items() if _is_string_schema(sch)}
    return out


def parse_tool_calls(text, tools=None):
    # Parameter values are raw text in the Qwen XML format. Decode them as JSON (numbers, booleans,
    # arrays, objects) except where the tool's schema says the parameter is a string: there "42",
    # "true" or the body of a .json file must stay text (issue #14).
    strings = _string_params(tools)
    calls = []
    for m in TOOL_RE.finditer(text):
        args = {}
        keep = strings.get(m.group(1).strip(), set())
        for p in PARAM_RE.finditer(m.group(2)):
            v = p.group(2)
            if p.group(1) in keep:
                args[p.group(1)] = v
                continue
            try:
                args[p.group(1)] = json.loads(v)
            except ValueError:
                args[p.group(1)] = v
        calls.append({"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                      "function": {"name": m.group(1).strip(), "arguments": json.dumps(args, ensure_ascii=False)}})
    content = TOOL_RE.sub("", text).strip() if calls else text
    return content, calls


def is_ephemeral_request(body):
    """Detect one-shot background utility prompts (e.g. OpenCode session titling)
    that should never be cached and don't need long chain-of-thought thinking."""
    if body.get("tools"):
        return False
    msgs = body.get("messages") or []
    if not msgs or len(msgs) > 3:
        return False
    sys_parts = []
    for m in msgs:
        if m.get("role") not in ("system", "developer"):
            break
        c = m.get("content")
        if isinstance(c, str):
            sys_parts.append(c)
        elif isinstance(c, list):
            for part in c:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    sys_parts.append(part["text"])
    if not sys_parts:
        return False
    text = "\n".join(sys_parts).lower()
    return (
        "you name conversations so the user can find them later" in text
        or "title generator" in text
        or "output only a thread title" in text
        or ("generate a" in text and "title" in text and len(text) < 4000)
    )


def find_mmproj_file(model_path):
    abs_p = os.path.abspath(model_path)
    dirs = [abs_p, os.path.dirname(abs_p), os.path.join(os.path.dirname(abs_p), "qwen4")] if os.path.isdir(abs_p) else [os.path.dirname(abs_p)]
    for d in dirs:
        for cand in ("mmproj-F16.gguf", "mmproj-BF16.gguf"):
            p = os.path.join(d, cand)
            if os.path.isfile(p):
                return p
    return ""


def smart_resize_image(w, h, factor=32, min_pixels=DEFAULT_IMAGE_MIN_PIXELS, max_pixels=DEFAULT_IMAGE_MAX_TOKENS * 1024):
    if w <= 0 or h <= 0:
        raise ValueError("image dimensions must be positive")
    h_bar = max(factor, round(h / factor) * factor)
    w_bar = max(factor, round(w / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((h * w) / max_pixels)
        h_bar = max(factor, math.floor(h / beta / factor) * factor)
        w_bar = max(factor, math.floor(w / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (h * w))
        h_bar = max(factor, math.ceil(h * beta / factor) * factor)
        w_bar = max(factor, math.ceil(w * beta / factor) * factor)
    return w_bar, h_bar


def fetch_image_bytes(url, allow_local=False):
    if url.startswith("data:"):
        hdr, sep, payload = url.partition(",")
        if not sep:
            raise ValueError("invalid data: image URL")
        if ";base64" in hdr.lower():
            return base64.b64decode(payload)
        raise ValueError("only base64 data: image URLs are supported")
    if url.startswith(("http://", "https://")):
        req = urllib.request.Request(url, headers={"User-Agent": "shifter-780m/1.0"})
        with urllib.request.urlopen(req, timeout=15) as r:
            data = r.read(64 * 1024 * 1024 + 1)
        if len(data) > 64 * 1024 * 1024:
            raise ValueError("remote image exceeds 64 MiB limit")
        return data
    if allow_local and (url.startswith("file://") or os.path.isfile(url)):
        path = url[7:] if url.startswith("file://") else url
        with open(path, "rb") as f:
            return f.read()
    raise ValueError(f"unsupported image URL scheme: {url[:32]!r}")


def _extract_image_url(part):
    if part.get("type") == "image_url":
        iu = part.get("image_url")
        if isinstance(iu, dict):
            u = iu.get("url")
            if isinstance(u, str) and u:
                return u
        elif isinstance(iu, str) and iu:
            return iu
    elif part.get("type") == "image":
        for k in ("image", "image_url", "url"):
            v = part.get(k)
            if isinstance(v, str) and v:
                return v
            if isinstance(v, dict) and isinstance(v.get("url"), str) and v["url"]:
                return v["url"]
    raise ValueError("image content part missing valid URL")


def normalize_messages(messages):
    """Parse JSON-string tool_call arguments into dicts for the Qwen Jinja template."""
    out = []
    for msg in messages:
        m = None
        if msg.get("role") == "assistant" and "reasoning_content" not in msg and isinstance(msg.get("reasoning"), str):
            m = dict(msg)
            m["reasoning_content"] = msg["reasoning"]
        if msg.get("tool_calls"):
            m = dict(msg) if m is None else m
            tcs = []
            for tc in msg["tool_calls"]:
                tc = dict(tc)
                fn = tc.get("function")
                if isinstance(fn, dict) and isinstance(fn.get("arguments"), str):
                    fn = dict(fn)
                    try:
                        parsed = json.loads(fn["arguments"]) if fn["arguments"].strip() else {}
                        fn["arguments"] = parsed if isinstance(parsed, dict) else {"value": parsed}
                    except ValueError:
                        fn["arguments"] = {"raw": fn["arguments"]}
                    tc["function"] = fn
                elif isinstance(tc.get("arguments"), str):
                    try:
                        parsed = json.loads(tc["arguments"]) if tc["arguments"].strip() else {}
                        tc["arguments"] = parsed if isinstance(parsed, dict) else {"value": parsed}
                    except ValueError:
                        tc["arguments"] = {"raw": tc["arguments"]}
                tcs.append(tc)
            m["tool_calls"] = tcs
        out.append(m if m is not None else msg)
    return out


INKLING_TAGS = (
    "<|message_model|>",
    "<|content_thinking|>",
    "<|content_text|>",
    "<|content_invoke_tool_json|>",
    "<|end_message|>",
    "<|content_model_end_sampling|>",
)


def _safe_tag_cut(s, tags=INKLING_TAGS):
    idx = s.rfind("<")
    if idx < 0:
        return len(s)
    tail = s[idx:]
    for tag in tags:
        if tag.startswith(tail):
            return idx
    return len(s)


class InklingParser:
    """Incremental parser for Inkling-2-Mini typed control-token segments."""

    def __init__(self, initial_mode="idle"):
        self.buf = ""
        self.mode = initial_mode
        self.header = ""
        self.reasoning = ""
        self.content = ""
        self.calls = []

    def _find_next(self, tags):
        best_i, best_t = -1, None
        for tag in tags:
            i = self.buf.find(tag)
            if i >= 0 and (best_i < 0 or i < best_i):
                best_i, best_t = i, tag
        return best_i, best_t

    def _record_tool(self, raw):
        raw = raw.strip()
        fn_name = self.header
        fn_args = {}
        try:
            obj = json.loads(raw) if raw else {}
            if isinstance(obj, dict):
                fn_name = str(obj.get("name") or fn_name)
                args = obj.get("args", obj.get("arguments", {}))
                fn_args = args if isinstance(args, dict) else {"value": args}
        except ValueError:
            fn_args = {"raw": raw}
        if fn_name:
            self.calls.append({
                "id": "call_" + uuid.uuid4().hex[:24],
                "type": "function",
                "function": {"name": fn_name, "arguments": json.dumps(fn_args, ensure_ascii=False)},
            })

    def feed(self, chunk):
        self.buf += chunk
        out = []
        while self.buf:
            if self.mode == "idle":
                i, tag = self._find_next(INKLING_TAGS)
                if i < 0:
                    cut = _safe_tag_cut(self.buf)
                    self.buf = self.buf[cut:]
                    break
                self.buf = self.buf[i + len(tag):]
                if tag == "<|message_model|>":
                    self.mode, self.header = "header", ""
                elif tag == "<|content_thinking|>":
                    self.mode = "thinking"
                elif tag == "<|content_text|>":
                    self.mode = "text"
                elif tag == "<|content_invoke_tool_json|>":
                    self.mode = "tool"
            elif self.mode == "header":
                i, tag = self._find_next(("<|content_thinking|>", "<|content_text|>",
                                          "<|content_invoke_tool_json|>", "<|end_message|>",
                                          "<|content_model_end_sampling|>"))
                if i < 0:
                    break
                hdr = self.buf[:i]
                self.buf = self.buf[i + len(tag):]
                if tag == "<|content_thinking|>":
                    self.mode = "thinking"
                elif tag == "<|content_text|>":
                    self.mode = "text"
                elif tag == "<|content_invoke_tool_json|>":
                    self.header = hdr.strip()
                    self.mode = "tool"
                else:
                    self.mode = "idle"
            elif self.mode in ("thinking", "text"):
                i, tag = self._find_next(("<|end_message|>", "<|message_model|>",
                                          "<|content_model_end_sampling|>"))
                kind = "reasoning" if self.mode == "thinking" else "content"
                if i >= 0:
                    piece = self.buf[:i]
                    self.buf = self.buf[i + len(tag):]
                    if piece:
                        out.append((kind, piece))
                        if kind == "reasoning":
                            self.reasoning += piece
                        else:
                            self.content += piece
                    self.mode = "header" if tag == "<|message_model|>" else "idle"
                    self.header = ""
                else:
                    cut = _safe_tag_cut(self.buf)
                    if cut <= 0:
                        break
                    piece = self.buf[:cut]
                    self.buf = self.buf[cut:]
                    out.append((kind, piece))
                    if kind == "reasoning":
                        self.reasoning += piece
                    else:
                        self.content += piece
                    break
            elif self.mode == "tool":
                i, tag = self._find_next(("<|end_message|>", "<|content_model_end_sampling|>"))
                if i < 0:
                    break
                raw = self.buf[:i]
                self.buf = self.buf[i + len(tag):]
                self._record_tool(raw)
                self.mode = "idle"
                self.header = ""
        return out

    def finalize(self):
        out = []
        if self.buf:
            if self.mode == "thinking":
                out.append(("reasoning", self.buf))
                self.reasoning += self.buf
            elif self.mode == "text":
                out.append(("content", self.buf))
                self.content += self.buf
            elif self.mode == "tool":
                self._record_tool(self.buf)
            self.buf = ""
        return out


def _load_tokenizer(g, model_path):
    from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers
    if "resources.text.tokenizer.json" in g.table:
        return sqref.tokenizer(g)
    sidecar = os.path.join(os.path.dirname(os.path.abspath(model_path)), "tokenizer.json")
    if os.path.isfile(sidecar):
        return Tokenizer.from_file(sidecar)
    tokens = g.meta.get("tokenizer.ggml.tokens")
    merges = g.meta.get("tokenizer.ggml.merges")
    if not tokens or not merges:
        raise RuntimeError(f"no embedded or sidecar tokenizer found for {model_path}")
    ttypes = g.meta.get("tokenizer.ggml.token_type") or []
    vocab = {}
    specials = []
    for idx, tok in enumerate(tokens):
        tt = ttypes[idx] if idx < len(ttypes) else 1
        if tt in (3, 4):
            specials.append(AddedToken(tok, special=(tt == 3), normalized=False))
        else:
            vocab[tok] = idx
    pair_merges = [tuple(m.split(" ", 1)) for m in merges if " " in m]
    tk = Tokenizer(models.BPE(vocab=vocab, merges=pair_merges))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    if specials:
        tk.add_special_tokens(specials)
    return tk


class Model:
    tool_grammar_base = None  # the tool-call grammar's token ids (_init_tool_grammar), if supported

    def __init__(self, args):
        g = None
        if os.path.isdir(args.model):
            with open(os.path.join(args.model, "config.json"), "r", encoding="utf-8") as f:
                cfg = json.load(f)
            mtype = str(cfg.get("model_type", "")).lower()
            self.is_inkling = False
            self.is_qwen4 = ("qwen4" in mtype)
            self.eos = QWEN_EOS
            from tokenizers import Tokenizer
            tok_path = os.path.join(args.model, "tokenizer.json")
            if not os.path.isfile(tok_path):
                raise RuntimeError(f"tokenizer.json not found in {args.model}")
            self.tok = Tokenizer.from_file(tok_path)
            jinja_path = os.path.join(args.model, "chat_template.jinja")
            if os.path.isfile(jinja_path):
                with open(jinja_path, "r", encoding="utf-8") as f:
                    tmpl_src = f.read()
            else:
                with open(os.path.join(args.model, "tokenizer_config.json"), "r", encoding="utf-8") as f:
                    tmpl_src = json.load(f)["chat_template"]
            default_name = os.path.basename(os.path.abspath(args.model))
        else:
            g = sqref.Gguf(args.model)
            arch = g.meta.get("general.architecture", "")
            self.is_inkling = (arch == "inkling2_loop")
            self.is_qwen4 = (arch == "qwen4exp")
            self.eos = INKLING_EOS if self.is_inkling else QWEN_EOS
            self.tok = _load_tokenizer(g, args.model)
            if "resources.text.chat_template.jinja" in g.table:
                tmpl_src = bytes(g.raw("resources.text.chat_template.jinja")).decode()
            else:
                tmpl_src = g.meta["tokenizer.chat_template"]
            default_name = "inkling-2-mini" if self.is_inkling else ("qwen4-35b-a3b-shi4" if self.is_qwen4 else "qwen3.6-35b-a3b-sq4")
        from jinja2.sandbox import ImmutableSandboxedEnvironment

        def raise_exception(msg):
            raise ValueError(msg)

        def _tojson(v, indent=None, sort_keys=False, separators=None):
            return json.dumps(v, ensure_ascii=False, indent=indent, sort_keys=sort_keys, separators=separators)

        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        env.globals["raise_exception"] = raise_exception
        env.filters["tojson"] = _tojson
        tmpl_src = re.sub(r"\{%-?\s*(?:end)?generation\s*-?%\}", "", tmpl_src)
        self.template = env.from_string(tmpl_src)
        self.name = args.name or default_name
        self.reasoning_budget = getattr(args, "reasoning_budget", -1)
        if self.reasoning_budget >= 0 and not self.is_qwen4:
            raise ValueError("--reasoning-budget requires a Qwen4 model")
        self.default_thinking = False if args.no_thinking else None
        self.preserve_thinking = not args.no_preserve_thinking
        spec_k = (7 if args.draft else 3) if args.spec_k is None else args.spec_k
        mtp_vocab = (0 if args.draft else 65536) if args.mtp_vocab is None else args.mtp_vocab
        mmproj = (args.mmproj or "").strip()
        if mmproj.lower() in ("none", "off", "false"):
            mmproj = ""
        elif not mmproj and self.is_qwen4:
            mmproj = find_mmproj_file(args.model)
        self.allow_local_images = args.host in ("127.0.0.1", "localhost", "::1")
        self.image_max_pixels = max(DEFAULT_IMAGE_MIN_PIXELS, int(args.image_max_tokens) * 1024)
        self._img_cache = {}
        self._img_lock = threading.Lock()
        self._tok_count_cache = {}
        self._tok_count_lock = threading.Lock()
        self.compaction_config = CompactionConfig(
            mode=getattr(args, "compaction", "off"),
            start_tokens=getattr(args, "compact_start_tokens", DEFAULT_START_TOKENS),
            target_tokens=getattr(args, "compact_target_tokens", DEFAULT_TARGET_TOKENS),
            protect_tokens=getattr(args, "compact_protect_tokens", DEFAULT_PROTECT_TOKENS),
            min_savings=getattr(args, "compact_min_savings", DEFAULT_MIN_SAVINGS),
            min_tool_tokens=getattr(args, "compact_min_tool_tokens", DEFAULT_MIN_TOOL_TOKENS),
            mask_reasoning=bool(getattr(args, "compact_mask_reasoning", False)),
            report_effective_usage=bool(getattr(args, "report_effective_usage", False)),
            bg_chunk=max(64, int(getattr(args, "compact_bg_chunk", DEFAULT_BG_CHUNK))),
            bg_start_tokens=max(0, int(getattr(args, "compact_bg_start_tokens", 0))),
            min_free_mib=max(0, int(getattr(args, "compact_min_free_mib", DEFAULT_MIN_FREE_MIB))),
        )
        self.compactor = CompactionManager(self.compaction_config, text_tok_fn=self._count_text_tokens)
        self._compaction_lock = threading.Lock()
        self.engine = Engine(args.model, args.capacity, args.engine, cache_dir=args.cache_dir,
                             draft=args.draft, engram=args.engram, mmproj=mmproj,
                             spec_k=spec_k, mtp_vocab=mtp_vocab, eos=self.eos,
                             session_slots=args.session_slots, session_max_tokens=args.session_max_tokens,
                             stall_timeout=args.worker_stall_timeout,
                             preempt=getattr(args, "preempt", False),
                             preempt_chunk=getattr(args, "preempt_chunk", FEED_CHUNK))
        self.tool_grammar_base = self._init_tool_grammar(tmpl_src, getattr(args, "tool_grammar", True))
        self._bg_state_lock = threading.Lock()
        self._bg_event = threading.Event()
        self._bg_stop = False
        self._latest_convos: "OrderedDict[str, dict]" = OrderedDict()
        self._convo_rev = 0
        self._bg_candidate = None
        self._bg_promoted_info = None
        self._bg_thread = None
        if self.compaction_config.background_enabled():
            self._bg_thread = threading.Thread(target=self._bg_compaction_thread, daemon=True)
            self._bg_thread.start()
        if g is not None:
            del g

    def _init_tool_grammar(self, template_src, enabled):
        """Token ids of the tool-call grammar for this model, or None (then calls are parsed as written).

        Needs a template that writes Qwen XML calls, a single-token `<tool_call>`, a byte-level BPE
        tokenizer and an engine with caps.tool_grammar; sends the engine the token table."""
        if not enabled or not TOOL_XML_RE.search(template_src) or not self.engine.caps.get("tool_grammar"):
            return None

        def one(text):
            ids = self.tok.encode(text, add_special_tokens=False).ids
            return ids[0] if len(ids) == 1 and self.tok.decode(ids, skip_special_tokens=False) == text else None
        base = {"trigger": one("<tool_call>"), "think_open": one("<think>"), "think_close": one("</think>")}
        table = token_byte_table(json.loads(self.tok.to_str()), self.engine.vocab)
        if base["trigger"] is None or table is None:
            return None
        token_bytes, added = table
        # No control token may appear inside a call: the added tokens, whatever their `special` flag
        # (GGUF vocabularies may mark them user-defined), and the stop and grammar tokens themselves.
        special = set(added) | {t for t in base.values() if t is not None}
        special |= {t for t in self.eos if 0 <= t < len(token_bytes)}
        self.engine.set_token_table(token_bytes, sorted(special))
        return base

    def tool_grammar(self, body, prompt_ids):
        """The worker grammar for a request: its tools and whether the prompt leaves a thinking block open."""
        base = self.tool_grammar_base
        if base is None or not body.get("tools") or body.get("tool_choice") == "none" or not self.engine.grammar_ok():
            return None
        tools = tool_grammar_tools(body.get("tools"))
        if tools is None:
            return None
        # The prompt leaves a thinking block open when its last think tag is an opening one.
        marks = (base["think_open"], base["think_close"])
        last = next((t for t in reversed(prompt_ids) if t in marks), None)
        return dict(base, in_think=last is not None and last == base["think_open"], tools=tools)

    def template_kwargs(self, body, ephemeral=False):
        def as_bool(v, name):
            if not isinstance(v, bool):
                raise ValueError(f"{name} must be a boolean")
            return v

        raw_kwargs = body.get("chat_template_kwargs")
        if raw_kwargs is not None and not isinstance(raw_kwargs, dict):
            raise ValueError("chat_template_kwargs must be an object")
        kwargs = dict(raw_kwargs) if raw_kwargs else {}
        effort = kwargs.pop("reasoning_effort", None)
        if effort is None:
            effort = body.get("reasoning_effort")
        if effort is None and isinstance(body.get("reasoning"), dict):
            effort = body["reasoning"].get("effort")

        if self.is_inkling:
            preserve = kwargs.get("preserve_thinking")
            if preserve is None:
                preserve = as_bool(body["preserve_thinking"], "preserve_thinking") if body.get("preserve_thinking") is not None else self.preserve_thinking
            else:
                preserve = as_bool(preserve, "preserve_thinking")
            re_eff = None
            if kwargs.get("reasoning_effort") is not None:
                re_eff = kwargs["reasoning_effort"]
            elif effort is not None:
                re_eff = effort
            elif kwargs.get("enable_thinking") is not None:
                re_eff = 0.9 if as_bool(kwargs["enable_thinking"], "enable_thinking") else 0.0
            elif body.get("enable_thinking") is not None:
                re_eff = 0.9 if as_bool(body["enable_thinking"], "enable_thinking") else 0.0
            elif ephemeral or self.default_thinking is False:
                re_eff = 0.0
            if isinstance(re_eff, str):
                norm = re_eff.strip().lower()
                if norm in ("off", "disabled", "false"):
                    re_eff = 0.0
                elif norm in ("on", "true"):
                    re_eff = 0.9
                elif norm in ("none", "minimal", "low", "medium", "high", "xhigh", "max"):
                    re_eff = norm
                else:
                    try:
                        re_eff = float(norm)
                    except ValueError as exc:
                        raise ValueError(f"unsupported reasoning_effort: {re_eff!r}") from exc
            elif isinstance(re_eff, bool):
                re_eff = 0.9 if re_eff else 0.0
            elif isinstance(re_eff, (int, float)):
                re_eff = float(re_eff)
            elif re_eff is not None:
                raise ValueError(f"unsupported reasoning_effort: {re_eff!r}")
            keep = {"preserve_thinking": preserve}
            if re_eff is not None:
                keep["reasoning_effort"] = re_eff
            return keep

        if self.is_qwen4:
            if kwargs.get("preserve_thinking") is None:
                kwargs.pop("preserve_thinking", None)
                if body.get("preserve_thinking") is not None:
                    kwargs["preserve_thinking"] = as_bool(body["preserve_thinking"], "preserve_thinking")
                elif self.preserve_thinking:
                    kwargs["preserve_thinking"] = True
            else:
                kwargs["preserve_thinking"] = as_bool(kwargs["preserve_thinking"], "preserve_thinking")
            if effort is not None:
                if not isinstance(effort, str):
                    raise ValueError("reasoning_effort must be a string")
                norm = effort.strip().lower()
                q4_map = {"none": "off", "off": "off", "disabled": "off", "false": "off",
                          "minimal": "low", "low": "low", "medium": "high", "high": "high",
                          "on": "high", "true": "high", "xhigh": "xhigh", "max": "xhigh"}
                if norm not in q4_map:
                    raise ValueError(f"unsupported reasoning_effort: {effort!r}")
                kwargs["reasoning_effort"] = q4_map[norm]
            elif kwargs.get("enable_thinking") is None:
                kwargs.pop("enable_thinking", None)
                if body.get("enable_thinking") is not None:
                    kwargs["enable_thinking"] = as_bool(body["enable_thinking"], "enable_thinking")
                elif ephemeral:
                    kwargs["reasoning_effort"] = "off"
                elif self.default_thinking is not None:
                    kwargs["enable_thinking"] = self.default_thinking
            else:
                kwargs["enable_thinking"] = as_bool(kwargs["enable_thinking"], "enable_thinking")
            return kwargs

        if kwargs.get("preserve_thinking") is None:
            kwargs.pop("preserve_thinking", None)
            if body.get("preserve_thinking") is not None:
                kwargs["preserve_thinking"] = as_bool(body["preserve_thinking"], "preserve_thinking")
            elif self.preserve_thinking:
                kwargs["preserve_thinking"] = True
        else:
            kwargs["preserve_thinking"] = as_bool(kwargs["preserve_thinking"], "preserve_thinking")

        if kwargs.get("enable_thinking") is None:
            kwargs.pop("enable_thinking", None)
            if body.get("enable_thinking") is not None:
                kwargs["enable_thinking"] = as_bool(body["enable_thinking"], "enable_thinking")
            elif effort is not None:
                if not isinstance(effort, str):
                    raise ValueError("reasoning_effort must be a string")
                norm = effort.strip().lower()
                if norm in ("none", "off", "disabled", "false"):
                    kwargs["enable_thinking"] = False
                elif norm in ("minimal", "low", "medium", "high", "xhigh", "max", "on", "true"):
                    kwargs["enable_thinking"] = True
                else:
                    raise ValueError(f"unsupported reasoning_effort: {effort!r}")
            elif ephemeral:
                kwargs["enable_thinking"] = False
            elif self.default_thinking is not None:
                kwargs["enable_thinking"] = self.default_thinking
        else:
            kwargs["enable_thinking"] = as_bool(kwargs["enable_thinking"], "enable_thinking")
        return kwargs

    def _prep_image(self, url):
        raw = fetch_image_bytes(url, allow_local=self.allow_local_images)
        key = hashlib.sha256(raw).hexdigest()[:24] + f":{self.image_max_pixels}"
        with self._img_lock:
            hit = self._img_cache.get(key)
            if hit is not None:
                return hit
        from PIL import Image, ImageOps
        with Image.open(io.BytesIO(raw)) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            w_bar, h_bar = smart_resize_image(im.width, im.height, factor=32,
                                              min_pixels=DEFAULT_IMAGE_MIN_PIXELS,
                                              max_pixels=self.image_max_pixels)
            if (w_bar, h_bar) != (im.width, im.height):
                im = im.resize((w_bar, h_bar), Image.Resampling.BICUBIC)
            rgb_bytes = im.tobytes()
        nx, ny = w_bar // 32, h_bar // 32
        img_hash = hashlib.sha256(rgb_bytes).hexdigest()[:16] + f":{nx}x{ny}"
        rec = {
            "width": w_bar,
            "height": h_bar,
            "nx": nx,
            "ny": ny,
            "n_vis": nx * ny,
            "hash": img_hash,
            "rgb_b64": base64.b64encode(rgb_bytes).decode("ascii"),
        }
        with self._img_lock:
            if len(self._img_cache) >= 32:
                self._img_cache.pop(next(iter(self._img_cache)))
            self._img_cache[key] = rec
        return rec

    def _substitute_images(self, msgs):
        """Replace image parts with unique sentinels so Jinja preserves order cleanly."""
        uid = uuid.uuid4().hex[:12]
        sentinels = {}
        out = []
        idx = 0
        for m in msgs:
            c = m.get("content")
            if isinstance(c, list):
                new_parts = []
                changed = False
                for part in c:
                    if isinstance(part, dict) and part.get("type") in ("image", "image_url"):
                        if not self.is_qwen4 or not self.engine.vision:
                            raise ValueError("image inputs require a Qwen4 model loaded with --mmproj")
                        url = _extract_image_url(part)
                        info = self._prep_image(url)
                        tag = f"__SHIFTER_IMG_{uid}_{idx}__"
                        idx += 1
                        sentinels[tag] = info
                        new_parts.append({"type": "text", "text": f"<|vision_start|>{tag}<|vision_end|>"})
                        changed = True
                    else:
                        new_parts.append(part)
                if changed:
                    m2 = dict(m)
                    m2["content"] = new_parts
                    out.append(m2)
                    continue
            out.append(m)
        return out, sentinels

    def _encode_with_sentinels(self, text, sentinels):
        if not sentinels:
            return self.tok.encode(text, add_special_tokens=False).ids, []
        pat = re.compile("|".join(re.escape(k) for k in sentinels))
        keys = []
        spans = []
        pos = 0
        for m in pat.finditer(text):
            if m.start() > pos:
                keys.extend(self.tok.encode(text[pos:m.start()], add_special_tokens=False).ids)
            info = sentinels[m.group(0)]
            spans.append({"offset": len(keys), **info})
            keys.extend([(QWEN4_IMAGE_TOKEN_ID, info["hash"])] * info["n_vis"])
            pos = m.end()
        if pos < len(text):
            keys.extend(self.tok.encode(text[pos:], add_special_tokens=False).ids)
        return keys, spans

    def _count_text_tokens(self, text):
        if not text:
            return 0
        key = hashlib.sha256(text.encode("utf-8", errors="replace")).digest()
        with self._tok_count_lock:
            hit = self._tok_count_cache.get(key)
            if hit is not None:
                return hit
        count = len(self.tok.encode(text, add_special_tokens=False).ids)
        with self._tok_count_lock:
            if len(self._tok_count_cache) >= 8192:
                self._tok_count_cache.pop(next(iter(self._tok_count_cache)))
            self._tok_count_cache[key] = count
        return count

    def _compute_masked_token_delta(self, orig_msgs, eff_msgs):
        """Exact token difference across messages whose text content changed."""
        delta = 0
        for om, em in zip(orig_msgs, eff_msgs):
            if om is em:
                continue
            oc = om.get("content")
            ec = em.get("content")
            if oc != ec and isinstance(oc, str) and isinstance(ec, str):
                delta += self._count_text_tokens("\n" + oc + "\n") - self._count_text_tokens("\n" + ec + "\n")
            for rk in ("reasoning_content", "reasoning"):
                orv = om.get(rk)
                erv = em.get(rk)
                if orv != erv and isinstance(orv, str) and isinstance(erv, str):
                    delta += self._count_text_tokens(orv) - self._count_text_tokens(erv)
        return max(0, delta)

    def _render_and_encode(self, msgs, tools, tkw, add_generation_prompt=True):
        msgs_sub, sentinels = self._substitute_images(msgs)
        prompt = self.template.render(
            messages=msgs_sub, tools=tools, add_generation_prompt=add_generation_prompt, **tkw
        )
        if add_generation_prompt and self.is_inkling and not tools and tkw.get("reasoning_effort") in (0.0, "none"):
            prompt += "<|message_model|><|content_text|>"
        keys, spans = self._encode_with_sentinels(prompt, sentinels)
        return prompt, keys, spans, msgs_sub, sentinels

    def chat_reasoning_budget(self, body, ephemeral):
        cap = body.get("reasoning_budget_tokens", -1 if ephemeral else self.reasoning_budget)
        if type(cap) is not int or cap < -1:
            raise ValueError("reasoning_budget_tokens must be an integer >= -1")
        if cap >= 0 and (ephemeral or not self.is_qwen4):
            raise ValueError("reasoning_budget_tokens requires a non-ephemeral Qwen4 chat request")
        return cap

    def reasoning_close_token(self, prompt, ids, tkw):
        thinking_off = tkw.get("enable_thinking") is False or tkw.get("reasoning_effort") == "off"
        if thinking_off:
            if prompt.endswith(("<think>", "<think>\n")):
                raise ValueError("Qwen4 template opens a thinking block with thinking disabled")
            return None
        opener = "<|im_start|>assistant\n<think>"
        if not prompt.endswith((opener, opener + "\n")):
            raise ValueError("reasoning_budget_tokens requires a Qwen4 assistant thinking prefix")
        encode = lambda text: self.tok.encode(text, add_special_tokens=False).ids
        open_ids, close_ids = encode("<think>"), encode("</think>")
        if (len(open_ids) != 1 or len(close_ids) != 1 or open_ids == close_ids
                or not all(0 <= tok < self.engine.vocab for tok in open_ids + close_ids)
                or close_ids[0] in self.eos
                or self.tok.decode(open_ids, skip_special_tokens=False) != "<think>"
                or self.tok.decode(close_ids, skip_special_tokens=False) != "</think>"):
            raise ValueError("reasoning_budget_tokens requires single-token Qwen4 thinking markers")
        tail = open_ids + (encode("\n") if prompt.endswith("\n") else [])
        if ids[-len(tail):] != tail:
            raise ValueError("Qwen4 assistant thinking prefix does not end in the expected tokens")
        return close_ids[0]

    def prepare_chat(self, body, ephemeral=False, *, tkw=None):
        if tkw is None:
            tkw = self.template_kwargs(body, ephemeral=ephemeral)
        preserve = tkw.pop("preserve_thinking", True) if self.is_inkling else True
        msgs = normalize_messages(body["messages"])
        if self.is_inkling and not preserve:
            msgs = [{k: v for k, v in m.items() if k != "reasoning_content"} if m.get("role") == "assistant" else m
                    for m in msgs]
        comp_res = None
        tok_delta = 0
        if not ephemeral and self.compaction_config.enabled():
            with self._compaction_lock:
                comp_res = self.compactor.apply(msgs, tools=body.get("tools"))
            if comp_res.applied:
                tok_delta = self._compute_masked_token_delta(msgs, comp_res.messages)
                msgs = comp_res.messages
            if comp_res.rebuilt and self.compaction_config.background_enabled():
                with self._bg_state_lock:
                    cand = self._bg_candidate
                    if cand is not None and comp_res.session_key and cand["session_key"] == comp_res.session_key:
                        self._bg_candidate = None
                    pinfo = self._bg_promoted_info
                    if pinfo is not None and comp_res.session_key and pinfo["session_key"] == comp_res.session_key:
                        self._bg_promoted_info = None
        prompt, keys, spans, msgs_sub, sentinels = self._render_and_encode(
            msgs, body.get("tools"), tkw, add_generation_prompt=True
        )
        return prompt, keys, spans, (msgs_sub, sentinels, comp_res, tok_delta)

    def notify_turn_finished(self, orig_messages, assistant_msg, tools, tkw):
        """Record the latest authoritative state of this conversation's session."""
        if not self.compaction_config.background_enabled():
            return
        full_msgs = normalize_messages(list(orig_messages) + [assistant_msg])
        key = self.compactor.session_key_for(full_msgs, tools)
        if key is None:
            return
        with self._bg_state_lock:
            self._convo_rev += 1
            rec = self._latest_convos.get(key)
            if rec is None:
                rec = {"messages": [], "tools": None, "tkw": {}, "revision": 0}
                self._latest_convos[key] = rec
            rec["messages"] = full_msgs
            rec["tools"] = tools
            rec["tkw"] = dict(tkw)
            rec["revision"] = self._convo_rev
            self._latest_convos.move_to_end(key)
            while len(self._latest_convos) > BG_MAX_SESSIONS:
                self._latest_convos.popitem(last=False)
        self._bg_event.set()

    def _abandon_bg_candidate(self, e):
        if e.p is None:  # nothing to clean up on a dead worker
            return
        if e.live_owner == "candidate":
            e.ensure_active_live()
        e.call(op="free_snapshot", slot=CAND_SLOT)
        e.call(op="free_snapshot", slot=FG_SAVE_SLOT)
        e.fg_saved_tokens = None

    def _drop_stale_bg_candidate(self, reason):
        """Drop candidate and promotion metadata without touching a failed worker."""
        with self._bg_state_lock:
            self._bg_candidate = None
            self._bg_promoted_info = None
        sys.stderr.write(f"bg_compact: dropped candidate ({reason})\n")

    def _bg_compaction_loop(self):
        """Opportunistic, resumable background candidate prefill loop (Phase 3)."""
        e = self.engine
        bg_chunk = self.compaction_config.bg_chunk
        while not self._bg_stop:
            self._bg_event.wait(timeout=1.0)
            self._bg_event.clear()
            while not self._bg_stop:
                # Never respawn from here: recovery belongs to the next request.
                if e.p is None:
                    break
                if e.fg_waiting > 0:
                    break
                avail_mib = _mem_available_mib()
                if avail_mib is not None and avail_mib < self.compaction_config.min_free_mib:
                    with self._bg_state_lock:
                        had_cand = self._bg_candidate is not None
                        self._bg_candidate = None
                    if had_cand:
                        with e.lock:
                            self._abandon_bg_candidate(e)
                        sys.stderr.write(f"bg_compact: paused due to low MemAvailable ({avail_mib:.0f} MiB)\n")
                    break

                with self._bg_state_lock:
                    convos = dict(self._latest_convos)
                    cand = self._bg_candidate
                if not convos:
                    break

                # Resume/update the active candidate for its own session, or pick
                # the most recently updated session that still warrants one.
                need_abandon = False
                latest = None
                plan = None
                if cand is not None:
                    latest = convos.get(cand["session_key"])
                    if latest is None:
                        need_abandon = True
                else:
                    for key in reversed(list(convos)):
                        rec = convos[key]
                        with self._compaction_lock:
                            plan = self.compactor.plan_candidate(
                                rec["messages"], tools=rec["tools"], allow_last_turn=True
                            )
                        if plan is not None:
                            latest = rec
                            break

                if cand is None and latest is None:
                    break
                if need_abandon:
                    pass
                elif cand is None:
                    _, keys, spans, _, _ = self._render_and_encode(
                        plan.compacted_messages, latest["tools"], latest["tkw"], add_generation_prompt=False
                    )
                    if len(keys) >= e.capacity:
                        break
                    cand = {
                        "session_key": plan.session_key,
                        "target_turn_hashes": plan.target_turn_hashes,
                        "pos": 0,
                        "tokens": keys,
                        "images": spans,
                        "revision": latest["revision"],
                        "bg_tokens_fed": 0,
                        "generation": e.generation,
                    }
                    with self._bg_state_lock:
                        self._bg_candidate = cand
                    sys.stderr.write(
                        f"bg_compact: planned candidate@{len(keys)} "
                        f"(orig~={plan.original_est_tokens}, turns={plan.target_k})\n"
                    )
                elif cand["revision"] != latest["revision"]:
                    with self._compaction_lock:
                        eff_msgs = self.compactor.render_for_candidate(
                            latest["messages"], cand["target_turn_hashes"], tools=latest["tools"]
                        )
                    if eff_msgs is None:
                        need_abandon = True
                    else:
                        _, keys, spans, _, _ = self._render_and_encode(
                            eff_msgs, latest["tools"], latest["tkw"], add_generation_prompt=False
                        )
                        if len(keys) >= e.capacity:
                            need_abandon = True
                        else:
                            old_pos = cand["pos"]
                            if old_pos > len(keys) or keys[:old_pos] != cand["tokens"][:old_pos]:
                                cand["pos"] = 0
                            cand["tokens"] = keys
                            cand["images"] = spans
                            cand["revision"] = latest["revision"]
                            sys.stderr.write(
                                f"bg_compact: catchup candidate@{len(keys)} (pos={cand['pos']})\n"
                            )

                if need_abandon:
                    with self._bg_state_lock:
                        self._bg_candidate = None
                    with e.lock:
                        self._abandon_bg_candidate(e)
                    sys.stderr.write("bg_compact: abandoned diverged candidate\n")
                    continue

                # Run preemptible prefill slices under Engine.lock while idle.
                if e.fg_waiting > 0:
                    break
                promoted = False
                with e.lock:
                    if e.fg_waiting > 0:
                        break
                    if e.p is None:  # retired while we waited for the lock
                        break
                    if cand["generation"] != e.generation:
                        # The worker that prefilled this candidate is gone.
                        self._drop_stale_bg_candidate("worker generation changed")
                        continue
                    if e.live_owner == "active" and e.fg_saved_tokens != e.tokens and len(e.tokens) > 0:
                        e.call(op="snapshot", slot=FG_SAVE_SLOT, kv=True)
                        e.fg_saved_tokens = list(e.tokens)

                    toks = cand["tokens"]
                    imgs = cand["images"]
                    if e.live_owner != "candidate":
                        if cand["pos"] > 0:
                            res = e.call(op="restore", slot=CAND_SLOT)
                            if not res.get("ok"):
                                cand["pos"] = 0
                        if cand["pos"] == 0:
                            best_len, best_slot = 0, None
                            for slot, rec in e.pinned.items():
                                ptoks = rec["tokens"]
                                n = len(ptoks)
                                if n < len(toks) and n > best_len and toks[:n] == ptoks:
                                    best_len, best_slot = n, slot
                            if best_slot is not None:
                                e.call(op="restore", slot=best_slot)
                                cand["pos"] = best_len
                            else:
                                e.call(op="reset")
                                cand["pos"] = 0
                        e.live_owner = "candidate"

                    while not self._bg_stop and cand["pos"] < len(toks):
                        if e.fg_waiting > 0:
                            break
                        with self._bg_state_lock:
                            rec = self._latest_convos.get(cand["session_key"])
                            if rec is None or rec["revision"] != cand["revision"]:
                                break
                        avail_now = _mem_available_mib()
                        if avail_now is not None and avail_now < self.compaction_config.min_free_mib:
                            break
                        start = cand["pos"]
                        end = min(len(toks), start + bg_chunk)
                        for im in imgs or ():
                            s0 = im["offset"]
                            s1 = s0 + im["n_vis"]
                            if s0 < end < s1:
                                end = s1
                        e._feed_slice(toks, start, end, images=imgs)
                        cand["bg_tokens_fed"] += end - start
                        cand["pos"] = end

                    with self._bg_state_lock:
                        rec = self._latest_convos.get(cand["session_key"])
                        cur_rev = rec["revision"] if rec is not None else None
                        fg_wait = e.fg_waiting

                    if cand["pos"] == len(toks) and cur_rev == cand["revision"] and fg_wait == 0:
                        e.tokens = list(toks)
                        e.live_owner = "active"
                        e.active = {}
                        e.fg_saved_tokens = None
                        e.call(op="free_snapshot", slot=CAND_SLOT)
                        e.call(op="free_snapshot", slot=FG_SAVE_SLOT)
                        with self._compaction_lock:
                            self.compactor.promote_candidate(cand["session_key"], cand["target_turn_hashes"])
                        with self._bg_state_lock:
                            self._bg_promoted_info = {
                                "session_key": cand["session_key"],
                                "bg_tokens": cand["bg_tokens_fed"],
                            }
                            self._bg_candidate = None
                        promoted = True
                        sys.stderr.write(
                            f"bg_compact: promoted candidate@{len(toks)} "
                            f"(turns={len(cand['target_turn_hashes'])}, bg_fed={cand['bg_tokens_fed']})\n"
                        )
                    else:
                        e.call(op="snapshot", slot=CAND_SLOT, kv=True)
                        sys.stderr.write(
                            f"bg_compact: paused candidate@{cand['pos']}/{len(toks)} "
                            f"(fg_wait={fg_wait}, rev={cur_rev}/{cand['revision']})\n"
                        )

                if promoted:
                    break
                time.sleep(0.01)

    def _bg_compaction_thread(self):
        """Restart the background loop after a worker fault; drops stale state."""
        while not self._bg_stop:
            try:
                self._bg_compaction_loop()
                return
            except (WorkerFailure, WorkerInputError) as exc:
                self._drop_stale_bg_candidate(f"worker failure: {exc}")

    def render(self, body, ephemeral=False):
        prompt, _, _, _ = self.prepare_chat(body, ephemeral=ephemeral)
        return prompt

    def sampling(self, body):
        def num(key, default, cast=float):
            v = body.get(key)
            return default if v is None else cast(v)

        top_k = num("top_k", 20, int)
        if top_k < 0:
            raise ValueError("top_k must be >= 0")
        rep = num("repetition_penalty", 1.0)
        if not (rep > 0.0):
            raise ValueError("repetition_penalty must be > 0")
        s = {
            "temperature": num("temperature", 0.6),
            "top_p": num("top_p", 0.95),
            "top_k": top_k,
            "min_p": num("min_p", 0.0),
            "presence_penalty": num("presence_penalty", 0.0),
            "repetition_penalty": rep,
        }
        if body.get("seed") is not None:
            s["seed"] = int(body["seed"])
        return s

    def compute_splits(self, body, ids, prep_ctx=None):
        """Return (split, sys_split, query_split) token boundaries for prefix caching."""
        if prep_ctx is not None:
            msgs, sentinels = prep_ctx[0], prep_ctx[1]
        else:
            msgs = normalize_messages(body["messages"])
            sentinels = {}
        tools = body.get("tools")
        kwargs = self.template_kwargs(body)
        preserve = kwargs.pop("preserve_thinking", True) if self.is_inkling else True
        if self.is_inkling and not preserve:
            msgs = [{k: v for k, v in m.items() if k != "reasoning_content"} if m.get("role") == "assistant" else m
                    for m in msgs]

        split = None
        try:
            base = self.template.render(messages=msgs, tools=tools, add_generation_prompt=False, **kwargs)
            b, _ = self._encode_with_sentinels(base, sentinels)
            if len(b) < len(ids) and ids[:len(b)] == b:
                split = len(b)
            elif self.is_inkling and len(b) == len(ids):
                split = len(b)
        except Exception:
            pass

        sys_split = None
        try:
            first_non_sys = 0
            while first_non_sys < len(msgs) and msgs[first_non_sys].get("role") in ("system", "developer"):
                first_non_sys += 1
            if first_non_sys > 0 or tools:
                sentinel = "__SHIFTER_SYS_SPLIT__"
                probe = self.template.render(
                    messages=msgs[:first_non_sys] + [{"role": "user", "content": sentinel}],
                    tools=tools, add_generation_prompt=False, **kwargs,
                )
                marker = ("<|message_user|><|content_text|>" if self.is_inkling else "<|im_start|>user\n") + sentinel
                idx = probe.rfind(marker)
                if idx > 0:
                    s, _ = self._encode_with_sentinels(probe[:idx], sentinels)
                    if 0 < len(s) < len(ids) and ids[:len(s)] == s:
                        sys_split = len(s)
        except Exception:
            pass

        query_split = None
        try:
            last_q = -1
            for i in range(len(msgs) - 1, -1, -1):
                if msgs[i].get("role") == "user":
                    c = msgs[i].get("content")
                    if isinstance(c, str) and c.strip().startswith("<tool_response>") and c.strip().endswith("</tool_response>"):
                        continue
                    last_q = i
                    break
            if 0 <= last_q < len(msgs) - 1:
                q_str = self.template.render(messages=msgs[:last_q + 1], tools=tools,
                                             add_generation_prompt=False, **kwargs)
                q, _ = self._encode_with_sentinels(q_str, sentinels)
                if 0 < len(q) < len(ids) and ids[:len(q)] == q:
                    query_split = len(q)
        except Exception:
            pass

        preuser_split = None
        try:
            if len(msgs) > 1:
                pre_str = self.template.render(messages=msgs[:-1], tools=tools,
                                               add_generation_prompt=False, **kwargs)
                p, _ = self._encode_with_sentinels(pre_str, sentinels)
                if 0 < len(p) < len(ids) and ids[:len(p)] == p:
                    preuser_split = len(p)
        except Exception:
            pass

        return split, sys_split, query_split, preuser_split

    def run(self, prompt_ids, body, split=None, sys_split=None, query_split=None, ephemeral=False,
            skip_special_tokens=None, on_progress=None, images=None, comp_ctx=None,
            reasoning_budget=None, serial=None, preuser_split=None):
        """Yield (delta_text, finish) pieces; holds the engine lock throughout.

        reasoning_budget is None or (remaining_tokens, close_token_id); while it is
        active, consumed samples are charged and the close token is forced at zero."""
        if skip_special_tokens is None:
            skip_special_tokens = not (self.is_inkling or self.is_qwen4)
        max_tokens = int(body.get("max_completion_tokens") or body.get("max_tokens") or 4096)
        stops = body.get("stop") or []
        if isinstance(stops, str):
            stops = [stops]
        e = self.engine
        budget = None
        close_text = "</think" + ">"
        if reasoning_budget is not None and not ephemeral:
            left, close_id = reasoning_budget
            budget = {"active": True, "left": int(left)}

            def force_token():
                return close_id if budget["active"] and budget["left"] <= 0 else None
        with e.lock:
            t0 = time.time()
            limit = min(max_tokens, e.capacity - len(prompt_ids) - 1)
            if ephemeral:
                fed = len(prompt_ids)
                gen = e.run_ephemeral(prompt_ids, limit, self.sampling(body),
                                      allow_spec=not stops, progress_cb=on_progress, images=images)
                t1 = None
            else:
                fed = e.prepare(prompt_ids, split=split, sys_split=sys_split,
                                query_split=query_split, preuser_split=preuser_split,
                                progress_cb=on_progress, images=images,
                                preempted=(lambda: e.fg_serial != serial) if serial is not None else None)
                t1 = time.time()
                gen = e.generate(limit, self.sampling(body), allow_spec=not stops,
                                 reasoning_budget=force_token if budget is not None else None,
                                 budget_active=(lambda: budget["active"]) if budget is not None else None,
                                 budget_left=(lambda: budget["left"]) if budget is not None else None,
                                 grammar=self.tool_grammar(body, prompt_ids))
            out, text, finish = [], "", "length"
            # Incremental detokenization over a short window (prefix/read offsets).
            pre, rd = 0, 0
            clean = False  # False => the consumer vanished mid-decode (client gone)
            try:
                for item in gen:
                    if serial is not None and e.fg_serial != serial:
                        finish = None  # superseded by a newer request; handler stops quietly
                        break
                    tok, consumed = item if budget is not None else (item, True)
                    if t1 is None:
                        t1 = time.time()
                    if tok in self.eos:
                        finish = "stop"
                        clean = True
                        break
                    if not consumed:
                        break
                    out.append(tok)
                    canonical_close = budget is not None and budget["active"] and tok == close_id
                    if budget is not None and budget["active"] and not canonical_close:
                        budget["left"] -= 1
                    prev = self.tok.decode(out[pre:rd], skip_special_tokens=skip_special_tokens)
                    cur = self.tok.decode(out[pre:], skip_special_tokens=skip_special_tokens)
                    delta = cur[len(prev):]
                    if canonical_close:
                        # Flush buffered bytes at the committed close before resuming answer decoding.
                        if not cur.startswith(prev) or not delta.endswith(close_text):
                            delta = self.tok.decode(out[rd:-1], skip_special_tokens=skip_special_tokens) + close_text
                        pre = rd = len(out)
                        budget["active"] = False
                    else:
                        if not delta or cur.endswith("\ufffd"):
                            continue
                        pre, rd = rd, len(out)
                    full = text + delta
                    cut = min((full.find(s, max(0, len(text) - len(s))) for s in stops if s in full), default=-1)
                    if cut >= 0:
                        yield full[len(text):cut], None
                        finish = "stop"
                        clean = True
                        break
                    if budget is not None and budget["active"] and (
                            close_text in full[max(0, len(text) - len(close_text) + 1):]):
                        budget["active"] = False
                    yield delta, None
                    text = full
                else:
                    clean = True
            finally:
                gen.close()
                if not clean and not ephemeral:
                    # Rewind past the discarded partial answer so the live prefix
                    # cache still matches the next request for this conversation.
                    try:
                        e.rollback_to_prompt()
                    except Exception:
                        pass  # engine already failed; nothing sane to roll back to
            if t1 is None:
                t1 = time.time()
            decode_s = max(1e-6, time.time() - t1)
            rounds, acc, dr = e.last_spec
            spec_str = f", spec {len(out)/rounds:.2f}/rnd ({acc}/{dr})" if rounds and dr else ""
            eff_prompt_tokens = len(prompt_ids)
            comp_res, tok_delta = comp_ctx if comp_ctx is not None else (None, 0)
            orig_prompt_tokens = eff_prompt_tokens + (tok_delta if comp_res and comp_res.applied else 0)
            comp_meta = None
            if comp_res is not None and self.compaction_config.enabled():
                bg_toks = 0
                if self.compaction_config.background_enabled():
                    with self._bg_state_lock:
                        pinfo = self._bg_promoted_info
                        if pinfo is not None and (not comp_res.session_key or pinfo["session_key"] == comp_res.session_key):
                            bg_toks = pinfo["bg_tokens"]
                            self._bg_promoted_info = None
                comp_meta = comp_res.to_metadata(
                    original_prompt_tokens=orig_prompt_tokens,
                    effective_prompt_tokens=eff_prompt_tokens,
                    cached_tokens=e.last_cached_tokens,
                    newly_prefilled_tokens=fed,
                    background_compaction_tokens=bg_toks,
                )
            self.stats = {"prompt_tokens": eff_prompt_tokens,
                          "original_prompt_tokens": orig_prompt_tokens,
                          "effective_prompt_tokens": eff_prompt_tokens,
                          "cached_tokens": e.last_cached_tokens,
                          "prefilled": fed,
                          "cache": e.last_cache,
                          "completion_tokens": len(out), "prefill_s": t1 - t0,
                          "decode_s": decode_s,
                          "tok_s": len(out) / decode_s if len(out) else 0.0,
                          "spec_str": spec_str,
                          "compaction": comp_meta}
            yield "", finish


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    model: Model = None
    _stream_started = False
    _stream_done = False
    _stream_open = False   # a chunked response is in progress
    _responded = False     # a complete response (stream or JSON) was already sent

    def log_message(self, fmt, *a):
        sys.stderr.write("%s %s\n" % (self.address_string(), fmt % a))

    def send_json(self, code, obj):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)
        self._responded = True

    def _send_error(self, code, message, type_):
        """Answer a failed request: JSON, or an SSE error event plus the
        terminating chunk when a chunked stream is already in progress."""
        obj = {"error": {"message": message, "type": type_}}
        if self._stream_open:
            # A second status line would corrupt the chunked body already sent.
            self._stream_open = False
            self._stream_done = True
            self._responded = True
            try:
                self.sse(obj)
                self.wfile.write(b"0\r\n\r\n")  # terminating chunk, no [DONE] sentinel
                self.wfile.flush()
            except (ClientGone, OSError):
                pass  # the client is gone; nobody is left to tell
        elif not self._responded and not self._stream_done:
            try:
                self.send_json(code, obj)
            except OSError:
                pass  # the client is gone; nobody is left to tell
        else:
            sys.stderr.write("chat: error after the response was already sent\n")

    def do_GET(self):
        if self.path.rstrip("/") == "/v1/models":
            # max_model_len (as vLLM gives it): the longest conversation the
            # server takes, its --capacity, so a client can size its own limit.
            self.send_json(200, {"object": "list", "data": [
                {"id": self.model.name, "object": "model", "owned_by": "local",
                 "max_model_len": self.model.engine.capacity}]})
        elif self.path.rstrip("/") in ("/health", ""):
            self.send_json(200, {"status": "ok"})
        else:
            self.send_json(404, {"error": {"message": "not found"}})

    def do_POST(self):
        self._stream_started = False
        self._stream_done = False
        self._stream_open = False
        self._responded = False
        try:
            n = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(n) or b"{}")
            if self.path.rstrip("/") == "/v1/chat/completions":
                self.chat(body)
            elif self.path.rstrip("/") == "/v1/completions":
                self.completion(body)
            else:
                self.send_json(404, {"error": {"message": "not found"}})
        except Preempted:
            # Answer the superseded request (an SSE error event if its stream is
            # open) so its client does not wait on a keep-alive connection.
            sys.stderr.write("chat: preempted by a newer request\n")
            self._send_error(409, "request superseded by a newer request", "request_superseded")
        except ClientGone:
            # Client switched sessions/reloaded mid-stream; generation stops and the
            # engine is rolled back to the prompt state, so nothing to report.
            sys.stderr.write("chat: client disconnected mid-stream\n")
        except (BrokenPipeError, ConnectionError):
            pass  # client hung up; the connection is gone, nothing left to report
        except (ValueError, KeyError, TypeError) as e:
            self._send_error(400, str(e), "invalid_request_error")
        except Exception as e:  # engine failure or any other server fault
            self._send_error(500, str(e), "server_error")

    def sse(self, obj):
        data = ("data: " + json.dumps(obj, ensure_ascii=False) + "\n\n").encode()
        try:
            self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
            self.wfile.flush()
        except OSError as e:
            raise ClientGone from e

    def start_stream(self):
        self._stream_open = True
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        self._stream_started = True

    def end_stream(self):
        self._stream_open = False
        self._stream_done = True
        self._responded = True
        try:
            self.wfile.write(b"e\r\ndata: [DONE]\n\n\r\n0\r\n\r\n")
            self.wfile.flush()
        except OSError as e:
            raise ClientGone from e

    def _build_usage(self, m, reasoning_text):
        eff_toks = m.stats["effective_prompt_tokens"]
        orig_toks = m.stats["original_prompt_tokens"]
        report_eff = m.compaction_config.report_effective_usage
        prompt_toks = eff_toks if report_eff else orig_toks
        comp_toks = m.stats["completion_tokens"]
        r_clean = (reasoning_text or "").strip("\n")
        reasoning_toks = m._count_text_tokens(r_clean) if r_clean else 0
        usage = {
            "prompt_tokens": prompt_toks,
            "completion_tokens": comp_toks,
            "total_tokens": prompt_toks + comp_toks,
            "prompt_tokens_details": {"cached_tokens": m.stats["cached_tokens"]},
            "completion_tokens_details": {"reasoning_tokens": reasoning_toks},
        }
        if m.stats.get("compaction") is not None:
            usage["shifter_compaction"] = m.stats["compaction"]
        return usage

    def chat(self, body):
        m = self.model
        ephemeral = is_ephemeral_request(body)
        serial = m.engine.begin_fg_wait() if not ephemeral else None
        try:
            # Only with --preempt does a newer request stop this one; otherwise
            # requests queue as before (several clients may share the server).
            self._chat_locked(body, ephemeral, serial if m.engine.preempt else None)
        finally:
            if not ephemeral:
                m.engine.end_fg_wait()

    def _chat_locked(self, body, ephemeral, serial=None):
        m = self.model
        cap = m.chat_reasoning_budget(body, ephemeral)
        tkw = m.template_kwargs(body, ephemeral=ephemeral) if cap >= 0 else None
        prompt, ids, images, prep_ctx = m.prepare_chat(body, ephemeral=ephemeral, tkw=tkw)
        budget = None
        if cap >= 0:
            close_token = m.reasoning_close_token(prompt, ids, tkw)
            if close_token is not None:
                budget = (cap, close_token)
        comp_ctx = (prep_ctx[2], prep_ctx[3])
        thinking = prompt.endswith(("<think>\n", "<think>"))
        cid, created = "chatcmpl-" + uuid.uuid4().hex, int(time.time())
        base = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": m.name}
        stream = bool(body.get("stream"))
        stream_opts = body.get("stream_options") if isinstance(body.get("stream_options"), dict) else {}
        send_prefill = (
            stream
            and body.get("prefill_progress") is not False
            and stream_opts.get("include_prefill") is not False
        )
        if stream:
            self.start_stream()
            self.sse(dict(base, choices=[{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]))
        on_progress = (
            (lambda info: self.sse(dict(base, choices=[{"index": 0, "delta": {}, "finish_reason": None}], prefill=info)))
            if send_prefill else None
        )
        text, in_think, held, sent_content, finish = "", thinking, "", "", None
        if ephemeral:
            split = sys_split = query_split = preuser_split = None
        else:
            split, sys_split, query_split, preuser_split = m.compute_splits(body, ids, prep_ctx=prep_ctx)
        if m.is_inkling:
            init_mode = "text" if prompt.endswith("<|message_model|><|content_text|>") else "idle"
            ip = InklingParser(initial_mode=init_mode)
            for delta, fin in m.run(ids, body, split=split, sys_split=sys_split,
                                    query_split=query_split, preuser_split=preuser_split,
                                    serial=serial, ephemeral=ephemeral,
                                    on_progress=on_progress, images=images, comp_ctx=comp_ctx):
                if fin:
                    finish = fin
                if delta:
                    for kind, piece in ip.feed(delta):
                        if stream and piece:
                            field = "reasoning_content" if kind == "reasoning" else "content"
                            self.sse(dict(base, choices=[{"index": 0, "delta": {field: piece}, "finish_reason": None}]))
            if finish is None:
                raise Preempted
            for kind, piece in ip.finalize():
                if stream and piece:
                    field = "reasoning_content" if kind == "reasoning" else "content"
                    self.sse(dict(base, choices=[{"index": 0, "delta": {field: piece}, "finish_reason": None}]))
            reasoning = ip.reasoning
            content = ip.content
            calls = ip.calls
            if calls:
                finish = "tool_calls"
            usage = self._build_usage(m, reasoning)
            sys.stderr.write("chat: %(prompt_tokens)d prompt (%(prefilled)d prefilled, %(prefill_s).2f s, %(cache)s), "
                             "%(completion_tokens)d out (%(decode_s).2f s, %(tok_s).1f tok/s%(spec_str)s)\n" % m.stats)
            if stream:
                if calls:
                    self.sse(dict(base, choices=[{"index": 0, "delta": {"tool_calls": [
                        dict(c, index=i) for i, c in enumerate(calls)]}, "finish_reason": None}]))
                self.sse(dict(base, choices=[{"index": 0, "delta": {}, "finish_reason": finish}], usage=usage))
                self.end_stream()
                if not ephemeral:
                    msg = {"role": "assistant", "content": content}
                    if reasoning:
                        msg["reasoning_content"] = reasoning.strip("\n")
                    if calls:
                        msg["tool_calls"] = calls
                    m.notify_turn_finished(body["messages"], msg, body.get("tools"), m.template_kwargs(body, ephemeral=False))
                return
            msg = {"role": "assistant", "content": content}
            if reasoning:
                msg["reasoning_content"] = reasoning.strip("\n")
            if calls:
                msg["tool_calls"] = calls
            self.send_json(200, {"id": cid, "object": "chat.completion", "created": created, "model": m.name,
                                 "choices": [{"index": 0, "message": msg, "finish_reason": finish}], "usage": usage})
            if not ephemeral:
                m.notify_turn_finished(body["messages"], msg, body.get("tools"), m.template_kwargs(body, ephemeral=False))
            return
        for delta, fin in m.run(ids, body, split=split, sys_split=sys_split,
                                query_split=query_split, preuser_split=preuser_split,
                                serial=serial, ephemeral=ephemeral,
                                on_progress=on_progress, images=images, comp_ctx=comp_ctx,
                                reasoning_budget=budget):
            text += delta
            if fin:
                finish = fin
            if not stream or not delta:
                continue
            held += delta
            if in_think:
                if "</think>" in held:
                    r, held = held.split("</think>", 1)
                    if r:
                        self.sse(dict(base, choices=[{"index": 0, "delta": {"reasoning_content": r}, "finish_reason": None}]))
                    in_think, held = False, held.lstrip("\n")
                elif not "</think>".startswith(held[-8:].lstrip()) or len(held) > 16:
                    keep = 8
                    r, held = held[:-keep], held[-keep:]
                    if r:
                        self.sse(dict(base, choices=[{"index": 0, "delta": {"reasoning_content": r}, "finish_reason": None}]))
            if not in_think and held:
                if not sent_content:
                    held = held.lstrip("\n")
                    if not held:
                        continue
                if "<tool_call>" in text.split("</think>")[-1]:
                    continue  # tool calls are sent whole at the end
                safe = held if "<" not in held[-12:] else held[:held.rfind("<")]
                if safe:
                    self.sse(dict(base, choices=[{"index": 0, "delta": {"content": safe}, "finish_reason": None}]))
                    sent_content += safe
                    held = held[len(safe):]
        if finish is None:
            raise Preempted
        reasoning, content = "", text
        if thinking:
            if "</think>" in text:
                reasoning, content = text.split("</think>", 1)
            else:
                reasoning, content = text, ""
        content, calls = parse_tool_calls(content.strip("\n"), body.get("tools"))
        if calls:
            finish = "tool_calls"
        usage = self._build_usage(m, reasoning)
        if m.stats.get("compaction"):
            cm = m.stats["compaction"]
            comp_note = (f", compact orig={cm['original_prompt_tokens']} eff={cm['effective_prompt_tokens']} "
                         f"turns={cm['compacted_turns']}/{cm['completed_turns']} masked={cm['masked_tool_outputs']}")
        else:
            comp_note = ""
        sys.stderr.write(("chat: %(prompt_tokens)d prompt (%(prefilled)d prefilled, %(prefill_s).2f s, %(cache)s), "
                          "%(completion_tokens)d out (%(decode_s).2f s, %(tok_s).1f tok/s%(spec_str)s)" % m.stats)
                         + comp_note + "\n")
        if stream:
            if held and not in_think and not calls:
                if not sent_content:
                    held = held.lstrip("\n")
                if held:
                    self.sse(dict(base, choices=[{"index": 0, "delta": {"content": held}, "finish_reason": None}]))
            elif in_think and held:
                self.sse(dict(base, choices=[{"index": 0, "delta": {"reasoning_content": held}, "finish_reason": None}]))
            if calls:
                if content:
                    if content.startswith(sent_content):
                        rem = content[len(sent_content):]
                    elif sent_content.rstrip() == content.rstrip():
                        rem = ""
                    else:
                        rem = "" if sent_content else content
                    if rem:
                        self.sse(dict(base, choices=[{"index": 0, "delta": {"content": rem}, "finish_reason": None}]))
                self.sse(dict(base, choices=[{"index": 0, "delta": {"tool_calls": [
                    dict(c, index=i) for i, c in enumerate(calls)]}, "finish_reason": None}]))
            self.sse(dict(base, choices=[{"index": 0, "delta": {}, "finish_reason": finish}], usage=usage))
            self.end_stream()
            if not ephemeral:
                msg = {"role": "assistant", "content": content}
                if reasoning:
                    msg["reasoning_content"] = reasoning.strip("\n")
                if calls:
                    msg["tool_calls"] = calls
                m.notify_turn_finished(body["messages"], msg, body.get("tools"), m.template_kwargs(body, ephemeral=False))
            return
        msg = {"role": "assistant", "content": content}
        if reasoning:
            msg["reasoning_content"] = reasoning.strip("\n")
        if calls:
            msg["tool_calls"] = calls
        self.send_json(200, {"id": cid, "object": "chat.completion", "created": created, "model": m.name,
                             "choices": [{"index": 0, "message": msg, "finish_reason": finish}], "usage": usage})
        if not ephemeral:
            m.notify_turn_finished(body["messages"], msg, body.get("tools"), m.template_kwargs(body, ephemeral=False))

    def completion(self, body):
        m = self.model
        prompt = body["prompt"]
        ids = m.tok.encode(prompt, add_special_tokens=False).ids
        text, finish = "", None
        for delta, fin in m.run(ids, body, skip_special_tokens=True):
            text += delta
            finish = fin or finish
        self.send_json(200, {"id": "cmpl-" + uuid.uuid4().hex, "object": "text_completion",
                             "created": int(time.time()), "model": m.name,
                             "choices": [{"index": 0, "text": text, "finish_reason": finish}],
                             "usage": {"prompt_tokens": len(ids), "completion_tokens": m.stats["completion_tokens"]}})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(HERE, "models/Qwen3.6-35B-A3B-SQ4.gguf"))
    ap.add_argument("--draft", default="",
                    help="Optional DSpark drafter GGUF (e.g. models/inkling2/Inkling-2-Mini-DSpark.gguf)")
    ap.add_argument("--engram", default="",
                    help="Optional PLE engram GGUF for Qwen4 (auto-detected next to --model if omitted)")
    ap.add_argument("--mmproj", default="",
                    help="Optional vision mmproj GGUF for Qwen4 (auto-detected next to --model; pass 'none' to disable)")
    ap.add_argument("--image-max-tokens", type=int, default=DEFAULT_IMAGE_MAX_TOKENS,
                    help="Max visual tokens per image before resizing (default: 4096)")
    ap.add_argument("--engine", default=os.path.join(HERE, "build/engine"))
    ap.add_argument("--name", default=None,
                    help="Model id reported by /v1/models (default: inferred from checkpoint)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--capacity", type=int, default=204800)
    ap.add_argument("--cache-dir", default=DEFAULT_CACHE_DIR,
                    help="Directory for persisted system-prompt KV caches (empty to disable)")
    ap.add_argument("--reasoning-budget", type=int, default=-1,
                    help="Limit generated reasoning tokens on Qwen4 chat requests (-1 is unlimited)")
    ap.add_argument("--session-slots", type=int, default=0,
                    help="Conversations kept parked in GPU snapshots when another one takes over the engine, "
                         "so clients alternating between chats do not prefill them again (default 0: off)")
    ap.add_argument("--session-max-tokens", type=int, default=32768,
                    help="Do not park conversations longer than this (each parked one holds a KV copy)")
    ap.add_argument("--worker-stall-timeout", type=float, default=0.0,
                    help="Kill and restart the engine worker after this many seconds without any reply "
                         "or progress while a request is pending (default 0: off)")
    ap.add_argument("--no-thinking", action="store_true",
                    help="Default thinking off when requests do not set enable_thinking or reasoning_effort")
    ap.add_argument("--no-preserve-thinking", action="store_true",
                    help="Strip <think> blocks from earlier turns (default keeps them for KV cache reuse)")
    ap.add_argument("--no-tool-grammar", dest="tool_grammar", action="store_false",
                    help="Do not constrain tool calls to the template's Qwen XML form (parse them as written)")
    ap.add_argument("--preempt", action="store_true",
                    help="A newer chat request stops the one in flight (prefill or decode) instead of "
                         "queueing behind it; the stopped request gets a request_superseded error. "
                         "Meant for one interactive user whose client does not close abandoned streams")
    ap.add_argument("--preempt-chunk", type=int, default=FEED_CHUNK,
                    help="Tokens per engine feed call while --preempt is on (default 4096). "
                         "Trade-off: cancel wait is roughly N divided by prefill speed (4096 ~= 7 s "
                         "at ~650 tok/s), while each extra feed call costs ~5-10%% prefill throughput "
                         "on iGPUs; prefer a larger N (e.g. 8192) when long prefills are much more "
                         "common than cancels")
    ap.add_argument("--spec-k", type=int, default=None,
                    help="Speculative draft tokens per step (0 to disable; defaults to 7 with --draft, else 3)")
    ap.add_argument("--mtp-vocab", type=int, default=None,
                    help="Draft shortlist vocabulary size (0 for full vocab; defaults to 0 with --draft, else 65536)")
    ap.add_argument("--compaction", choices=("off", "mask", "bg_mask"), default="off",
                    help="Transparent server-side context compaction mode (default: off)")
    ap.add_argument("--compact-start-tokens", type=int, default=DEFAULT_START_TOKENS,
                    help="Effective prompt token threshold to trigger compaction (default: 24576)")
    ap.add_argument("--compact-target-tokens", type=int, default=DEFAULT_TARGET_TOKENS,
                    help="Target effective prompt tokens after compaction (default: 16384)")
    ap.add_argument("--compact-protect-tokens", type=int, default=DEFAULT_PROTECT_TOKENS,
                    help="Minimum recent tokens protected verbatim at turn boundaries (default: 12288)")
    ap.add_argument("--compact-min-savings", type=int, default=DEFAULT_MIN_SAVINGS,
                    help="Minimum estimated token reduction required before compacting (default: 2048)")
    ap.add_argument("--compact-min-tool-tokens", type=int, default=DEFAULT_MIN_TOOL_TOKENS,
                    help="Minimum tool output size in tokens eligible for masking (default: 128)")
    ap.add_argument("--compact-mask-reasoning", action="store_true",
                    help="Also strip historical reasoning_content inside compacted turns")
    ap.add_argument("--compact-bg-chunk", type=int, default=DEFAULT_BG_CHUNK,
                    help="Tokens per preemptible background prefill slice in bg_mask mode (default: 512)")
    ap.add_argument("--compact-bg-start-tokens", type=int, default=0,
                    help="Effective tokens to start background candidate prefill (default: auto)")
    ap.add_argument("--compact-min-free-mib", type=int, default=DEFAULT_MIN_FREE_MIB,
                    help="Minimum MemAvailable MiB required for background candidate state (default: 4096)")
    ap.add_argument("--report-effective-usage", action="store_true",
                    help="Report post-compaction effective tokens in OpenAI usage.prompt_tokens")
    args = ap.parse_args()
    if args.reasoning_budget < -1:
        ap.error("--reasoning-budget must be >= -1")
    try:
        os.nice(10)
    except OSError:
        pass
    sys.stderr.write(f"starting server on {_http_url(args.host, args.port)} (loading model)\n")
    sys.stderr.flush()
    tLoad = time.time()
    Handler.model = Model(args)
    loadSec = time.time() - tLoad
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    url = _http_url(args.host, srv.server_address[1])
    sys.stderr.write(f"serving {Handler.model.name} on {url} (port {srv.server_address[1]}) in {loadSec:.1f} s\n")
    sys.stderr.flush()
    srv.serve_forever()


if __name__ == "__main__":
    main()
