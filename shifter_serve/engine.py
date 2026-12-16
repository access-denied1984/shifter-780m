"""Worker-process engine, its cache identity and the worker protocol."""

import base64
import hashlib
import json
import os
import subprocess
import sys
import threading
import time


QWEN_EOS = (248046, 248044)     # <|im_end|>, <|endoftext|>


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
DEFAULT_CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "shifter-780m")


class ClientGone(Exception):
    """The HTTP client closed the connection mid-response (session switch, reload)."""


class Preempted(Exception):
    """A newer foreground request arrived; this one is no longer wanted."""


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
