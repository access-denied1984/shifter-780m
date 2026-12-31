"""Worker-process engine, its cache identity and the worker protocol."""

import base64
import contextlib
import glob
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
import zlib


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
SESSION_MIN_FREE_MIB = 256  # emergency floor only: the KV budget (--kv-budget) is what limits parking
MAX_KEPT = 4  # conversations kept in files over an unload or a restart (--keep-conversations)
KEPT_MAX_AGE_S = 7 * 86400  # default of --conversation-max-age: files that outlive the server are deleted then
KEPT_CHECK_S = 60  # how often a running server looks for files that are too old
KEPT_FRAGMENT_AGE_S = 600  # incomplete files are deleted after this; until then a server may be at work on them
STOP_WAIT_S = 5.0  # how long a stop waits for the engine before it kills the worker
WORKER_ENV = ("ENGINE_", "QWEN4_", "QWEN36_", "EXL3_")  # prefixes of the variables that change what the worker computes
KEPT_MIN_DISK_MIB = 320  # disk space left free, and room for the recurrent state in the .kv and the .state
KV_GROW_MARGIN_MIB = 256  # headroom kept free when KV grows, on top of SESSION_MIN_FREE_MIB
KV_SLAB_POSITIONS = 4096  # KV memory is bound in slabs: growth is rounded up to one more slab
_mem_available = None  # test hook: replaces _mem_available_mib when set
FEED_CHUNK = 4096          # max tokens per engine feed call, so long prefills stay preemptible
DEFAULT_CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "shifter-780m")


class ClientGone(Exception):
    """The HTTP client closed the connection mid-response (session switch, reload)."""


class Preempted(Exception):
    """A newer foreground request arrived; this one is no longer wanted."""


class SlotBusy(Exception):
    """A POST /slots action cannot run: a generation or background compaction
    holds the engine lock. llama.cpp defers such tasks; shifter answers 503."""


class SlotSaveError(Exception):
    """The worker or the disk refused to write a slot save file."""


class SlotRestoreError(Exception):
    """A slot save file is missing, invalid, foreign or does not fit; the
    message is the llama.cpp-style reason appended to "Unable to restore slot"."""


def _mem_available_mib():
    if _mem_available is not None:
        return _mem_available()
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


def file_crc32(path):
    crc = 0
    with open(path, "rb") as f:
        while block := f.read(4 << 20):
            crc = zlib.crc32(block, crc)
    return crc


def _create_private(path):
    os.close(os.open(path, os.O_CREAT | os.O_WRONLY, 0o600))


def _remove(*paths):
    for path in paths:
        with contextlib.suppress(OSError):
            os.remove(path)


def prefix_key(model_fp, tokens):
    h = hashlib.sha256()
    h.update(f"{model_fp}:{len(tokens)}:".encode())
    h.update(",".join(map(str, tokens)).encode())
    return h.hexdigest()[:24]


class WorkerInputError(ValueError):
    """The worker rejected this request before changing its state."""


class WorkerFailure(RuntimeError):
    """The worker died, its pipes broke, or it reported an unsafe error."""


class ServerStopping(WorkerFailure):
    """The server was told to stop: running and queued requests end, and no worker is started."""


class NotEnoughMemory(RuntimeError):
    """The unloaded model does not fit in the memory available now."""


class GpuOutOfMemory(RuntimeError):
    """The worker could not allocate GPU memory; what happens next depends on the op."""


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
    stopping = False  # set by stop(); a class default keeps partial instances (tests) working

    def __init__(self, model, capacity, engine, cache_dir=None, draft="", engram="", mmproj="", spec_k=3, mtp_vocab=65536, mtp_file="", eos=QWEN_EOS,
                 session_slots=0, session_max_tokens=32768, stall_timeout=0.0,
                 preempt=False, preempt_chunk=FEED_CHUNK, kv_budget=0, device="", idle_timeout=0.0,
                 keep_conversations="unload", kept_max_age=KEPT_MAX_AGE_S):
        self.preempt = bool(preempt)  # --preempt: a newer foreground request stops the one in flight
        self.preempt_chunk = max(1, int(preempt_chunk))  # --preempt-chunk: tokens per feed call while preempting
        cmd = [engine, "--model", model, "--serve", "--capacity", str(capacity)]
        if device is not None and str(device):
            cmd += ["--device", str(device)]
        if draft:
            cmd += ["--draft", draft]
        if engram:
            cmd += ["--engram", engram]
        if mmproj:
            cmd += ["--mmproj", mmproj]
        if spec_k > 0:
            cmd += ["--spec-k", str(spec_k), "--mtp-vocab", str(mtp_vocab)]
            if mtp_file:
                cmd += ["--mtp-file", mtp_file]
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
        self.last_draft_rounds = 0  # next_spec calls with at least one proposal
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
        # Context positions that may hold KV memory at once: the live conversation plus every parked
        # conversation and pinned prefix (each keeps its own KV copy). 0 = the capacity.
        self.kv_budget_arg = int(kv_budget)
        self.kv_budget = 0
        self.kv_pos_bytes = 0
        self._kv_committed = 0
        self.can_trim = False
        self.stall_timeout = float(stall_timeout)
        self._busy_since = None  # monotonic time of the last worker output while a reply is awaited
        self.kv_row_bytes = 512
        self.caps = {}
        self.token_table = None  # {"bytes_b64", "special"}: resent to every replacement worker
        self.idle_timeout = float(idle_timeout)
        self.load_mib = 0.0      # system memory the last load took
        self.unloaded_mib = 0.0  # what loading the unloaded model needs; 0 = unknown, or not unloaded
        self.load_s = 0.0        # time the current run spent loading the model
        self.keep_conversations = keep_conversations if self.cache_dir else "off"
        self.conversations_dir = os.path.join(self.cache_dir, "conversations")
        self.kept_max_age = kept_max_age
        # Conversations unload() wrote to disk: [{"tokens", "last_used", "kv_path", "file", "meta_path", "crc32",
        # "edit"}]. `file` keeps one open that has no name; `meta_path` and `crc32` belong to one that survives the
        # server. `edit` is None or the state before the last question: {"pos", "path", "file", "crc32"}.
        self.kept = []
        self._spawn()
        if self.kv_row_bytes != 512:
            # A snapshot only loads into an engine with the KV format that wrote it (Q8 or Q4).
            self.model_fp = hashlib.sha256(f"{self.model_fp}:kv{self.kv_row_bytes}".encode()).hexdigest()[:32]
        if self.stall_timeout > 0:
            threading.Thread(target=self._stall_watchdog, daemon=True).start()
        if self.cache_dir:
            files = self._sweep_conversations()
            if self.keep_conversations == "restart":
                self.conversations_fp = self._conversations_fp()
                self._list_kept(files)
            if files or self.keep_conversations == "restart":
                threading.Thread(target=self._expire_loop, daemon=True).start()
            self._load_disk_cache()
        self.last_used = time.monotonic()
        if self.idle_timeout > 0:
            threading.Thread(target=self._idle_loop, daemon=True).start()

    @property
    def loaded(self):
        """True while a worker runs and has finished starting (`p` is set before its hello arrives)."""
        return self.p is not None and self.broken_reason is None

    def _spawn(self):
        """Start the worker and consume its startup hello."""
        if self.stopping:
            raise WorkerFailure("the server is stopping")
        free = _mem_available_mib()
        # A supervisor or Ctrl-C signals the worker too. It inherits this mask and so lives until stop() has saved.
        held = (signal.SIGTERM, signal.SIGINT) if self.keep_conversations == "restart" else ()
        try:
            mask = signal.pthread_sigmask(signal.SIG_BLOCK, held)
            try:
                self.p = subprocess.Popen(self.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                          text=True, bufsize=1)
            finally:
                signal.pthread_sigmask(signal.SIG_SETMASK, mask)
            hello = self.read()
            self.capacity, self.vocab, self.spec_k, self.vision = self._parse_hello(hello, self.cmd[0])
            self.kv_row_bytes = int(hello.get("kv_row_bytes", 512))
            self.kv_pos_bytes = int(hello.get("kv_pos_bytes", 0))
            self.can_trim = self.kv_pos_bytes > 0
            self.kv_budget = self.kv_budget_arg if self.kv_budget_arg > 0 else self.capacity
            # Optional protocol features: a stale binary only loses what needs them.
            self.caps = dict(hello.get("caps") or {})
            self.load_mib = (free or 0) - (_mem_available_mib() or 0)
            if self.token_table is not None and self.caps.get("tool_grammar"):
                self._send_token_table(self._request)
        except OSError as e:
            self._retire_worker()
            raise WorkerFailure(f"engine failed to start: {e}") from None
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
            if self.keep_conversations == "restart":
                p.kill()  # it holds SIGTERM back
            else:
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

    def _drop_worker(self, reason):
        """Retire the worker and drop state it owned. Callers hold Engine.lock."""
        self.generation += 1
        self.tokens = []
        self.active = {}
        self.prompt_snapshot = None
        self.pinned = {}  # GPU snapshot slots died with the worker process
        self.sessions = {}
        self._kv_committed = 0
        self.live_owner = "active"
        self.fg_saved_tokens = None
        self.prompt_snapshot = None
        self._retire_worker()
        self.broken_reason = str(reason)
        sys.stderr.write(f"engine: retired worker ({reason})\n")

    def _recover(self, reason):
        """Retire the failed worker and start a replacement.

        Callers hold Engine.lock; the generation advances even if the restart
        fails, and the failed request is not replayed.
        """
        self._drop_worker(reason)
        try:
            self._spawn()
        except WorkerFailure as e:
            if self.stopping:
                raise ServerStopping("the server is stopping") from None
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
            with self.lock:  # the idle thread may already be running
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
        """Send one request; a worker that is not running is started, one that fails is replaced."""
        if self.p is None:
            self._reload()
        try:
            return self._call_no_restart(**req)
        except WorkerFailure as e:
            self._recover(e)
            raise

    def _call_no_restart(self, **req):
        """call() for unload(): after a WorkerFailure the caller has to retire the worker."""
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
            self.prompt_snapshot = None
            self.live_owner = "active"
            self.fg_saved_tokens = None
            raise
        except GpuOutOfMemory as e:
            if req.get("op") not in ("snapshot", "load_snapshot"):
                raise WorkerFailure(str(e)) from None
            # A snapshot copy that does not fit is skipped, not fatal: the live KV and state are
            # untouched (the allocation fails before any copy). Free the half-built slot.
            sys.stderr.write(f"engine: snapshot in slot {req.get('slot', 0)} skipped: {e}\n")
            try:
                self._request(op="free_snapshot", slot=req.get("slot", 0))
            except (WorkerFailure, WorkerInputError, GpuOutOfMemory) as e2:
                raise WorkerFailure(str(e2)) from None
            return {"ok": False, "error": str(e)}

    # --- unloading the idle model ---

    def _idle_loop(self):
        while True:
            left = self.last_used + self.idle_timeout - time.monotonic()
            time.sleep(min(left, 3600) if left > 0 else 1.0)  # overdue: a request is running or the model is unloaded
            if self.p is not None:
                self.unload(self.idle_timeout)

    def stop(self):
        """End the worker with the server (--keep-conversations restart), after the same saves as in unload()."""
        self.stopping = True
        with self._fg_wait_lock:
            self.fg_waiting += 1  # background compaction and an unload under way give up the lock
        if not self.unload(wait=STOP_WAIT_S):
            sys.stderr.write("engine: the worker is still busy, killing it; conversations are not saved\n")
            self.kill_worker()

    def kill_worker(self):
        p = self.p
        if p is not None:
            p.kill()

    def unload(self, idle=0.0, wait=0.0):
        """Stop the worker to free the model's memory; the next call() starts it again.
        Conversations are written to files first (--keep-conversations).

        Returns False, with the worker still running, when the engine is busy, a request is
        waiting or arrives during the saves, or the last one ended less than `idle` seconds ago.
        stop() sets `wait`, the seconds a busy engine gets to finish; then waiting requests do not count."""
        t0 = time.monotonic()
        if not self.lock.acquire(timeout=wait):
            return False
        try:
            def in_use():
                return not wait and (self.fg_waiting > 0 or t0 - self.last_used < idle)

            if in_use():
                return False
            if self.p is None:
                return True
            if self.keep_conversations != "off":
                try:
                    self._save_conversations(in_use)
                except (WorkerFailure, WorkerInputError) as e:
                    sys.stderr.write(f"conversation: the worker failed, the rest is not saved ({e})\n")
                else:
                    if in_use():
                        sys.stderr.write("engine: a request arrived, not unloading\n")
                        return False
            # Measured after the saves: they free the parked copies, which loading does not bring back,
            # and other programs can take or free memory while they run.
            free = _mem_available_mib()
            try:  # a clean exit writes the Vulkan pipeline cache, SIGTERM does not
                self.p.stdin.close()
                self.p.wait(timeout=30)
            except (OSError, subprocess.TimeoutExpired):
                pass  # _retire_worker terminates it
            self._drop_worker("unloaded")
            # The smaller of two measurements, so that neither a program started meanwhile nor memory
            # that MemAvailable does not count (VRAM) makes the check in _reload() refuse a model that fits.
            self.unloaded_mib = min(self.load_mib, (_mem_available_mib() or 0) - (free or 0))
            return True
        finally:
            self.lock.release()

    def _reload(self):
        """Start a worker again after an unload or a failed restart."""
        free = _mem_available_mib()
        if free is not None and free < self.unloaded_mib:
            raise NotEnoughMemory(f"the model is unloaded and needs {self.unloaded_mib:.0f} MiB to load again, "
                                  f"but only {free:.0f} MiB of memory is available")
        t0 = time.monotonic()
        self._recover("engine process is not running")
        self.last_used = time.monotonic()
        self.load_s += self.last_used - t0
        if self.p is None:
            raise WorkerFailure(self.broken_reason or "engine process is not running")
        self.unloaded_mib = 0.0

    def begin_fg_wait(self):
        with self._fg_wait_lock:
            self.fg_waiting += 1
            self.fg_serial += 1
            return self.fg_serial

    def end_fg_wait(self):
        with self._fg_wait_lock:
            self.fg_waiting = max(0, self.fg_waiting - 1)

    def ensure_active_live(self, call=None):
        """Restore foreground KV+state if the engine currently holds a background candidate."""
        call = call or self.call
        if self.live_owner != "candidate":
            return
        if self.fg_saved_tokens is not None:
            res = call(op="restore", slot=FG_SAVE_SLOT)
            if res.get("ok"):
                # The restore puts back the fg conversation's KV over [0, len(tokens)),
                # so the state-only `active` snapshots taken along it are valid again:
                # keep them instead of forcing a fresh prefill after every bg candidate.
                self.tokens = list(self.fg_saved_tokens)
                self.live_owner = "active"
                return
        call(op="reset")
        self.tokens = []
        self.active = {}
        self.prompt_snapshot = None  # the end-of-prompt rewind point died with the state
        self.live_owner = "active"

    # --- conversations kept over an unload or a restart (--keep-conversations) ---

    def _conversations_fp(self):
        """Identity of what computes the KV and state. model_fp does not tell weights of the same size apart,
        and any other setting or engine build may give the same tokens another state."""
        argv = list(self.cmd)
        capacity = argv.index("--capacity")
        del argv[capacity:capacity + 2]
        option = dict(zip(argv, argv[1:]))
        model = option["--model"]
        engine = shutil.which(argv[0]) or argv[0]
        paths = [engine, model]
        shaders = os.path.join(os.path.dirname(engine), "spv")  # make builds them separately from the engine
        paths += [shaders] if os.path.isdir(shaders) else []
        paths += [option[k] for k in ("--draft", "--engram", "--mmproj", "--mtp-file") if k in option]
        paths += glob.glob(glob.escape(model).replace("-00001-of-", "-*-of-"))  # the shards of a split GGUF
        if "--engram" not in option:  # the worker looks for one itself: find_engram_file() in src/qwen4.cpp
            parent = glob.escape(os.path.dirname(os.path.abspath(model)))
            paths += glob.glob(f"{parent}/*engram*") + glob.glob(f"{parent}/qwen4/*engram*")
        files = set()
        for path in paths:
            for p in [e.path for e in os.scandir(path) if e.is_file()] if os.path.isdir(path) else [path]:
                st = os.stat(p)
                files.add((os.path.basename(p), st.st_size, st.st_mtime_ns))
        env = sorted(kv for kv in os.environ.items() if kv[0].startswith(WORKER_ENV))
        return hashlib.sha256(repr((self.model_fp, argv, sorted(files), env)).encode()).hexdigest()[:32]

    def _expire_loop(self):
        """Delete files that become too old while the server runs, also while the model is unloaded."""
        while True:
            time.sleep(KEPT_CHECK_S)
            with self.lock:  # not during a load or a save; the worker is not needed
                self._sweep_conversations()

    def _sweep_conversations(self):
        """Delete conversation files that are incomplete, unused for too long or too many, whatever model or
        server wrote them. Return the others as [(path without suffix, meta)]."""
        found = {}  # path without suffix -> {suffix: mtime}
        with contextlib.suppress(OSError):
            for entry in os.scandir(self.conversations_dir):
                name = re.fullmatch(r"([0-9a-f]{32})(\.(?:kv|state|json)(?:\.tmp)?|\.json\.loading)", entry.name)
                with contextlib.suppress(OSError):
                    if name:
                        base = os.path.join(self.conversations_dir, name[1])
                        found.setdefault(base, {})[name[2]] = entry.stat().st_mtime
        now, whole = time.time(), []
        for base, files in found.items():
            meta = self._read_kept_meta(base + ".json") if {".kv", ".json"} <= files.keys() else None
            if meta:
                whole.append((base, meta))
                del files[".kv"], files[".json"]
                if meta.get("edit_pos"):
                    files.pop(".state", None)
            if files and now - max(files.values()) > KEPT_FRAGMENT_AGE_S:
                _remove(*(base + suffix for suffix in files))
        whole.sort(key=lambda f: f[1]["updated"], reverse=True)
        kept = [f for f in whole if now - f[1]["updated"] <= self.kept_max_age][:MAX_KEPT]
        for base, _ in (f for f in whole if f not in kept):
            _remove(base + ".json", base + ".kv", base + ".state")
        for rec in [r for r in self.kept if r["meta_path"] and not os.path.exists(r["kv_path"])]:
            self._drop_kept(rec)
        return kept

    @staticmethod
    def _read_kept_meta(path):
        try:
            with open(path) as f:
                meta = json.load(f)
            numbers = meta["crc32"], meta.get("edit_pos", 0), meta.get("state_crc32", 0)
            if isinstance(meta["tokens"], list) and all(isinstance(n, int) for n in numbers):
                return dict(meta, updated=float(meta["updated"]))
        except (OSError, ValueError, KeyError, TypeError, OverflowError, RecursionError):
            pass
        return None  # damaged: treated as missing

    def _write_kept_meta(self, rec):
        _create_private(rec["meta_path"] + ".tmp")
        updated = time.time() - (time.monotonic() - rec["last_used"])
        edit = rec["edit"]
        self._write_meta(rec["meta_path"], rec["tokens"], updated, self.conversations_fp, crc32=rec["crc32"],
                         **({"edit_pos": edit["pos"], "state_crc32": edit["crc32"]} if edit else {}))

    def _list_kept(self, files):
        """Take over what an earlier server with the same identity left in `files`."""
        for base, meta in files:
            if (meta.get("version") == 1 and meta.get("model_fp") == self.conversations_fp
                    and len(meta["tokens"]) < self.capacity):
                edit = {"pos": meta["edit_pos"], "path": base + ".state", "file": None,
                        "crc32": meta.get("state_crc32")} if meta.get("edit_pos") else None
                self.kept.append({"tokens": meta["tokens"], "kv_path": base + ".kv", "file": None,
                                  "last_used": time.monotonic() - (time.time() - meta["updated"]),
                                  "meta_path": base + ".json", "crc32": meta["crc32"], "edit": edit})
        if self.kept:
            sys.stderr.write(f"conversation: found {', '.join(str(len(r['tokens'])) for r in self.kept)} "
                             "tokens of an earlier server\n")

    def _save_conversations(self, in_use):
        """Write the live conversation, then the parked ones, to files until in_use() says stop.

        The live one is rewound to its longest checkpoint as in _park_live: the end of the last prompt
        is a prefix of the next one even if the client renders the reply differently."""
        call = self._call_no_restart
        self.ensure_active_live(call)
        slot, ckpt = max(self.active.items(), key=lambda kv: len(kv[1]), default=(None, ()))
        if SESSION_MIN_TOKENS <= len(ckpt) < len(self.tokens) and call(op="restore", slot=slot).get("ok"):
            self.tokens = list(ckpt)
            self.prompt_snapshot = None
        self._save_live(self.last_used)
        for i, rec in sorted(self.sessions.items(), key=lambda kv: kv[1]["last_used"], reverse=True):
            if in_use():
                return
            # Making it live drops the parked copy, so ask first. The live KV may have to grow for it.
            tokens, n = rec["split"] or rec["tokens"], len(rec["tokens"])
            grow = max(0, n - self._kv_committed)
            refusal = self._save_refusal(tokens, rec["last_used"], grow and grow + KV_SLAB_POSITIONS)
            if refusal:
                sys.stderr.write(f"conversation: {len(tokens)} tokens not saved, {refusal}\n")
                continue
            self._kv_committed = max(self._kv_committed, n)
            self.tokens, self.active, self.prompt_snapshot = [], {}, None
            if self._resume_session(i, bool(rec["split"]), call):
                self.tokens = list(tokens)
                self._save_live(rec["last_used"])
            else:
                sys.stderr.write(f"conversation: {len(rec['tokens'])} tokens not saved, the parked copy is lost\n")

    def _save_live(self, last_used):
        """Write the live conversation to a file and record it in `kept`, or log why not."""
        tokens = list(self.tokens)
        n = len(tokens)
        if not n or any(r["tokens"] == tokens and (r["file"] or os.path.exists(r["kv_path"])) for r in self.kept):
            return
        t0 = time.monotonic()
        rec, refusal = None, self._save_refusal(tokens, last_used, n)
        if not refusal:
            try:
                rec = self._write_live(tokens, last_used)
            except OSError as e:
                refusal = str(e)
        if rec is None:
            sys.stderr.write(f"conversation: {n} tokens not saved, {refusal or 'the worker refused'}\n")
        else:
            self._add_kept(rec)
            sys.stderr.write(f"conversation: saved {n} tokens ({time.monotonic() - t0:.2f} s)\n")
            self._sweep_conversations()
        # Last, so that a worker that dies here does not take a finished save with it.
        self._call_no_restart(op="free_snapshot", slot=self._action_slot())

    def _add_kept(self, rec):
        for r in [r for r in self.kept if rec["tokens"][:len(r["tokens"])] == r["tokens"]]:
            self._drop_kept(r)
        self.kept.append(rec)
        while len(self.kept) > MAX_KEPT:
            self._drop_kept(min(self.kept, key=lambda r: r["last_used"]))

    def _save_refusal(self, tokens, last_used, positions):
        """Why this conversation cannot be written to disk, or None. `positions` is the KV memory
        that the next step takes."""
        if len(tokens) < SESSION_MIN_TOKENS:
            return "too short"
        if not all(isinstance(t, int) for t in tokens):
            return "it contains images"
        if sum(r["last_used"] > last_used for r in self.kept) >= MAX_KEPT:
            return f"{MAX_KEPT} more recent ones are kept"
        if self.keep_conversations == "restart" and time.monotonic() - last_used > self.kept_max_age:
            return "unused for too long"
        free = _mem_available_mib()
        if free is not None and free < positions * self.kv_pos_bytes / 1048576 + SESSION_MIN_FREE_MIB:
            return f"only {free:.0f} MiB of memory available"
        try:
            os.makedirs(self.conversations_dir, mode=0o700, exist_ok=True)
            disk = shutil.disk_usage(self.conversations_dir).free / 1048576
        except OSError as e:
            return str(e)
        if disk < 2 * len(tokens) * self.kv_pos_bytes / 1048576 + KEPT_MIN_DISK_MIB:
            return f"only {disk:.0f} MiB of disk space available"
        return None

    def _write_live(self, tokens, last_used):
        """Write the live KV+state, and the state at its edit point, to files. Return the record for `kept`, or
        None if the worker refuses."""
        slot, base = self._action_slot(), os.path.join(self.conversations_dir, uuid.uuid4().hex)
        saved = (self._call_no_restart(op="snapshot", slot=slot, kv=True).get("ok")
                 and self._write_slot(slot, base + ".kv"))
        if not saved:
            return None
        rec = {"tokens": tokens, "last_used": last_used, "kv_path": saved["path"], "file": saved["file"],
               "meta_path": None, "crc32": saved["crc32"], "edit": self._write_edit_point(tokens, base + ".state")}
        if self.keep_conversations == "restart":
            rec["meta_path"] = base + ".json"
            try:
                self._write_kept_meta(rec)  # last: files without a .json do not count
            except OSError:
                self._delete_files(rec)
                raise
        return rec

    def _write_edit_point(self, tokens, path):
        """Write the state before the last question, if there is a checkpoint; return `edit` of the record."""
        ckpt = self.active.get(ACTIVE_PREU_SLOT, ())
        if not SESSION_MIN_TOKENS <= len(ckpt) < len(tokens) or tokens[:len(ckpt)] != ckpt:
            return None
        error = "the worker refused"
        try:
            saved = self._write_slot(ACTIVE_PREU_SLOT, path)
            if saved:
                return {"pos": len(ckpt), **saved}
        except (WorkerInputError, OSError) as e:  # the .kv is complete, keep that
            error = e
        except WorkerFailure as e:
            self.kill_worker()  # the next call fails, and unload() retires it
            error = e
        sys.stderr.write(f"conversation: edit point at {len(ckpt)} not saved, {error}\n")
        return None

    def _write_slot(self, slot, path):
        """Let the worker write a snapshot to a file. Return its {"path", "file", "crc32"}, or None if it refuses.
        The name is gone afterwards, so the data goes away with this process, however that ends; only
        --keep-conversations restart leaves it the name."""
        survives, complete = self.keep_conversations == "restart", False
        try:
            if survives:
                _create_private(path + ".tmp")
            if not self._call_no_restart(op="save_snapshot", slot=slot, path=path).get("ok"):
                return None
            if survives:
                saved = {"path": path, "file": None, "crc32": file_crc32(path)}
                complete = True
            else:
                file = open(path, "rb")
                saved = {"path": f"/proc/{os.getpid()}/fd/{file.fileno()}", "file": file, "crc32": None}
            return saved
        finally:
            if not complete:
                # The worker writes .tmp first and may die doing so.
                _remove(path, path + ".tmp")

    def _load_kept(self, rec, pos):
        """Make a conversation kept on disk live again, up to `pos`: its end or its edit point.
        Return `pos` (0 on failure)."""
        if self.p is None:
            self._reload()  # may raise: the record then stays for the next request
        n = len(rec["tokens"])
        if not self._mem_room(n + max(0, n - self._kv_committed)):  # the copy and the live KV
            sys.stderr.write(f"conversation: not loading {n} tokens, not enough memory\n")
            return 0
        t0 = time.monotonic()
        slot = self._action_slot()
        ok = stays = False
        try:
            if rec["meta_path"]:
                self._begin_load(rec)
            ok = (self.call(op="load_snapshot", slot=slot, path=rec["kv_path"]).get("ok")
                  and self.call(op="restore", slot=slot).get("ok"))
            if ok and rec["edit"]:
                self._load_edit_point(rec, rewind=pos < n)
            # A named file is still needed if the next stop is cut short; one matched by its edit point holds
            # the end of another conversation.
            stays = ok and (rec["meta_path"] or pos < n)
        except ServerStopping:
            stays = True  # stop() killed the worker, not this file
            raise
        except OSError as e:
            sys.stderr.write(f"conversation: {e}\n")
        finally:
            if stays:
                self._end_load(rec)
            else:
                self._drop_kept(rec)  # a file that failed is not tried again
        self.call(op="free_snapshot", slot=slot)
        if not ok:
            sys.stderr.write(f"conversation: loading {n} tokens failed\n")
            return 0
        self._kv_committed = max(self._kv_committed, n)
        sys.stderr.write(f"conversation: loaded {n} tokens ({time.monotonic() - t0:.2f} s)\n")
        return pos if pos == n or ACTIVE_PREU_SLOT in self.active else 0

    def _load_edit_point(self, rec, rewind):
        """Load the state at the edit point as the checkpoint it was in memory, and go back to it if `rewind`.
        A file that fails is not tried again."""
        edit, error = rec["edit"], "the worker refused"
        try:
            if rec["meta_path"] and file_crc32(edit["path"]) != edit["crc32"]:
                raise OSError("the file is damaged")
            if (self.call(op="load_snapshot", slot=ACTIVE_PREU_SLOT, path=edit["path"]).get("ok")
                    and (not rewind or self.call(op="restore", slot=ACTIVE_PREU_SLOT).get("ok"))):
                self.active[ACTIVE_PREU_SLOT] = rec["tokens"][:edit["pos"]]
                return
        except OSError as e:
            error = e
        sys.stderr.write(f"conversation: loading the edit point at {edit['pos']} failed, {error}\n")
        self._drop_edit_point(rec)

    @staticmethod
    def _begin_load(rec):
        """Rename the .json, so that a file that kills the worker or the server is never tried again, and
        check the .kv."""
        os.utime(rec["meta_path"])  # the sweep of another server spares it from now on, not from the last use
        os.rename(rec["meta_path"], rec["meta_path"] + ".loading")
        if file_crc32(rec["kv_path"]) != rec["crc32"]:
            raise OSError("the file is damaged")

    def _end_load(self, rec):
        rec["last_used"] = time.monotonic()
        if not rec["meta_path"]:
            return
        try:
            os.rename(rec["meta_path"] + ".loading", rec["meta_path"])
            self._write_kept_meta(rec)
        except OSError as e:
            sys.stderr.write(f"conversation: last use not recorded ({e})\n")

    def _drop_kept(self, rec):
        self.kept.remove(rec)
        self._delete_files(rec)

    def _delete_files(self, rec):
        if rec["file"]:
            rec["file"].close()
        else:
            _remove(*(rec["meta_path"] + suffix for suffix in ("", ".tmp", ".loading")), rec["kv_path"])
        self._drop_edit_point(rec)

    @staticmethod
    def _drop_edit_point(rec):
        edit, rec["edit"] = rec["edit"], None
        if edit and edit["file"]:
            edit["file"].close()
        elif edit:
            _remove(edit["path"])

    # --- POST /slots/:id_slot actions (llama.cpp-compatible save/restore/erase) ---
    #
    # The .kv file is shifter-internal (the worker's snapshot format, validated
    # by model_fp and KV layout on load), not llama.cpp's state format: saves
    # and restores interoperate only between shifter servers of the same model.
    # A save keeps the KV+state at the end of the conversation plus the token
    # list in a .json meta file; the state-only split checkpoints in `active`
    # are not preserved, so a restored conversation reuses its live prefix and
    # rebuilds checkpoints on the next prepare().

    def _action_slot(self):
        """Scratch snapshot slot for slot actions: one past the highest session
        pair, so it never collides with a parked conversation."""
        return SESSION_BASE_SLOT + 2 * (self.session_slots + 1)

    def save_slot_state(self, kv_path):
        """Write the live conversation's KV+state to kv_path, with the token
        list in kv_path + ".json". Returns (n_tokens, n_bytes written).

        Raises SlotBusy when a run or background compaction holds the lock
        (answered 503, unlike llama.cpp which defers the task), SlotSaveError
        on any failure the worker or the disk reports.
        """
        if not self.lock.acquire(blocking=False):
            raise SlotBusy()
        try:
            self.ensure_active_live()
            tokens = self.tokens
            if not tokens:
                # The worker refuses empty snapshots (pos == 0); llama.cpp would
                # save an empty state, shifter cannot.
                raise SlotSaveError("the model is not loaded" if self.p is None else "the slot holds no conversation")
            slot = self._action_slot()
            res = self.call(op="snapshot", slot=slot, kv=True)
            if not res.get("ok"):
                raise SlotSaveError(res.get("error") or "out of GPU memory")
            try:
                os.makedirs(os.path.dirname(kv_path) or ".", exist_ok=True)
                res = self.call(op="save_snapshot", slot=slot, path=kv_path)
                if not res.get("ok"):
                    raise SlotSaveError("vision slot state cannot be saved" if self.vision
                                        else "snapshot write failed")
                self._write_meta(kv_path + ".json", tokens, time.time())
            except OSError as e:
                raise SlotSaveError(str(e)) from e
            finally:
                self.call(op="free_snapshot", slot=slot)
            meta_path = kv_path + ".json"
            return len(tokens), os.path.getsize(kv_path) + os.path.getsize(meta_path)
        finally:
            self.lock.release()

    def restore_slot_state(self, kv_path):
        """Load a saved conversation from kv_path (+ ".json" meta) into the live
        state, replacing whatever the slot holds. Returns (n_tokens, n_bytes
        read). Raises SlotBusy / SlotRestoreError (llama.cpp-style reasons).
        """
        if not self.lock.acquire(blocking=False):
            raise SlotBusy()
        try:
            # Validate the file before touching the live state.
            meta_path = kv_path + ".json"
            try:
                with open(meta_path) as f:
                    meta = json.load(f)
                tokens = meta["tokens"] if isinstance(meta, dict) else None
                if (not isinstance(meta, dict) or meta.get("version") != 1 or
                        meta.get("model_fp") != self.model_fp or
                        not isinstance(tokens, list) or not tokens or
                        any(not isinstance(t, int) for t in tokens)):
                    raise SlotRestoreError("No available space in KV cache or invalid slot save file")
                if len(tokens) >= self.capacity:
                    raise SlotRestoreError("Restored prompt does not fit in the slot context")
            except (OSError, ValueError, KeyError, TypeError) as e:
                raise SlotRestoreError("No available space in KV cache or invalid slot save file") from e
            self.ensure_active_live()
            slot = self._action_slot()
            res = self.call(op="load_snapshot", slot=slot, path=kv_path)
            if not res.get("ok"):
                raise SlotRestoreError("No available space in KV cache or invalid slot save file")
            res = self.call(op="restore", slot=slot)
            if not res.get("ok"):
                # The live state may be half-restored; drop it like any worker rejection.
                self.call(op="reset")
                self.tokens = []
                self.active = {}
                self.prompt_snapshot = None
                self.live_owner = "active"
                self.fg_saved_tokens = None
                raise SlotRestoreError("No available space in KV cache or invalid slot save file")
            self.tokens = tokens
            self.active = {}  # the split snapshots described the replaced state
            self.prompt_snapshot = None
            self.live_owner = "active"
            self.fg_saved_tokens = None
            self.call(op="free_snapshot", slot=slot)
            self.last_used = time.monotonic()
            return len(tokens), os.path.getsize(kv_path) + os.path.getsize(meta_path)
        finally:
            self.lock.release()

    def erase_slot_state(self):
        """Clear the live conversation, on disk too; return the number of tokens erased.
        Raises SlotBusy when a run or background compaction holds the lock."""
        if not self.lock.acquire(blocking=False):
            raise SlotBusy()
        try:
            self.ensure_active_live()
            n_erased = len(self.tokens)
            # Its files are those along the same tokens. Without one (nothing is live after an unload,
            # or the history was edited) any file may be a version of it.
            same = [r for r in self.kept if r["tokens"][:n_erased] == self.tokens[:len(r["tokens"])]]
            for rec in same or list(self.kept):
                self._drop_kept(rec)
            if self.p is not None:  # call() would load an unloaded model
                self.call(op="reset")
            self.tokens = []
            self.active = {}
            self.prompt_snapshot = None
            self.live_owner = "active"
            self.fg_saved_tokens = None
            return n_erased
        finally:
            self.lock.release()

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
                if err.startswith("out of GPU memory"):
                    raise GpuOutOfMemory(err)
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

    def _write_meta(self, meta_path, tokens, updated, model_fp=None, **extra):
        tmp = meta_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"version": 1, "model_fp": model_fp or self.model_fp, "pos": len(tokens),
                       "tokens": tokens, "updated": updated, **extra}, f)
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

    def _drop_session(self, i, call=None):
        call = call or self.call
        self.sessions.pop(i, None)
        for slot in self._session_pair(i):
            call(op="free_snapshot", slot=slot)

    def _kv_held(self, skip=None):
        """Context positions held by KV copies besides the live conversation (parked + pinned)."""
        return (sum(len(r["tokens"]) for k, r in self.sessions.items() if k != skip)
                + sum(len(r["tokens"]) for r in self.pinned.values()))

    def _make_room(self, live_tokens, extra=0, keep=None):
        """Drop least recently used parked conversations (never `keep`) until the live conversation,
        `extra` more positions and the remaining copies fit the KV budget. Returns True if they fit."""
        while live_tokens + extra + self._kv_held(skip=keep) > self.kv_budget:
            olds = [k for k in self.sessions if k != keep]
            if not olds:
                return False
            old = min(olds, key=lambda k: self.sessions[k]["last_used"])
            sys.stderr.write(f"session: dropped parked conversation of {len(self.sessions[old]['tokens'])} tokens "
                             f"(KV budget {self.kv_budget})\n")
            self._drop_session(old)
        return True

    def _mem_room(self, extra_positions, keep=None, pins=False):
        """Before KV memory grows by `extra_positions` positions, check the system can hold them: the
        KV lives in pinned GTT memory, so running out kills the engine (OOM) instead of swapping.
        Drop least recently used parked conversations (never `keep`), then pinned prefixes if `pins`,
        until MemAvailable covers the growth plus a margin. Returns True if it fits."""
        if not self.kv_pos_bytes or extra_positions <= 0:
            return True
        free = _mem_available_mib()
        if free is None:
            return True
        slabs = -(-extra_positions // KV_SLAB_POSITIONS)  # memory is bound a whole slab at a time
        need = (slabs * KV_SLAB_POSITIONS * self.kv_pos_bytes / 1048576.0
                + KV_GROW_MARGIN_MIB + SESSION_MIN_FREE_MIB)
        deficit = need - free
        while deficit > 0:
            olds = [k for k in self.sessions if k != keep]
            if olds:
                old = min(olds, key=lambda k: self.sessions[k]["last_used"])
                n = len(self.sessions[old]["tokens"])
                sys.stderr.write(f"session: dropped parked conversation of {n} tokens "
                                 f"(memory: {free:.0f} MiB available, {need:.0f} MiB needed)\n")
                self._drop_session(old)
            elif pins and self.pinned:
                slot = min(self.pinned, key=lambda s: self.pinned[s]["last_used"])
                n = len(self.pinned[slot]["tokens"])
                sys.stderr.write(f"cache: dropped pinned@{n} (memory: {free:.0f} MiB available, "
                                 f"{need:.0f} MiB needed)\n")
                self.pinned.pop(slot)
                self.call(op="free_snapshot", slot=slot)
            else:
                return False
            deficit -= n * self.kv_pos_bytes / 1048576.0
        return True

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
        # The copy takes n positions of new memory; the new prompt may grow the live KV too.
        grow = max(0, len(prompt) - self._kv_committed)
        if not self._mem_room(n + grow, keep=keep):
            sys.stderr.write(f"session: not parking {n} tokens, not enough memory "
                             f"({_mem_available_mib():.0f} MiB available)\n")
            return
        # After the switch the engine holds the parked copy (n) and the new live prompt.
        if not self._make_room(len(prompt), extra=n, keep=keep):
            sys.stderr.write(f"session: not parking {n} tokens: with a {len(prompt)}-token prompt it exceeds "
                             f"the KV budget of {self.kv_budget}\n")
            return
        # session_slots + 1 pairs: one is always free, so parking never overwrites `keep`.
        i = next(k for k in range(self.session_slots + 1) if k not in self.sessions)
        kv_slot, st_slot = self._session_pair(i)
        t0 = time.time()
        if not self.call(op="snapshot", slot=kv_slot, kv=True).get("ok"):
            sys.stderr.write(f"session: not parking {n} tokens, out of GPU memory\n")
            return
        rec = {"tokens": list(live), "split": None, "last_used": time.monotonic()}
        if ckpt is not None and SESSION_MIN_TOKENS <= len(ckpt) < n:
            if self.call(op="restore", slot=ckpt_slot).get("ok"):
                if self.call(op="snapshot", slot=st_slot, kv=False).get("ok"):
                    rec["split"] = list(ckpt)
                self.tokens = list(ckpt)
                self.active = {s: t for s, t in self.active.items() if len(t) <= len(ckpt)}
        self.sessions[i] = rec
        sys.stderr.write(f"session: parked {n} tokens in pair {i} ({time.time() - t0:.2f} s)\n")
        while len(self.sessions) - (keep in self.sessions) > self.session_slots:
            old = min((k for k in self.sessions if k != keep), key=lambda k: self.sessions[k]["last_used"])
            sys.stderr.write(f"session: dropped parked conversation of {len(self.sessions[old]['tokens'])} tokens "
                             f"(all {self.session_slots} session slots in use)\n")
            self._drop_session(old)

    def _resume_session(self, i, use_split, call=None):
        """Make parked conversation i live again; return its reusable prefix length (0 on failure)."""
        call = call or self.call
        rec = self.sessions[i]
        kv_slot, st_slot = self._session_pair(i)
        ok = call(op="restore", slot=kv_slot).get("ok")
        if ok and use_split:
            ok = call(op="restore", slot=st_slot).get("ok")  # state at the checkpoint, KV kept
        self._drop_session(i, call)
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
            if self.stopping:
                raise ServerStopping("the server is stopping")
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

        Uses these cache tiers:
        1. `self.tokens` (live KV+GDN state of the previous request)
        2. `self.active` (fast state-only snapshots along the current valid KV prefix)
        3. `self.pinned` (GPU-resident KV+GDN snapshots of large system+tools prefixes,
           preloaded at startup and surviving session clears / background requests)
        4. `self.disk_pins` (additional persisted KV+GDN prefixes on disk, loaded on demand)
        5. `self.sessions` (conversations parked on the GPU)
        6. `self.kept` (conversations written to disk when the model was unloaded or the server stopped)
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
        for rec in self.kept:
            # Loading a whole conversation for its edit point has to save more than a few tokens.
            for n, gain in ((len(rec["tokens"]), 0), (rec["edit"]["pos"] if rec["edit"] else 0, SESSION_MIN_TOKENS)):
                if best_len + gain < n < len(prompt) and prompt[:n] == rec["tokens"][:n]:
                    best_len, best_pri, best_kind, best_ref = n, 1, "kept", rec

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
        elif best_kind == "kept":
            self.active = {}
            done = self._load_kept(best_ref, best_len)
            if done:
                self.last_cache = f"file@{done}"
                # The file may be gone: keep a point to rewind to after a preempted prefill or an edited reply.
                if self.call(op="snapshot", slot=ACTIVE_SPLIT_SLOT, kv=False).get("ok"):
                    self.active[ACTIVE_SPLIT_SLOT] = list(prompt[:done])
            else:
                self.call(op="reset")
                self.last_cache = "miss"
        elif best_kind == "disk":
            rec = self.disk_pins[best_ref]
            slot = self._choose_pin_slot()
            self.pinned.pop(slot, None)  # a load that fails leaves nothing in the slot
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

        # The live prompt grows into memory that parked copies may hold: keep the total in budget.
        self._make_room(len(prompt), keep=None)
        grow = max(0, len(prompt) - self._kv_committed)
        if grow and not self._mem_room(grow, pins=True):
            sys.stderr.write(f"kv: warning: {len(prompt)}-token prompt may not fit in memory "
                             f"({_mem_available_mib():.0f} MiB available)\n")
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
                    self.pinned.pop(slot, None)
                    if self.call(op="snapshot", slot=slot, kv=True).get("ok"):
                        self.pinned[slot] = {"tokens": toks, "key": key, "last_used": time.monotonic()}
                        self._save_pin_to_disk(slot, toks, key)
                        last_ck = (slot, toks)
                elif kind == "active_sys":
                    self.active.pop(ACTIVE_SYS_SLOT, None)
                    if self.call(op="snapshot", slot=ACTIVE_SYS_SLOT, kv=False).get("ok"):
                        self.active[ACTIVE_SYS_SLOT] = list(prompt[:done])
                        last_ck = (ACTIVE_SYS_SLOT, list(prompt[:done]))
                elif kind == "active_preuser":
                    self.active.pop(ACTIVE_PREU_SLOT, None)
                    if self.call(op="snapshot", slot=ACTIVE_PREU_SLOT, kv=False).get("ok"):
                        self.active[ACTIVE_PREU_SLOT] = list(prompt[:done])
                        last_ck = (ACTIVE_PREU_SLOT, list(prompt[:done]))
                elif kind == "active_query":
                    self.active.pop(ACTIVE_QUERY_SLOT, None)
                    if self.call(op="snapshot", slot=ACTIVE_QUERY_SLOT, kv=False).get("ok"):
                        self.active[ACTIVE_QUERY_SLOT] = list(prompt[:done])
                        last_ck = (ACTIVE_QUERY_SLOT, list(prompt[:done]))
                elif kind == "active_split":
                    self.active.pop(ACTIVE_SPLIT_SLOT, None)
                    if self.call(op="snapshot", slot=ACTIVE_SPLIT_SLOT, kv=False).get("ok"):
                        self.active[ACTIVE_SPLIT_SLOT] = list(prompt[:done])
                        last_ck = (ACTIVE_SPLIT_SLOT, list(prompt[:done]))

            if done < len(prompt):
                self._feed_range(prompt, done, len(prompt), images=images, preempted=preempted, base=fed)
                fed += len(prompt) - done
            completed = True
        except (Preempted, ServerStopping):
            # A newer request superseded this one, or the server stops. The KV over prompt[:done] is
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
        if self.can_trim:
            # A shorter conversation after a longer one: give the unused KV pages back to the system.
            res = self.call(op="trim_kv", keep=len(prompt))
            committed = int(res.get("committed", 0) or 0)
            if committed < self._kv_committed:
                sys.stderr.write(f"kv: released {(self._kv_committed - committed) * self.kv_pos_bytes / 1048576:.0f} MiB "
                                 f"({self._kv_committed} -> {committed} positions)\n")
            self._kv_committed = max(committed, len(prompt))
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
        self.last_draft_rounds = 0
        self.last_cached_tokens = 0
        if 0 < len(self.tokens) <= PIN_MAX_TOKENS:
            saved_live = bool(self.call(op="snapshot", slot=EPHEMERAL_SAVE_SLOT, kv=True).get("ok"))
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
                    if msg.get("drafted", 0) > 0:
                        self.last_draft_rounds += 1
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
        self.last_draft_rounds = 0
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
            if msg.get("drafted", 0) > 0:
                self.last_draft_rounds += 1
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
