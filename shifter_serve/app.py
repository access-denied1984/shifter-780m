"""Startup and CLI wiring for the shifter-780m HTTP server."""

import argparse
import contextlib
import math
import os
import signal
import sys
import time
from http.server import ThreadingHTTPServer

from compaction import (
    DEFAULT_BG_CHUNK,
    DEFAULT_MIN_FREE_MIB,
    DEFAULT_MIN_SAVINGS,
    DEFAULT_MIN_TOOL_TOKENS,
    DEFAULT_PROTECT_TOKENS,
    DEFAULT_START_TOKENS,
    DEFAULT_TARGET_TOKENS,
)
from shifter_serve.engine import DEFAULT_CACHE_DIR, FEED_CHUNK
from shifter_serve import generation
from shifter_serve.generation import Model
from shifter_serve.http_api import Handler
from shifter_serve.paths import REPO_ROOT as HERE
from shifter_serve.prompt import DEFAULT_IMAGE_MAX_TOKENS


def _http_url(host, port):
    host = host or "0.0.0.0"
    if ":" in host:
        host = f"[{host}]"
    return f"http://{host}:{port}/v1"


class _Stderr:
    """stderr whose reader may be gone: `| tee` dies of the same Ctrl-C, and the stop must go on."""

    def __init__(self, stream):
        self.stream = stream

    def write(self, text):
        with contextlib.suppress(OSError):
            self.stream.write(text)

    def flush(self):
        with contextlib.suppress(OSError):
            self.stream.flush()


def _handle_stop_signals():
    """End the main thread after the first SIGTERM or SIGINT; _stop() then saves. Returns the check that the
    loop of the server has to make: an exception raised in the handler can get lost, for example in
    Thread.start() for a new connection or in a weakref callback."""
    first = None

    def on_signal(signum, frame):
        nonlocal first
        if first is None:
            first = time.monotonic()
            if Handler.model is None:
                sys.exit(0)  # do not wait until the model is loaded
            return
        # Wrappers such as `uv run` deliver a signal twice. Only a later Ctrl-C means it.
        if signum == signal.SIGINT and time.monotonic() - first > 1.0:
            if Handler.model is not None:
                Handler.model.engine.kill_worker()
            os._exit(130)

    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, on_signal)

    def check():
        if first is not None:
            sys.exit(0)  # not srv.shutdown(): it waits for the loop that this thread runs
    return check


def _stop(srv):
    srv.server_close()
    Handler.model.engine.stop()
    # The handler threads end with the process: let them answer their requests first.
    deadline = time.monotonic() + 1.0
    while Handler.metrics.in_flight() and time.monotonic() < deadline:
        time.sleep(0.01)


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
    ap.add_argument("--device", default="",
                    help="Vulkan device index (0-based) or name substring (default: automatic)")
    ap.add_argument("--name", default=None,
                    help="Model id reported by /v1/models (default: inferred from checkpoint)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--capacity", type=int, default=204800)
    ap.add_argument("--cache-dir", default=DEFAULT_CACHE_DIR,
                    help="Directory for persisted system-prompt KV caches, and for conversations while the model "
                         "is unloaded or the server is down (empty to disable)")
    ap.add_argument("--reasoning-budget", type=int, default=-1,
                    help="Limit generated reasoning tokens on Qwen4 chat requests (-1 is unlimited)")
    ap.add_argument("--session-slots", type=int, default=0,
                    help="Conversations kept parked in GPU snapshots when another one takes over the engine, "
                         "so clients alternating between chats do not prefill them again (default 0: off)")
    ap.add_argument("--session-max-tokens", type=int, default=32768,
                    help="Do not park conversations longer than this (each parked one holds a KV copy)")
    ap.add_argument("--kv-budget", type=int, default=0,
                    help="Context positions whose KV may be held at once: the live conversation plus parked "
                         "conversations and pinned prefixes. Parked ones are dropped (oldest first) to stay "
                         "within it (default 0: the capacity)")
    ap.add_argument("--worker-stall-timeout", type=float, default=0.0,
                    help="Kill and restart the engine worker after this many seconds without any reply "
                         "or progress while a request is pending (default 0: off)")
    ap.add_argument("--idle-timeout", type=float, default=0.0,
                    help="Unload the model after this many seconds without a request; the next request "
                         "loads it again (default 0: off)")
    ap.add_argument("--keep-conversations", choices=("off", "unload", "restart"), default="unload",
                    help="unload: write the live and the parked conversations to --cache-dir while the model is "
                         "unloaded, so that they are not read again; restart: also when the server is stopped, "
                         "and leave the files there for the next one; off: lose them. An empty --cache-dir "
                         "acts like off (default: unload)")
    ap.add_argument("--conversation-max-age", type=float, default=168.0, metavar="HOURS",
                    help="Delete the files of --keep-conversations restart this many hours after the last use of "
                         "the conversation, while a server runs or when the next one starts (default 168: a week)")
    ap.add_argument("--max-tokens", type=int, default=0,
                    help="completion tokens when a request omits max_tokens, like llama-server -n "
                         "(default 0: to the end of the context)")
    ap.add_argument("--temperature", type=float, default=0.6, help="default temperature when a request omits it")
    ap.add_argument("--top-p", type=float, default=0.95, help="default top_p when a request omits it")
    ap.add_argument("--top-k", type=int, default=20, help="default top_k when a request omits it")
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
    ap.add_argument("--mtp-file", default="",
                    help="Standalone MTP safetensors that replaces the checkpoint's MTP module (e.g. mtp4.safetensors)")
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
    ap.add_argument("--slots", dest="slots", action=argparse.BooleanOptionalAction, default=True,
                    help="Serve the llama.cpp-compatible GET /slots monitoring endpoint (default: on)")
    ap.add_argument("--slot-save-path", default="",
                    help="Directory for POST /slots save/restore state files (empty: slot actions disabled)")
    args = ap.parse_args()
    if args.reasoning_budget < -1:
        ap.error("--reasoning-budget must be >= -1")
    if not 0 <= args.idle_timeout < math.inf:
        ap.error("--idle-timeout must be a finite number >= 0")
    if not 0 < args.conversation_max_age < math.inf:
        ap.error("--conversation-max-age must be a finite number > 0")
    survives = args.keep_conversations == "restart"
    if survives and not args.cache_dir:
        ap.error("--keep-conversations restart needs a --cache-dir")
    generation.DEFAULT_SAMPLING.update(temperature=args.temperature, top_p=args.top_p, top_k=args.top_k)
    generation.DEFAULT_MAX_TOKENS = args.max_tokens
    try:
        os.nice(10)
    except OSError:
        pass
    if survives:
        sys.stderr = _Stderr(sys.stderr)
        check_stop = _handle_stop_signals()
    sys.stderr.write(f"starting server on {_http_url(args.host, args.port)} (loading model)\n")
    sys.stderr.flush()
    tLoad = time.time()
    Handler.model = Model(args)
    loadSec = time.time() - tLoad
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    url = _http_url(args.host, srv.server_address[1])
    sys.stderr.write(f"serving {Handler.model.name} on {url} (port {srv.server_address[1]}) in {loadSec:.1f} s\n")
    sys.stderr.flush()
    if survives:
        srv.service_actions = check_stop
    try:
        srv.serve_forever()
    except SystemExit:
        _stop(srv)
        os._exit(0)  # daemon threads or a repeated signal can abort the normal way out
