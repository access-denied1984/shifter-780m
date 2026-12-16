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
import os
import subprocess
import sys
import time
from http.server import ThreadingHTTPServer

from shifter_serve.paths import REPO_ROOT as HERE  # noqa: E402
from compaction import (  # noqa: E402
    CompactionResult,
    DEFAULT_BG_CHUNK,
    DEFAULT_MIN_FREE_MIB,
    DEFAULT_MIN_SAVINGS,
    DEFAULT_MIN_TOOL_TOKENS,
    DEFAULT_PROTECT_TOKENS,
    DEFAULT_START_TOKENS,
    DEFAULT_TARGET_TOKENS,
)
from shifter_serve.output import (  # noqa: E402
    INKLING_TAGS,
    InklingParser,
    PARAM_RE,
    TOOL_RE,
    _is_string_schema,
    _safe_tag_cut,
    _string_params,
    parse_tool_calls,
)
from shifter_serve.prompt import (  # noqa: E402
    DEFAULT_IMAGE_MAX_TOKENS,
    normalize_messages,
)

from shifter_serve.engine import (  # noqa: E402
    ACTIVE_SPLIT_SLOT,
    ACTIVE_SYS_SLOT,
    CAND_SLOT,
    ClientGone,
    DEFAULT_CACHE_DIR,
    Engine,
    FEED_CHUNK,
    FG_SAVE_SLOT,
    Preempted,
    SESSION_MIN_TOKENS,
    WorkerFailure,
    WorkerInputError,
    model_fingerprint,
    prefix_key,
)
from shifter_serve.generation import Model  # noqa: E402
from shifter_serve.http_api import Handler, is_ephemeral_request  # noqa: E402


def _http_url(host, port):
    host = host or "0.0.0.0"
    if ":" in host:
        host = f"[{host}]"
    return f"http://{host}:{port}/v1"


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
