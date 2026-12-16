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
# Temporary test aliases kept until the migrated test lanes merge (step 5c.iii).
import subprocess  # noqa: F401  (tests patch serve.subprocess.Popen)

from shifter_serve.app import main  # noqa: F401
from shifter_serve.engine import (  # noqa: F401
    ACTIVE_SPLIT_SLOT,
    ACTIVE_SYS_SLOT,
    CAND_SLOT,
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
from shifter_serve.generation import Model  # noqa: F401
from shifter_serve.http_api import Handler  # noqa: F401
from shifter_serve.output import parse_tool_calls  # noqa: F401
from shifter_serve.prompt import normalize_messages  # noqa: F401


if __name__ == "__main__":
    main()
