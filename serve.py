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
from shifter_serve.app import main


if __name__ == "__main__":
    main()
