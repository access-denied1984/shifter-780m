# Serving, API Extensions, and Direct CLI

Reference guide for `serve.py` (OpenAI-compatible HTTP server) and `build/engine` (standalone Vulkan CLI). For installation and quick-start model downloads, see [`README.md`](README.md).

---

## Supported model IDs and defaults

`serve.py` auto-detects the GGUF or EXL3 safetensors architecture, embedded/local tokenizer, Jinja chat template, EOS tokens, and tool-call / reasoning-tag parsers:

| Model checkpoint | Default `--name` | Drafter defaults | Companion files auto-detected next to `--model` |
|---|---|---|---|
| **Qwen4-35B-A3B (`EXL3`)** ([`turboderp/Qwen4-35B-A3B-exl3`](https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3)) | directory basename *(e.g. `qwen4-exl3-4.17bpw`)* | `--spec-k 3 --mtp-vocab 65536` | `tokenizer.json` + `chat_template.jinja` inside dir; engram & `mmproj-F16.gguf` in dir or `../qwen4/` |
| **Qwen4-35B-A3B (`SHI4`)** ([`chrisjaustin/Qwen4-35B-A3B-SHI4-GGUF`](https://huggingface.co/chrisjaustin/Qwen4-35B-A3B-SHI4-GGUF)) | `qwen4-35b-a3b-shi4` | `--spec-k 3 --mtp-vocab 65536` | `Qwen4-35B-A3B-engram-Q8_0.gguf_file` (`--engram`), `mmproj-F16.gguf` (`--mmproj`, disable with `--mmproj none`) |
| **Inkling-2-Mini** ([`chrisjaustin/Inkling-2-Mini-SHI4-GGUF`](https://huggingface.co/chrisjaustin/Inkling-2-Mini-SHI4-GGUF)) | `inkling-2-mini` | `--spec-k 7 --mtp-vocab 0` (when `--draft` is passed) | Pass `--draft models/inkling2/Inkling-2-Mini-DSpark.gguf` |
| **Qwen3.6-35B-A3B** ([`hif1000/Qwen3.6-35B-A3B-SQ4-GGUF`](https://huggingface.co/hif1000/Qwen3.6-35B-A3B-SQ4-GGUF)) | `qwen3.6-35b-a3b-sq4` | `--spec-k 3 --mtp-vocab 65536` | — |

Key `serve.py` flags:

- `--model PATH`, `--engram PATH`, `--mmproj PATH|none`, `--draft PATH`
- `--host 127.0.0.1`, `--port 8000`, `--name MODEL_ID`
- `--capacity 204800` (sparse virtual KV context limit reported as `max_model_len` in `/v1/models`)
- `--image-max-tokens 4096` (max visual tokens per image before `smart_resize` downscaling)
- `--cache-dir ~/.cache/shifter-780m` (set empty `""` to disable disk prefix cache persistence)
- `--spec-k N`, `--mtp-vocab V` (`--spec-k 0` disables speculative decoding)
  - **Non-English text:** with `--mtp-vocab V` the MTP draft only picks from the first `V` token ids, which follow
    the BPE merge order and favour English and code. On Italian prose (Qwen4 EXL3, `--spec-k 1`, greedy, 400 tokens)
    the draft acceptance was 54% with `32768`, 56% with `65536` and 80% with `--mtp-vocab 0` (full vocabulary):
    20.6 / 20.5 / 22.4 tok/s against 18.6 without MTP, even though the full-vocabulary draft costs 9.9 instead of
    4.3 ms per round. English on the same setup: 58% / 63% accepted. For languages other than English, try
    `--mtp-vocab 0`.
  - `ENGINE_SPEC_CONF=a,b,c` (default `0.40,0.15,0.25`) sets the draft confidence gates: stop drafting below `a`,
    drop a later draft below `b`, skip the first draft below `c`. Lowering `c` to 0.15 / 0.05 made the Italian run
    slower (19.4 / 19.1 tok/s); 0.35 gave 20.2.
- `--no-thinking` (default thinking off when requests omit `enable_thinking` / `reasoning_effort`)
- `--reasoning-budget N` (Qwen4 reasoning token budget, default `-1` for unlimited)
- `--no-preserve-thinking` (strip `<think>` blocks from earlier assistant turns instead of keeping them for KV prefix cache reuse)
- `--no-tool-grammar` (do not constrain tool calls to the chat template's form; see [Tool calls](#tool-calls))
- `--preempt` (a newer chat request stops the one in flight instead of queueing behind it; for a single interactive user whose client does not close abandoned streams)
- `--preempt-chunk N` (tokens per feed call while `--preempt` is on, default 4096. Trade-off: cancel wait ≈ N ÷ prefill speed (4096 ≈ 7 s at ~650 tok/s), while each extra feed call costs ~5–10% prefill throughput on iGPUs; prefer a larger N like 8192 when long prefills are much more common than cancels)

Only one request runs at a time; ephemeral background utility prompts (such as title generation) run without clobbering the live KV cache. If a client disconnects mid-stream, the engine rewinds to the end of the prompt, so the abandoned partial answer never poisons the prefix cache; an edited resend of the last message reuses a checkpoint taken just before it. With `--preempt`, a newer chat request also **preempts** the one in flight: the stale generation stops within one decode round (or one 4096-token prefill chunk), the engine rewinds to the longest consistent snapshot, and the stopped request gets a `request_superseded` error (HTTP 409, or an SSE error event once streaming). Use it for a single interactive user whose client does not close abandoned streams; leave it off when several clients share the server, since without it requests queue as before.

---

## Thinking and sampling parameters

- **Qwen4-35B-A3B** ([`chrisjaustin/Qwen4-35B-A3B-SHI4-GGUF`](https://huggingface.co/chrisjaustin/Qwen4-35B-A3B-SHI4-GGUF)) supports both binary `enable_thinking` (`true`/`false`) and OpenAI `reasoning_effort` (`"none"`/`"off"`/`"disabled"` → `"off"`, `"minimal"`/`"low"` → `"low"`, `"medium"`/`"high"` → `"high"`, `"xhigh"`/`"max"` → `"xhigh"`), top-level or inside `chat_template_kwargs` / `reasoning.effort`.
- **Inkling-2-Mini** ([`chrisjaustin/Inkling-2-Mini-SHI4-GGUF`](https://huggingface.co/chrisjaustin/Inkling-2-Mini-SHI4-GGUF)) supports continuous `reasoning_effort` (`0.0–0.99`, or presets `"none"`=`0`, `"minimal"`=`0.1`, `"low"`=`0.2`, `"medium"`=`0.7`, `"high"`=`0.9` default, `"xhigh"`/`"max"`=`0.99`) and a hard no-think prefill when thinking is turned off without `tools`.
- **Qwen3.6-35B-A3B** ([`hif1000/Qwen3.6-35B-A3B-SQ4-GGUF`](https://huggingface.co/hif1000/Qwen3.6-35B-A3B-SQ4-GGUF)) uses a binary thinking toggle (on by default): `chat_template_kwargs.enable_thinking`, top-level `enable_thinking`, or `reasoning_effort` (`"none"`/`"off"`/`"disabled"` off; `"minimal"`..`"max"` on).
- **Multi-turn thinking preservation:** `preserve_thinking` (top-level or in `chat_template_kwargs`, defaults to `true`; disable globally with `--no-preserve-thinking`).
- **Sampling parameters** (supported on `/v1/chat/completions` and `/v1/completions`, lossless with speculative decoding):
  - `temperature` (default `0.6`, `<= 0` for greedy), `top_p` (default `0.95`), `top_k` (default `20`), `min_p` (default `0.0`), `presence_penalty` (default `0.0`), `repetition_penalty` (default `1.0`, applied over generated tokens), and `seed`.

Recommended Qwen3.6-35B-A3B presets from Hugging Face:

| Preset | Thinking | `temperature` | `top_p` | `top_k` | `min_p` | `presence_penalty` | `repetition_penalty` |
|---|---|---:|---:|---:|---:|---:|---:|
| **Precise coding** (default) | on | `0.6` | `0.95` | `20` | `0.0` | `0.0` | `1.0` |
| **General reasoning** | on | `1.0` | `0.95` | `20` | `0.0` | `1.5` | `1.0` |
| **Non-thinking / instruct** | off (`enable_thinking: false`) | `0.7` | `0.8` | `20` | `0.0` | `1.5` | `1.0` |

### Qwen4 reasoning budget

Set the top-level `/v1/chat/completions` JSON field `"reasoning_budget_tokens": N` to override `--reasoning-budget N`. If absent, the request inherits the server default; `-1` explicitly means unlimited. A value of `0` immediately closes the reasoning block already opened by the Qwen4 prompt, while a positive value limits sampled reasoning tokens in that first block. The budget does not enable thinking, and thinking-off behavior is unchanged.

Finite budgets only support the first Qwen4 prompt-opened block and the canonical close from the loaded tokenizer. Explicit finite budgets on unsupported or ephemeral utility requests are rejected; ephemeral requests do not inherit a finite server default. A finite CLI budget is unsupported for non-Qwen4 models. Raw completions and the standalone engine CLI are unaffected.

Speculative decoding stays on under a budget when stops do not disable it. While the thinking block is open, each speculative round is capped at the remaining budget minus one token, because a round can leave one sampled token pending and a token can't be forced while one is; the last budget token is decoded plain (`next`) and the close is then forced. Once the close token is committed, rounds are uncapped for the answer. The close consumes a completion token, so leave enough `max_completion_tokens` for the close and an answer. EOS, a user stop, or capacity can end generation first, and an answer is not guaranteed.

`serve.py` checks a `caps` handshake with the engine at startup, so rebuild `build/engine` with `make -j$(nproc)` after pulling; a stale binary makes the server refuse to start.

## Tool calls

Tool calls are written in the chat template's Qwen XML form and parsed back into OpenAI `tool_calls`:

```text
<tool_call>
<function=read_file>
<parameter=path>
src/serve.cpp
</parameter>
</function>
</tool_call>
```

A call the parser cannot read reaches the client as plain text and an agent loop usually stops there. Qwen4-35B-A3B
does write such calls now and then, nearly always right after `<tool_call>` (`<tool_call>read_file>`,
`<tool_call>read_file path="...">`). So when a request has `tools` and the template writes this form, the engine
**constrains every tool call**, as llama.cpp's lazy grammars do. Outside a call and inside a thinking block decoding
is untouched. Once `<tool_call>` is sampled, only the canonical form is allowed:

- the function name is one of the request's `tools`;
- parameter names come from that tool's schema `properties`, each at most once (any name when the schema has no
  `properties` or sets `additionalProperties: true`; none with `additionalProperties: false` and no `properties`);
- `</function>` comes only after every `required` parameter (`required` counts only with declared `properties`);
- values are free text up to `</parameter>`;
- no special token, so neither a stop token nor a second `<tool_call>` cuts a call short.

The mask applies to drafted and verified tokens too, so speculative decoding stays lossless with respect to the
constrained distribution. `tool_choice: "none"` turns it off for a request, `--no-tool-grammar` for the server.

Measured on Qwen4-35B-A3B EXL3 4.17bpw and a Radeon 780M (only this model has been tested; the same template form
on another model gets the grammar too):

- 100 streamed agent turns of ~8K tokens at temperature 0.6: calls the parser could not read went from 3/100 to
  0/100 (4/100 to 0/100 in an earlier run); the median turn took 12.3 s with and without the grammar.
- Where the model writes valid calls anyway nothing changes: with a fixed `seed`, replies in four tool scenarios
  (thinking on, two calls in one reply, a tool without parameters, an integer argument; 5 seeds each) were
  byte-identical with and without the grammar. Prefill (~780 tok/s at 4K and 8K) and decode (~33 tok/s) speeds
  without `tools` are the same.

The engine matches calls on token bytes: `serve.py` sends the tokenizer's byte-level BPE table once per worker
(`caps.tool_grammar`). Tokenizers of another kind, templates with another call form, tools with names the form cannot
carry, a table the worker refuses, or an older engine binary fall back to unconstrained decoding. `make test-grammar`
runs the grammar's and the masked sampler's unit tests on the CPU.

---

## Image input (Qwen4-35B-A3B)

With `mmproj-F16.gguf` (from [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)) placed next to the Qwen4 checkpoint (or passed explicitly via `--mmproj PATH`), `serve.py` loads the 27-layer F16 ViT + 2×2 `qwen3vl_merger` on Vulkan (`~889 MB` VRAM) and accepts OpenAI multimodal `messages[].content` parts (`{"type": "image_url", "image_url": {"url": ...}}` or `{"type": "image", "image_url": ...}`):

- Supported image sources: `data:image/...;base64,...` data URIs, `http(s)://` URLs, and (when `--host` is loopback: `127.0.0.1`, `localhost`, `::1`) `file://` URLs or local file paths.
- Images are resized with `smart_resize` (`32×32` patch-merge grid alignment, capped at `--image-max-tokens`, default `4096`), encoded on Vulkan via `vit_*.comp`, spliced directly into layer-0 embeddings across `<|image_pad|>` tokens with 3D interleaved MRoPE (`sections=[11, 11, 10]`, `freq_base=1e7`), and keyed in the in-memory/live KV prefix cache by `(image_token_id, sha256)` so distinct same-size images never collide. Disk prefix checkpointing is automatically skipped when image tokens are in the prefix. Pass `--mmproj none` to disable vision loading.

---

## Prefill progress streaming (OpenAI SSE extension)

When calling `POST /v1/chat/completions` with `"stream": true`, `serve.py` sends the initial `{"role": "assistant"}` chunk immediately and then emits periodic **prefill progress chunks** roughly every **`0.5` seconds** while prompt tokens are being prefilled (before the first generated token arrives).

Each progress event is a valid OpenAI `chat.completion.chunk` SSE packet (`data: {...}\n\n`) with an empty `delta: {}`, `finish_reason: null`, and a top-level `"prefill"` object:

```json
{
  "id": "chatcmpl-0123456789abcdef0123456789abcdef",
  "object": "chat.completion.chunk",
  "created": 1733338000,
  "model": "qwen4-35b-a3b-shi4",
  "choices": [
    {
      "index": 0,
      "delta": {},
      "finish_reason": null
    }
  ],
  "prefill": {
    "done": 4096,
    "total": 12288,
    "prompt_tokens": 24576,
    "cached_tokens": 12288,
    "cache": "live@12288",
    "percent": 33.3,
    "tok_s": 910.2,
    "elapsed_s": 4.5,
    "eta_s": 9.0
  }
}
```

Field reference:

| Field | Type | Description |
|---|---|---|
| `done` | int | Uncached prompt tokens prefilled so far (`0..total`, monotonically non-decreasing) |
| `total` | int | Uncached prompt tokens requiring prefill (`prompt_tokens - cached_tokens`) |
| `prompt_tokens` | int | Total tokenized prompt length |
| `cached_tokens` | int | Prefix tokens reused from KV/state cache before prefilling started |
| `cache` | string | Prefix cache source (`"miss"`, `"live@N"`, `"snap@N"`, `"pinned@N"`, `"disk@N"`, or `"ephemeral"`) |
| `percent` | float | Completion percentage (`0.0`–`100.0`) |
| `tok_s` | float | Average prefill throughput so far (`done / elapsed_s`) |
| `elapsed_s` | float | Wall seconds elapsed since prefill started |
| `eta_s` | float | Estimated seconds remaining (`(total - done) / tok_s`, or `0.0` when complete / unknown) |

Client notes:

- **Backwards-compatible:** Standard OpenAI clients ignore `prefill` and treat `delta: {}` + `finish_reason: null` as a no-op heartbeat (which also prevents client TTFT timeouts on large prompts).
- **Completion signal:** If a request's prefill lasts long enough (`>= 0.5 s`) to emit progress chunks, one final chunk with `done == total`, `percent == 100.0`, and `eta_s == 0.0` is emitted before token generation begins. Short/fully-cached prompts under `0.5 s` emit no extra chunks.
- **Opt-out:** Set `"prefill_progress": false` or `"stream_options": {"include_prefill": false}` in the request JSON to suppress `prefill` chunks.

---

## Streaming errors and worker recovery

- `POST /v1/chat/completions` with `"stream": true` commits the `200` chunked SSE response before prompt prefill. If the request fails after that point, the stream carries a single error event and a terminating zero-length chunk instead of a second HTTP status line:

  ```
  data: {"error": {"message": "engine exited", "type": "server_error"}}

  0
  ```

  The error event replaces the `data: [DONE]` sentinel, so treat the error event or the closed chunked body as the end of the stream. Failures before streaming starts keep the normal JSON error response (`400` for request validation, `500` for engine failures). A successful stream still ends with `data: [DONE]` followed by the terminating chunk.
- If the engine worker exits, its pipes break, it writes output that is not a JSON reply, or it reports an error the server does not recognize as input validation, the server retires it, starts a replacement with the same argv, and fails the in-flight request without replaying it, since output may already have been streamed. Each retirement advances an internal worker generation and drops live KV bookkeeping and GPU pin slots. Disk prefix snapshots and the background-compaction idle gate survive, and later requests reload the disk snapshots. Background compaction candidates created by a retired worker are discarded without sending cleanup requests to the failed worker.
- Worker error replies that reject a request before changing worker state (the capacity check, a generation op before any feed, an unknown op, or an unparseable request line) return `400` and keep the worker running. Any such rejection also drops the server's live KV bookkeeping, so the next request resets and refeeds instead of reusing a prefix the worker may no longer hold. Other worker errors retire the worker, because their state effects cannot be verified.
- If a replacement worker fails to start, including when it replies with an error or an incomplete startup hello, that request fails with the original error and a later retirement retries the spawn. Worker startup has no timeout, and there is no inference timeout: a worker that hangs while loading or running a kernel blocks the request. Worker termination is bounded: the server sends SIGTERM, waits 5 s, then sends SIGKILL and waits 5 s more. A worker that survives the kill is logged to stderr and abandoned so recovery still proceeds.

---

## OpenCode configuration

For **OpenCode** (v2.4+), put sampling parameters and `enable_thinking` / `reasoning_effort` under `"body"` (not `"settings"`, which `@ai-sdk/openai-compatible` drops from the HTTP payload) and set `"compatibility": {"reasoningField": "reasoning_content"}` so prior thinking blocks are sent back on follow-up turns and hit the live KV cache. Example `~/.config/opencode/opencode.json` covering all three served models:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "providers": {
    "shifter": {
      "package": "@ai-sdk/openai-compatible",
      "name": "shifter-780m",
      "settings": {
        "baseURL": "http://127.0.0.1:8000/v1",
        "apiKey": "local"
      },
      "models": {
        "qwen4-35b-a3b-shi4": {
          "name": "Qwen4-35B-A3B SHI4 (780M)",
          "compatibility": {
            "reasoningField": "reasoning_content"
          },
          "limit": {
            "context": 204800,
            "output": 16384
          },
          "body": {
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 20,
            "min_p": 0.0,
            "presence_penalty": 0.0,
            "repetition_penalty": 1.0
          },
          "variants": [
            {
              "id": "no-thinking",
              "body": {
                "enable_thinking": false,
                "temperature": 0.7,
                "top_p": 0.8,
                "top_k": 20,
                "min_p": 0.0,
                "presence_penalty": 1.5,
                "repetition_penalty": 1.0
              }
            }
          ]
        },
        "qwen3.6-35b-a3b-sq4": {
          "name": "Qwen3.6-35B-A3B SQ4 (780M)",
          "compatibility": {
            "reasoningField": "reasoning_content"
          },
          "limit": {
            "context": 204800,
            "output": 16384
          },
          "body": {
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 20,
            "min_p": 0.0,
            "presence_penalty": 0.0,
            "repetition_penalty": 1.0
          },
          "variants": [
            {
              "id": "coding",
              "body": {
                "temperature": 0.6,
                "top_p": 0.95,
                "top_k": 20,
                "min_p": 0.0,
                "presence_penalty": 0.0,
                "repetition_penalty": 1.0
              }
            },
            {
              "id": "general",
              "body": {
                "temperature": 1.0,
                "top_p": 0.95,
                "top_k": 20,
                "min_p": 0.0,
                "presence_penalty": 1.5,
                "repetition_penalty": 1.0
              }
            },
            {
              "id": "no-thinking",
              "body": {
                "enable_thinking": false,
                "temperature": 0.7,
                "top_p": 0.8,
                "top_k": 20,
                "min_p": 0.0,
                "presence_penalty": 1.5,
                "repetition_penalty": 1.0
              }
            }
          ]
        },
        "inkling-2-mini": {
          "name": "Inkling-2-Mini SHI4 + DSpark (780M)",
          "compatibility": {
            "reasoningField": "reasoning_content"
          },
          "limit": {
            "context": 204800,
            "output": 16384
          },
          "body": {
            "temperature": 1.0,
            "top_p": 1.0,
            "top_k": 0,
            "min_p": 0.0,
            "presence_penalty": 0.0,
            "repetition_penalty": 1.0,
            "reasoning_effort": "high"
          },
          "variants": [
            {
              "id": "no-thinking",
              "body": {
                "reasoning_effort": "none"
              }
            },
            {
              "id": "minimal",
              "body": {
                "reasoning_effort": "minimal"
              }
            },
            {
              "id": "low",
              "body": {
                "reasoning_effort": "low"
              }
            },
            {
              "id": "medium",
              "body": {
                "reasoning_effort": "medium"
              }
            },
            {
              "id": "high",
              "body": {
                "reasoning_effort": "high"
              }
            },
            {
              "id": "max",
              "body": {
                "reasoning_effort": "max"
              }
            }
          ]
        }
      }
    }
  }
}
```

---

## Direct CLI and verification gates

```sh
build/engine --model models/qwen4/Qwen4-35B-A3B-SHI4.gguf --engram models/qwen4/Qwen4-35B-A3B-engram-Q8_0.gguf_file --ids 760,6511,314,9338,369 --spec-k 3 --mtp-vocab 65536 --gen 64
build/engine --model models/inkling2/Inkling-2-Mini-SHI4.gguf --draft models/inkling2/Inkling-2-Mini-DSpark.gguf --ids 760,6511,314,9338,369 --spec-k 7 --gen 64
build/engine --model models/Qwen3.6-35B-A3B-SQ4.gguf --ids 760,6511,314,9338,369 --gen 32
```

- Flags: `[--engram PATH] [--mmproj PATH] [--draft PATH] [--prefill] [--gen N] [--spec-k K] [--mtp-vocab V] [--capacity N] [--chunk 4096] [--layers-per-submit 2] [--timing]`.
- Verification gates: `--check-decode`, `--check-mtp`, `--check-verify`, `--probe-vision`, `--trace`, `--layers`, `--probe`.
- Queue priority: By default `build/engine` runs on a dedicated **async-compute** Vulkan queue at **`VK_QUEUE_GLOBAL_PRIORITY_LOW_KHR`** (off the compositor's GFX ring, so the desktop stays responsive during prefill and decode; override with `ENGINE_GPU_QUEUE=gfx` or `ENGINE_GPU_PRIORITY=medium`). Prefill defaults to `--chunk 4096` (clamped to `--capacity`) and `--layers-per-submit 2`.
- Vision encode: every image prints `vision: encoding WxH (P patches, U tokens, layers/submit=...)` before the ViT work and `vision: encoded in N ms` after it, so a crash inside image encode is obvious in the log. The ViT is submitted one layer at a time by default, which keeps each submission far below the amdgpu ring watchdog. `ENGINE_VIT_LAYERS_PER_SUBMIT=N` submits it in N-layer chunks instead, and `ENGINE_VIT_LAYERS_PER_SUBMIT=0` submits the whole encoder at once; unset, empty or garbage keeps one layer per submission.
- Opt-in Qwen4 memory & speed environment variables:
  - `ENGINE_KV_Q8=1`: Enable Q8 KV cache (`-47%` KV memory, `272 B` vs `512 B` per head/position).
  - `ENGINE_DENSE_SQ=4` (or `5`): Quantize Qwen4 dense projections and shared experts for decode (`+15–30%` 1-tok decode, frees `~3 GB` on EXL3).
  - `ENGINE_MTP_VOCAB_FILE=<path>`: Override the MTP draft shortlist order with a custom token-ID file (e.g. `vocab/qwen4_mtp_it.txt`, see `docs/mtp-vocab.md`).
  - `ENGINE_NO_WMMA=1`: Force the non-WMMA RDNA2 Wave32 fallback path on RDNA3 GPUs (automatically selected on GPUs without `VK_KHR_cooperative_matrix`, such as Radeon 680M / `gfx1033`).
