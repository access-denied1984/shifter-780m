# Serving, API Extensions, and Direct CLI

Reference guide for `serve.py` (OpenAI-compatible HTTP server) and `build/engine` (standalone Vulkan CLI). For installation and quick-start model downloads, see [`README.md`](README.md).

---

## Supported model IDs and defaults

`serve.py` auto-detects the GGUF or EXL3 safetensors architecture, embedded/local tokenizer, Jinja chat template, EOS tokens, and tool-call / reasoning-tag parsers:

| Model checkpoint | Default `--name` | Drafter defaults | Companion files auto-detected next to `--model` |
|---|---|---|---|
| **Qwen4-35B-A3B (`EXL3`)** ([`turboderp/Qwen4-35B-A3B-exl3`](https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3)) | directory basename *(e.g. `qwen4-exl3-4.17bpw`)* | `--spec-k 3 --mtp-vocab 65536` | `tokenizer.json` + `chat_template.jinja` inside dir; engram & `mmproj-F16.gguf` in dir or `../qwen4/` |
| **Qwen4-35B-A3B (llama.cpp GGUF)** ([`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), see [`docs/gguf.md`](docs/gguf.md)) | `qwen4-35b-a3b-shi4` | `--spec-k 3 --mtp-vocab 65536` | second shard as `--engram`; `mmproj-F16.gguf` (`--mmproj`) |
| **Qwen4-35B-A3B (`SHI4`)** ([`chrisjaustin/Qwen4-35B-A3B-SHI4-GGUF`](https://huggingface.co/chrisjaustin/Qwen4-35B-A3B-SHI4-GGUF)) | `qwen4-35b-a3b-shi4` | `--spec-k 3 --mtp-vocab 65536` | `Qwen4-35B-A3B-engram-Q8_0.gguf_file` (`--engram`), `mmproj-F16.gguf` (`--mmproj`, disable with `--mmproj none`) |
| **Inkling-2-Mini** ([`chrisjaustin/Inkling-2-Mini-SHI4-GGUF`](https://huggingface.co/chrisjaustin/Inkling-2-Mini-SHI4-GGUF)) | `inkling-2-mini` | `--spec-k 7 --mtp-vocab 0` (when `--draft` is passed) | Pass `--draft models/inkling2/Inkling-2-Mini-DSpark.gguf` |
| **Qwen3.6-35B-A3B** ([`hif1000/Qwen3.6-35B-A3B-SQ4-GGUF`](https://huggingface.co/hif1000/Qwen3.6-35B-A3B-SQ4-GGUF)) | `qwen3.6-35b-a3b-sq4` | `--spec-k 3 --mtp-vocab 65536` | — |

Key `serve.py` flags:

- `--model PATH`, `--engram PATH`, `--mmproj PATH|none`, `--draft PATH`
- `--host 127.0.0.1`, `--port 8000`, `--name MODEL_ID`
- `--capacity 204800` (sparse virtual KV context limit reported as `max_model_len` in `/v1/models`)
- `--device INDEX|NAME` (select a Vulkan device by zero-based index or case-insensitive name substring; default: automatic integrated/discrete GPU selection)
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
- `--session-slots N`, `--session-max-tokens N` (park up to N conversations on the GPU so clients alternating between chats do not prefill them again)
- `--slots` / `--no-slots` (serve the llama.cpp-compatible `GET /slots` monitoring endpoint; default on), `--slot-save-path DIR` (directory for `POST /slots` save/restore state files; empty by default, which disables the slot actions)
- `--kv-budget N` (context positions whose KV may be held at once: the live conversation plus parked conversations and pinned prefixes; parked ones are dropped oldest first to stay within it; default `0` = `--capacity`). The KV lives in pinned GTT memory, so running out of RAM kills the engine instead of swapping: before the KV grows the server also checks `MemAvailable` and drops parked conversations, then pinned prefixes, and after a shorter conversation it gives unused KV pages back (`trim_kv`). Useful on 24 GB machines.
- `--idle-timeout SECONDS` (unload the model after this long without a request; the next one loads it again; default `0` = off; see [Unloading the idle model](#unloading-the-idle-model))
- `--keep-conversations off|unload|restart` (default `unload`: conversations are kept in `--cache-dir` while the model is unloaded, so they are not read again; `restart` also keeps them when the server is stopped, see [Conversations that survive a restart](#conversations-that-survive-a-restart); `off`, or an empty `--cache-dir`, loses them), `--conversation-max-age HOURS` (delete the files of `restart` this long after the last use of the conversation; default `168`)
- `--temperature`, `--top-p`, `--top-k` (defaults for requests that omit them: `0.6`, `0.95`, `20`), `--max-tokens N` (reply limit for requests without `max_tokens`, like llama-server `-n`; default `0` = to the end of the context)
- `--mtp-file PATH` (standalone MTP safetensors that replaces the checkpoint's MTP module)
- `/chat/completions`, `/completions` and `/models` are also served without the `/v1` prefix, for clients that call the base URL the way llama-server allows.
- `GET /health` answers `{"status": "ok", "loaded": true}`; `POST /unload` frees the model's memory at once (see [Unloading the idle model](#unloading-the-idle-model)).

Only one request runs at a time; ephemeral background utility prompts (such as title generation) run without clobbering the live KV cache. If a client disconnects mid-stream, the engine rewinds to the end of the prompt, so the abandoned partial answer never poisons the prefix cache; an edited resend of the last question reuses a checkpoint taken just before it, also after tool calls that followed it. With `--preempt`, a newer chat request also **preempts** the one in flight: the stale generation stops within one decode round (or one 4096-token prefill chunk), the engine rewinds to the longest consistent snapshot, and the stopped request gets a `request_superseded` error (HTTP 409, or an SSE error event once streaming). Use it for a single interactive user whose client does not close abandoned streams; leave it off when several clients share the server, since without it requests queue as before.

---

## Thinking and sampling parameters

- **Qwen4-35B-A3B** ([`chrisjaustin/Qwen4-35B-A3B-SHI4-GGUF`](https://huggingface.co/chrisjaustin/Qwen4-35B-A3B-SHI4-GGUF)) supports both binary `enable_thinking` (`true`/`false`) and OpenAI `reasoning_effort` (`"none"`/`"off"`/`"disabled"` → `"off"`, `"minimal"`/`"low"` → `"low"`, `"medium"`/`"high"` → `"high"`, `"xhigh"`/`"max"` → `"xhigh"`), top-level or inside `chat_template_kwargs` / `reasoning.effort`.
- **Inkling-2-Mini** ([`chrisjaustin/Inkling-2-Mini-SHI4-GGUF`](https://huggingface.co/chrisjaustin/Inkling-2-Mini-SHI4-GGUF)) supports continuous `reasoning_effort` (`0.0–0.99`, or presets `"none"`=`0`, `"minimal"`=`0.1`, `"low"`=`0.2`, `"medium"`=`0.7`, `"high"`=`0.9` default, `"xhigh"`/`"max"`=`0.99`) and a hard no-think prefill when thinking is turned off without `tools`.
- **Qwen3.6-35B-A3B** ([`hif1000/Qwen3.6-35B-A3B-SQ4-GGUF`](https://huggingface.co/hif1000/Qwen3.6-35B-A3B-SQ4-GGUF)) uses a binary thinking toggle (on by default): `chat_template_kwargs.enable_thinking`, top-level `enable_thinking`, or `reasoning_effort` (`"none"`/`"off"`/`"disabled"` off; `"minimal"`..`"max"` on).
- **Multi-turn thinking preservation:** `preserve_thinking` (top-level or in `chat_template_kwargs`, defaults to `true`; disable globally with `--no-preserve-thinking`).
- **Sampling parameters** (supported on `/v1/chat/completions` and `/v1/completions`, lossless with speculative decoding):
  - `temperature` (default `0.6`, `<= 0` for greedy), `top_p` (default `0.95`), `top_k` (default `20`), `min_p` (default `0.0`), `presence_penalty` (default `0.0`), `repetition_penalty` (default `1.0`, applied over generated tokens), and `seed`.
- **Reply length:** `max_completion_tokens` or `max_tokens`; without either the reply may run to the end of the context (`--capacity`), as with the OpenAI API and llama-server, so long reasoning is not cut short.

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
| `cache` | string | Prefix cache source (`"miss"`, `"live@N"`, `"snap@N"`, `"pinned@N"`, `"disk@N"`, `"session@N"`, `"file@N"`, or `"ephemeral"`) |
| `percent` | float | Completion percentage (`0.0`–`100.0`) |
| `tok_s` | float | Average prefill throughput so far (`done / elapsed_s`) |
| `elapsed_s` | float | Wall seconds elapsed since prefill started |
| `eta_s` | float | Estimated seconds remaining (`(total - done) / tok_s`, or `0.0` when complete / unknown) |

Client notes:

- **Backwards-compatible:** Standard OpenAI clients ignore `prefill` and treat `delta: {}` + `finish_reason: null` as a no-op heartbeat (which also prevents client TTFT timeouts on large prompts).
- **Completion signal:** If a request's prefill lasts long enough (`>= 0.5 s`) to emit progress chunks, one final chunk with `done == total`, `percent == 100.0`, and `eta_s == 0.0` is emitted before token generation begins. Short/fully-cached prompts under `0.5 s` emit no extra chunks.
- **Opt-out:** Set `"prefill_progress": false` or `"stream_options": {"include_prefill": false}` in the request JSON to suppress `prefill` chunks.

---

## Timings and metrics

Read `timings` from the chat or text completion object, or from the final chat
SSE chunk. Prompt speed counts the newly evaluated tokens (`prompt_n`). Cached
tokens are reported separately in `cache_n`. Decode speed counts
`max(predicted_n - 1, 0)` steps because the first token uses prefill logits.

When the worker proposes tokens, `draft_n` counts proposals, `draft_n_accepted`
counts accepted proposals and `draft_rounds` counts calls that proposed at least
one token. A rejected proposal still counts. A target-only fallback adds no round.

`GET /metrics` returns Prometheus text format 0.0.4. Metrics are shared by all
clients of this server process and reset when it restarts. They contain no
prompts, generated text or per-request labels.

- `shifter_requests_total` and `shifter_in_flight` count POSTs received and currently
  active, including time queued. Errors (including preemptions) and detected
  disconnects are tracked in `shifter_errors_total` and `shifter_disconnects_total`.
- Completed generations on chat, text and Responses endpoints add to
  `shifter_<field>_total` for `cache_n`, `prompt_n`, `prompt_ms`, `predicted_n`,
  `predicted_ms` and the three draft fields. This work counts even if the final
  write fails. The Responses API keeps its existing response format.
- `shifter_prompt_per_second` and `shifter_predicted_per_second` show the latest
  generation's rates. For accepted tokens per round, divide the increase in
  `shifter_draft_n_accepted_total` by the increase in `shifter_draft_rounds_total`
  over the same interval. Skip intervals with zero rounds or a process restart.

## Responses API (OpenAI `/v1/responses`)

`POST /v1/responses` (and the un-prefixed `POST /responses`) speaks the OpenAI **Responses API**. `serve.py` converts the request into the same chat-completions body handled by `/v1/chat/completions`, runs the shared generation pipeline, and formats the result as a Responses object or its SSE event stream.

### Request

- `input` (required): a string (→ a user message) or an array of **input items**.
- `instructions`: a string → a leading `system` message.
- `tools`: array of `{"type": "function", "function": {...}}`. Non-function tools are skipped; each function tool gets `"strict": true` added.
- `max_output_tokens`: mapped to chat `max_tokens`.
- `reasoning.effort`: mapped to `reasoning_effort`.
- `text.format`: `json_schema` → `response_format` (`json_schema` with the schema's `type` removed), `json_object`/`text` → `response_format` as-is.
- `extra_params`: merged into the chat body (e.g. `seed`, `min_p`).
- `previous_response_id`: **not supported** — rejected with `400`.

Input items:

| Item | Fields | Becomes |
|---|---|---|
| `input_message` | `role` (`user`/`system`/`developer`), `content`: `[{"type": "input_text", "text": ...}, {"type": "input_image", "image_url": ...}]` | a `user`/`system`/`developer` message |
| `message` | `role: "assistant"`, `type: "message"`, `content` (string, or an array of `{"type": "output_text"/"input_text", "text": ...}` / `{"type": "refusal", "refusal": ...}`) | an assistant message (merged into the preceding assistant turn when one is present) |
| `function_call` | `type: "function_call"`, `name`, `arguments`, `call_id` | an assistant tool call |
| `function_call_output` | `type: "function_call_output"`, `call_id`, `output` (`string`, or `input_text`/`input_image` parts) | a `tool`-role message |
| `reasoning` | `type: "reasoning"`, `summary`, `content: [{"text": ...}]` | `reasoning_content` on the preceding assistant turn |

`input_file` items are rejected.

### Non-streaming response

`200` with a `response` object:

```json
{
  "id": "resp_0123456789abcdef0123456789abcdef",
  "object": "response",
  "status": "completed",
  "created_at": 1733338000,
  "completed_at": 1733338001,
  "model": "qwen4-35b-a3b-shi4",
  "incomplete_details": null,
  "output": [
    {"id": "rs_…", "type": "reasoning", "summary": [],
     "content": [{"type": "reasoning_text", "text": "..."}], "encrypted_content": "", "status": "completed"},
    {"id": "msg_…", "type": "message", "role": "assistant", "status": "completed",
     "content": [{"type": "output_text", "annotations": [], "logprobs": [], "text": "..."}]}
  ],
  "usage": {"input_tokens": 42, "output_tokens": 17, "total_tokens": 59,
            "input_tokens_details": {"cached_tokens": 0}}
}
```

- Item ids: reasoning `rs_`, message `msg_`, function call `fc_`; a function call's `call_id` is `call_…`.
- `status`: `completed`, or `incomplete` with `incomplete_details: {"reason": "max_output_tokens"}` when `max_output_tokens` cut the reply short.
- `usage`: `input_tokens`, `output_tokens`, `total_tokens`, `input_tokens_details.cached_tokens`, and `output_tokens_details.reasoning_tokens` when reasoning was produced.

### Streaming

`"stream": true` emits an SSE stream of named events (`event: <type>` + `data: <json>`), one frame per event, with no `[DONE]` sentinel — the stream ends with a terminating zero-length chunk, like the chat stream:

```
event: response.created
data: {"type": "response.created", "response": {"id": "resp_…", "object": "response", "status": "in_progress"}}

event: response.output_item.added
data: {"type": "response.output_item.added", "output_index": 0, "item": {…}}
```

Event order (skipped events omitted): `response.created` → `response.in_progress`; per reasoning block `response.output_item.added` → `response.reasoning_text.delta` ×N → `response.output_item.done`; per message `response.output_item.added` → `response.content_part.added` → `response.output_text.delta` ×N → `response.output_text.done` → `response.content_part.done` → `response.output_item.done`; per tool call `response.output_item.added` → `response.function_call_arguments.done` (unless the call is itself incomplete) → `response.output_item.done`. The terminal event is `response.completed` (or `response.incomplete` when truncated), carrying the full `output` and `usage`.

### Behavior notes

- **Shared pipeline:** thinking (`enable_thinking`/`reasoning_effort`), tool calls, image input, speculative decoding, and background compaction behave exactly as on `/v1/chat/completions`. (Responses streaming does not emit the chat `prefill` progress heartbeats.)
- **Validation before streaming:** a missing `input`, an unrecognized input item, or a `previous_response_id` returns a clean JSON `400` before any stream bytes are written.
- **Truncation:** `max_output_tokens` that ends generation first yields `status: incomplete` / `incomplete_details.reason: max_output_tokens`, matching the Responses contract.

---

## Streaming errors and worker recovery

- `POST /v1/chat/completions` with `"stream": true` commits the `200` chunked SSE response before prompt prefill. If the request fails after that point, the stream carries a single error event and a terminating zero-length chunk instead of a second HTTP status line:

  ```
  data: {"error": {"message": "engine exited", "type": "server_error"}}

  0
  ```

  The error event replaces the `data: [DONE]` sentinel, so treat the error event or the closed chunked body as the end of the stream. Failures before streaming starts keep the normal JSON error response (`400` for request validation, `500` for engine failures, `503` when an unloaded model does not fit in memory or a server with `--keep-conversations restart` is stopping). A successful stream still ends with `data: [DONE]` followed by the terminating chunk.
- If the engine worker exits, its pipes break, it writes output that is not a JSON reply, or it reports an error the server does not recognize as input validation, the server retires it, starts a replacement with the same argv, and fails the in-flight request without replaying it, since output may already have been streamed. Each retirement advances an internal worker generation and drops live KV bookkeeping and GPU pin slots. Disk prefix snapshots and the background-compaction idle gate survive, and later requests reload the disk snapshots. Background compaction candidates created by a retired worker are discarded without sending cleanup requests to the failed worker.
- Worker error replies that reject a request before changing worker state (the capacity check, a generation op before any feed, an unknown op, or an unparseable request line) return `400` and keep the worker running. Any such rejection also drops the server's live KV bookkeeping, so the next request resets and refeeds instead of reusing a prefix the worker may no longer hold. Other worker errors retire the worker, because their state effects cannot be verified.
- If a replacement worker fails to start, including when it replies with an error or an incomplete startup hello, that request fails with the original error and a later retirement retries the spawn. Worker startup has no timeout, and there is no inference timeout: a worker that hangs while loading or running a kernel blocks the request. Worker termination is bounded: the server sends SIGTERM (with `--keep-conversations restart` SIGKILL at once), waits 5 s, then sends SIGKILL and waits 5 s more. A worker that survives the kill is logged to stderr and abandoned so recovery still proceeds. An unload first gives the worker up to 30 s to exit by itself.

---

## Unloading the idle model

The engine worker keeps the model in memory until the server exits. With `--idle-timeout SECONDS` the server stops the worker after that long without a request, which frees the memory; the HTTP server stays up and the next request that needs the engine loads the model again. The time starts when the last generation request ends, whatever way it ends, so a long reply is never cut. Slot restores count as use; `GET /health`, `/v1/models`, `/metrics` and `/slots` do not, and they never load the model.

- `POST /unload` unloads at once, with or without `--idle-timeout`: `200 {"loaded": false}`, also when the model is already unloaded, or `503 unavailable_error` while a request is running or waiting (or background compaction is working).
- `GET /health` reports `"loaded"`: `false` while the model is unloaded or loading.
- **Conversations are kept on disk while the model is unloaded.** The live conversation and those parked with `--session-slots` are written to `<cache-dir>/conversations` before the worker stops. Each is loaded again by the next request that continues it (`cache` label `file@N`), which then reads only the last reply and the new message. If the last question of the live conversation is edited instead, only the part from that question on is read, provided at least 2048 tokens come before it; the parked ones do not have this and are read from the start then.
  - At most four are kept, the least recently used are dropped first. Not kept are conversations with images, those under 2048 tokens, and those for which memory or disk space is short; the log names the reason, and their next request reads the whole prompt.
  - Unless `--keep-conversations restart` is set, they last until they are continued, dropped or erased, and at the latest until the server ends. The files hold the conversation's text as KV and state. They have no name in the file system: nobody finds them there, and they are gone when the server ends. Only a server stopped or killed in the middle of a save leaves a file behind; a later start removes it once it is 10 minutes old.
  - Each file takes the conversation's tokens times the `kv_pos_bytes` the worker reports at startup, plus the recurrent state (about 64 MiB). The state before the last question is a second file of that size. Twice the first part and 320 MiB must be free on the disk to save it. Loading needs memory for up to two copies of the conversation's KV; if that is not available, the prompt is read again.
  - A request that arrives during the saves waits for the current one and stops the unload; `POST /unload` then answers `503`. Saving and loading send no progress, so a `--worker-stall-timeout` shorter than that ends the worker, and the conversations not yet saved, or the one being loaded, are lost.
  - `--keep-conversations off` writes nothing: the next request of every conversation reads the whole prompt again.
- System prompts saved in `--cache-dir` survive in any case and are loaded from disk.
- The first request afterwards waits until the model is loaded, then for its prefill; a stream sends no progress while the model loads. The load time is not part of `prompt_ms` or of the prompt speed in `timings` and `/metrics`. A request that fails validation, such as a prompt longer than `--capacity`, does not load the model.
- Before loading again the server compares `MemAvailable` with what loading the model took from it, or with what the unload gave back if that was less. If less is available, the request fails with `503 unavailable_error` (an SSE error event once streaming) and a message with both numbers; the next request tries again.
- While unloaded, `POST /slots/0?action=save` fails with "the model is not loaded", `erase` answers `n_erased: 0` without loading the model but deletes the kept conversations, and `restore` loads it.

### Conversations that survive a restart

With `--keep-conversations restart` the files keep their names in `<cache-dir>/conversations`, and they are also written when the server is stopped with SIGTERM or Ctrl-C. The next server lists them at start without loading any; the first request that continues a conversation loads it, as after an unload. What is saved, what is not and the memory and disk space it takes are the same as for an unload.

- **The text of your conversations stays on the disk**, as token ids in a `.json` and as KV and state in a `.kv`; a `.state` holds the recurrent state before the last question. Only the user who runs the server can read them (directory `0700`, files `0600`). A file stays after it was loaded, until a longer save of the same conversation replaces it.
- **How long:** at most four conversations in the directory, over all models, each until `--conversation-max-age HOURS` (default `168`, a week) after its last use: the end of the last request that used it, not the time it was written. A server checks this at start, whatever its `--keep-conversations`, after every save, and once a minute while it runs, also while the model is unloaded; a request that is running delays the check. **While no server runs, nothing is deleted**: files that are too old then stay on the disk until the next start, which deletes them before it could load one. If they must go in time, delete them yourself, for example from a timer. Time that the machine sleeps between the last use and the save does not count.
- **To erase them**, use [`POST /slots/0?action=erase`](#slot-actions-post-slots0actionsaverestoreerase) (it needs `--slot-save-path`), which deletes the files of the live conversation, or, if it has none, those of all conversations this server knows. An older version of a conversation whose history was edited, and files of [another setup](#conversations-that-survive-a-restart), can stay. Only deleting the directory while no server runs removes everything.
- **A file is only used by the same setup:** the same model, drafter, engram, mmproj and MTP files and the same engine binary and shaders (name, size and modification time), the same engine options except `--capacity`, and the same `ENGINE_*`, `QWEN4_*`, `QWEN36_*` and `EXL3_*` environment variables. After a change the conversations are read again; the old files stay until the limits above remove them, and are used again if the change is undone. A conversation that does not fit in a smaller `--capacity` is ignored.
- A file that is damaged, that the worker refuses or that makes it exit is deleted, and the prompt is read again. Without its `.state` a conversation can still be continued, unless that file made the worker exit. Nothing forces the data to the disk, so a power loss soon after a save can cost the files; a checksum finds that out.
- **Stopping takes longer**, because the conversations are written first. A running request ends at its next token, or at its next feed call while the prompt is read, and waiting ones right after it, all with `503 unavailable_error` (an SSE error event once streaming). Further SIGTERMs are ignored. A Ctrl-C more than a second after the first signal gives up: it kills the worker and the server exits with code 130.
  - The supervisor must allow for that time before it sends SIGKILL: `TimeoutStopSec` of systemd, `unloadTimeout` of llama-swap, `docker stop -t`. The saves themselves have no time limit. A stop that is cut short loses the conversations not yet written; the live one is written first, then the parked ones, the most recently used first.
  - With an `--idle-timeout` shorter than the usual pause before a stop, the conversations are already on the disk and there is nothing left to write.
  - The worker cannot be interrupted within one feed call, and without `--preempt` a long prompt is read in one or a few of them. If it does not finish within 5 s, or the model is still being loaded or an unload is still writing then, the server kills the worker, and only what was written before survives.

---

## llama.cpp-compatible slot status and actions (`GET /slots`, `POST /slots/:id_slot`)

`GET /slots` answers in llama.cpp's slot format, so llama.cpp-aware clients and load gates can poll shifter-780m like a llama-server. shifter runs a single sequence at a time, so the array always holds exactly one slot (id `0`); `--no-slots` turns the endpoint off (it then answers `501 not_supported_error`, like llama.cpp):

```json
[{"id": 0, "n_ctx": 204800, "speculative": true, "is_processing": false}]
```

- `is_processing` is live: it is true while any generation is in flight — the foreground-request counter that `/v1/chat/completions` and `/v1/responses` bracket around generation, or the live counters published by every generation path (raw `/v1/completions` and ephemeral runs included). `?fail_on_no_slot` closes the gate on the same condition.
- The slot's token fields — `n_prompt_tokens`, `n_prompt_tokens_processed`, `n_prompt_tokens_cache`, `next_token[0].n_decoded` — are live while a request is in flight (every generation path, including raw `/v1/completions` and ephemeral runs), and describe the most recently *completed* request when idle. `n_prompt_tokens_cache` may be absent in the first moments of a prefill, before the engine reports the cache state.
- The slot's task fields — `id_task`, `params`, `prompt`, `generated`, and the `next_token` extras `has_next_token`, `has_new_line`, `n_remain` — follow llama.cpp's `task`/`task_prev` shape: live while a request is in flight, describing the most recently completed request when idle. `id_task` is a per-run counter; `params` is the request's sampling parameters; `prompt` is the rendered prompt text and `generated` the generated answer, so **`/slots` exposes conversation content and must be treated as sensitive** (llama.cpp's detokenized prompt does the same). `has_next_token` is false when the run ended on the token limit or a full stop sequence; `n_remain` is `-1` when the request has no token limit.
- The slot payload carries only llama.cpp fields: no `timings` extension (llama.cpp reports throughput via `/metrics`; shifter's response-level `timings` still rides along in response bodies).
- `GET /slots?fail_on_no_slot=1` answers `503` while the slot is busy, so it can be used as a load gate.

### Slot actions (`POST /slots/0?action=save|restore|erase`)

With `--slot-save-path DIR` set, `POST /slots/0?action=...` mirrors llama.cpp's slot actions on the single slot: `save` and `restore` take a `{"filename": "..."}` body (validated with llama.cpp's `fs_validate_filename` rules: one filename component, no path separators), `erase` takes no body. Results match llama.cpp's shapes: `{id_slot, filename, n_saved, n_written, timings: {save_ms}}`, `{id_slot, filename, n_restored, n_read, timings: {restore_ms}}`, `{id_slot, n_erased}`. Errors use llama.cpp's `format_error_response` shape (`501` without `--slot-save-path`, `400` for invalid slot ID / action / filename, `400 "Unable to restore slot: ..."` for a bad save file).

Deliberate deviations from llama.cpp, all documented here:

- **A busy slot answers `503 unavailable_error`** instead of llama.cpp deferring the task until the slot is free (shifter has no task queue).
- **The save file is shifter-internal**: the worker's KV snapshot (`<filename>`) plus a token-list sidecar (`<filename>.json`, validated by model fingerprint and KV layout). Saves and restores interoperate only between shifter servers of the same model — not with llama.cpp's state format.
- **Saving an empty slot fails** (`500 "Unable to save slot: the slot holds no conversation"`): the worker refuses empty snapshots; llama.cpp would save an empty state.
- **Only the end-of-conversation state is saved**: the KV+state at the last token plus the token list. The state-only split checkpoints are not preserved, so a restored conversation reuses its live prefix and rebuilds checkpoints on the next request.
- **Erase also deletes the live conversation's file** kept over an [unload](#unloading-the-idle-model) or a [restart](#conversations-that-survive-a-restart). When it is not clear which file that is, for example while the model is unloaded, all of them are deleted.
- **Restore replaces the live conversation** (and any paused background candidate is brought back first, then replaced); llama.cpp's restore likewise overwrites the slot.
- **Vision models cannot save**: the worker refuses snapshots of multimodal-rope state (`500 "Unable to save slot: vision slot state cannot be saved"`). Supporting this would require engine changes.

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

- Flags: `[--engram PATH] [--mmproj PATH] [--draft PATH] [--device INDEX|NAME] [--prefill] [--gen N] [--spec-k K] [--mtp-vocab V] [--capacity N] [--chunk 4096] [--layers-per-submit 2] [--timing]`.
- Vulkan device selection: with multiple devices, use `build/engine --device 1 ...` for the second enumerated device, or `build/engine --device Radeon ...` for a unique case-insensitive name match. `serve.py --device INDEX|NAME ...` forwards the same value to its engine worker, including worker restarts. An unknown or ambiguous name fails at startup and lists the available `index:name` pairs; omit the flag to keep the automatic device choice.
- Verification gates: `--check-decode`, `--check-mtp`, `--check-verify`, `--probe-vision`, `--trace`, `--layers`, `--probe`.
- Queue priority: By default `build/engine` runs on a dedicated **async-compute** Vulkan queue at **`VK_QUEUE_GLOBAL_PRIORITY_LOW_KHR`** (off the compositor's GFX ring, so the desktop stays responsive during prefill and decode; override with `ENGINE_GPU_QUEUE=gfx` or `ENGINE_GPU_PRIORITY=medium`). Prefill defaults to `--chunk 4096` (clamped to `--capacity`) and `--layers-per-submit 2`.
- Vision encode: every image prints `vision: encoding WxH (P patches, U tokens, layers/submit=...)` before the ViT work and `vision: encoded in N ms` after it, so a crash inside image encode is obvious in the log. The ViT is submitted one layer at a time by default, which keeps each submission far below the amdgpu ring watchdog. `ENGINE_VIT_LAYERS_PER_SUBMIT=N` submits it in N-layer chunks instead, and `ENGINE_VIT_LAYERS_PER_SUBMIT=0` submits the whole encoder at once; unset, empty or garbage keeps one layer per submission.
- Opt-in Qwen4 memory & speed environment variables:
  - `ENGINE_KV_Q8=1`: Enable Q8 KV cache (`-47%` KV memory, `272 B` vs `512 B` per head/position).
  - `ENGINE_KV_Q4=1`: Enable Q4 KV cache for Qwen4 (`-72%` KV memory, `144 B` vs `512 B` per head/position; 128 packed int4 bytes + 8 FP16 block scales). If both Q4 and Q8 are enabled, Q8 takes precedence and a warning is printed.
  - `ENGINE_DENSE_SQ=4` (or `5`): Quantize Qwen4 dense projections and shared experts for decode (`+15–30%` 1-tok decode, frees `~3 GB` on EXL3).
  - `ENGINE_MTP_VOCAB_FILE=<path>`: Override the MTP draft shortlist order with a custom token-ID file (e.g. `vocab/qwen4_mtp_it.txt`, see `docs/mtp-vocab.md`).
  - `ENGINE_NO_WMMA=1`: Force the non-WMMA RDNA2 Wave32 fallback path on RDNA3 GPUs (automatically selected on GPUs without `VK_KHR_cooperative_matrix`, such as Radeon 680M / `gfx1033`).
