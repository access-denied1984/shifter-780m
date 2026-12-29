"""HTTP request handling for the shifter-780m server."""

import json
import os
import sys
import time
import urllib.parse
import uuid
from http.server import BaseHTTPRequestHandler

from shifter_serve.engine import (
    ClientGone,
    Preempted,
    SlotBusy,
    SlotRestoreError,
    SlotSaveError,
    WorkerFailure,
)
from shifter_serve.generation import Model, THINK_CLOSE_TAG
from shifter_serve.metrics import Metrics
from shifter_serve.output import (
    TOOL_CLOSE_TAG,
    TOOL_OPEN_TAG,
    InklingParser,
    parse_tool_calls,
    parse_tool_calls_at,
)
from shifter_serve import responses as responses_api


def _think_close_index(held):
    """Index of a think-close tag that ends the reasoning block, or None.

    Not used for Qwen4, where Model.run reports the close by its token.

    Matches llama.cpp: the block ends at ``\\n</think>`` (the tag at the start of
    a line) or at a bare ``</think>``. Streaming feeds the tag in as its own
    token, so a real close sits at the start of the buffer, at the start of a
    line, or just arrived at the end of the buffer. A tag found mid-line (text
    before and after it) is not a close and returns None so the caller keeps it
    as reasoning instead of closing early and leaking reasoning into the answer.
    """
    i = held.find(THINK_CLOSE_TAG)
    while i >= 0:
        if i == 0 or held[i - 1] == "\n" or i + len(THINK_CLOSE_TAG) == len(held):
            return i
        i = held.find(THINK_CLOSE_TAG, i + 1)
    return None


def _is_slots_request(path):
    """True for the /slots endpoint, with or without a query string."""
    return path.split("?", 1)[0].rstrip("/") == "/slots"


_SLOT_FILENAME_FORBIDDEN = frozenset(':*?"<>|/\\')
_SLOT_FILENAME_SPECIAL = frozenset((0xFF0E, 0x2215, 0x2216, 0xFFFD, 0xFEFF))


def valid_slot_filename(name):
    """True when `name` is safe as one filename component, mirroring llama.cpp's
    fs_validate_filename (no subdirectories): non-empty, at most 255 bytes, no
    control characters, no path separators or shell-illegal characters, no
    Unicode look-alikes of them, no leading/trailing space, no trailing dot and
    no ".." anywhere. ("." is covered by the trailing-dot rule.)"""
    if not isinstance(name, str) or not name:
        return False
    try:
        if len(name.encode("utf-8")) > 255:
            return False
    except UnicodeEncodeError:
        return False  # lone surrogates
    for c in name:
        o = ord(c)
        if (o <= 0x1F or o == 0x7F or 0x80 <= o <= 0x9F or
                o in _SLOT_FILENAME_SPECIAL or c in _SLOT_FILENAME_FORBIDDEN):
            return False
    if name.startswith(" ") or name.endswith((" ", ".")):
        return False
    return ".." not in name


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


def api_path(path):
    """Request path without trailing slash; also accepts /chat/completions etc. without /v1
    (some agent clients call the base URL without /v1, as llama-server allows)."""
    p = path.split("?", 1)[0].rstrip("/")
    if p in ("/models", "/chat/completions", "/completions"):
        p = "/v1" + p
    return p


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    model: Model = None
    metrics = Metrics()
    _stream_started = False
    _stream_done = False
    _stream_open = False   # a chunked response is in progress
    _responded = False     # a complete response (stream or JSON) was already sent

    def log_message(self, fmt, *a):
        sys.stderr.write("%s %s\n" % (self.address_string(), fmt % a))

    def log_request(self, code='-', size='-'):
        if _is_slots_request(self.path):
            return  # /slots is polled often; its access log would drown real traffic
        super().log_request(code, size)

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
        if api_path(self.path) == "/metrics":
            payload = self.metrics.exposition()
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        elif api_path(self.path) == "/v1/models":
            # max_model_len (as vLLM gives it): the longest conversation the
            # server takes, its --capacity, so a client can size its own limit.
            self.send_json(200, {"object": "list", "data": [
                {"id": self.model.name, "object": "model", "owned_by": "local",
                 "max_model_len": self.model.engine.capacity}]})
        elif api_path(self.path) in ("/health", ""):
            self.send_json(200, {"status": "ok"})
        elif _is_slots_request(self.path):
            # llama.cpp-compatible slots endpoint. shifter runs one sequence at
            # a time, so this is always a single slot.
            # ?fail_on_no_slot=<any non-empty value> answers 503 while the slot
            # is busy (a load gate), matching llama.cpp's non-empty check. Busy
            # means the foreground counter or any in-flight run (live_stats),
            # so raw /v1/completions and ephemeral runs close the gate too.
            if not self.model.endpoint_slots:
                self.send_json(501, {"error": {"code": 501,
                                               "message": "This server does not support slots endpoint. Start it with `--slots`",
                                               "type": "not_supported_error"}})
                return
            qs = self.path.split("?", 1)[1] if "?" in self.path else ""
            params = urllib.parse.parse_qs(qs, keep_blank_values=True)
            if (params.get("fail_on_no_slot", [""])[0] != ""
                    and (self.model.engine.fg_waiting > 0
                         or self.model.live_stats is not None)):
                self.send_json(503, {"error": {"code": 503,
                                               "message": "no slot available",
                                               "type": "unavailable_error"}})
            else:
                self.send_json(200, self.model.slots_payload())
        else:
            self.send_json(404, {"error": {"message": "not found"}})

    def do_POST(self):
        self._stream_started = False
        self._stream_done = False
        self._stream_open = False
        self._responded = False
        self.metrics.begin()
        failure = "errors"
        try:
            n = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(n) or b"{}")
            path = api_path(self.path)
            if path == "/v1/chat/completions":
                self.chat(body)
            elif path == "/v1/completions":
                self.completion(body)
            elif path in ("/v1/responses", "/responses"):
                self.responses_post(body)
            elif path.startswith("/slots/"):
                self.slots_post(body, path)
            else:
                self.send_json(404, {"error": {"message": "not found"}})
                return
            failure = None
        except Preempted:
            # Answer the superseded request (an SSE error event if its stream is
            # open) so its client does not wait on a keep-alive connection.
            sys.stderr.write("chat: preempted by a newer request\n")
            self._send_error(409, "request superseded by a newer request", "request_superseded")
        except ClientGone:
            # Client switched sessions/reloaded mid-stream; generation stops and the
            # engine is rolled back to the prompt state, so nothing to report.
            failure = "disconnects"
            sys.stderr.write("chat: client disconnected mid-stream\n")
        except (BrokenPipeError, ConnectionError):
            failure = "disconnects"
        except (ValueError, KeyError, TypeError) as e:
            self._send_error(400, str(e), "invalid_request_error")
        except Exception as e:  # engine failure or any other server fault
            self._send_error(500, str(e), "server_error")
        finally:
            self.metrics.end(failure)

    def slots_post(self, body, path):
        """POST /slots/:id_slot?action=save|restore|erase — llama.cpp-compatible
        slot actions on the single slot (id 0).

        Deviations from llama.cpp, all deliberate: a busy slot answers 503
        instead of deferring the task (shifter has no task queue); the save
        file is shifter-internal (.kv snapshot + .json meta), so saves and
        restores interoperate only between shifter servers of the same model;
        saving an empty slot fails (the worker refuses empty snapshots).
        """
        def err(code, message, type_):
            self.send_json(code, {"error": {"code": code, "message": message, "type": type_}})

        m = self.model
        if not m.slot_save_path:
            err(501, "This server does not support slots action. Start it with `--slot-save-path`",
                "not_supported_error")
            return
        try:
            id_slot = int(path.split("/slots/", 1)[1])
        except ValueError:
            id_slot = -1
        if id_slot != 0:
            err(400, "Invalid slot ID", "invalid_request_error")
            return
        qs = self.path.split("?", 1)[1] if "?" in self.path else ""
        action = urllib.parse.parse_qs(qs, keep_blank_values=True).get("action", [""])[0]
        if action not in ("save", "restore", "erase"):
            err(400, "Invalid action", "invalid_request_error")
            return
        filename = body.get("filename") if isinstance(body, dict) else None
        if action != "erase" and not valid_slot_filename(filename):
            err(400, "Invalid filename", "invalid_request_error")
            return
        if m.engine.fg_waiting > 0 or m.live_stats is not None:
            err(503, "no slot available", "unavailable_error")
            return
        t0 = time.monotonic()
        try:
            if action == "save":
                kv_path = os.path.join(m.slot_save_path, filename)
                n_saved, n_written = m.engine.save_slot_state(kv_path)
                self.send_json(200, {"id_slot": 0, "filename": filename, "n_saved": n_saved,
                                     "n_written": n_written,
                                     "timings": {"save_ms": (time.monotonic() - t0) * 1000.0}})
            elif action == "restore":
                kv_path = os.path.join(m.slot_save_path, filename)
                n_restored, n_read = m.engine.restore_slot_state(kv_path)
                self.send_json(200, {"id_slot": 0, "filename": filename, "n_restored": n_restored,
                                     "n_read": n_read,
                                     "timings": {"restore_ms": (time.monotonic() - t0) * 1000.0}})
            else:
                self.send_json(200, {"id_slot": 0, "n_erased": m.engine.erase_slot_state()})
        except SlotBusy:
            err(503, "no slot available", "unavailable_error")
        except SlotSaveError as e:
            err(500, "Unable to save slot" + (": " + str(e) if e.args and e.args[0] else ""),
                "server_error")
        except SlotRestoreError as e:
            err(400, "Unable to restore slot: " + str(e), "invalid_request_error")
        except (WorkerFailure, OSError) as e:
            err(500, str(e), "server_error")

    def sse(self, obj):
        data = ("data: " + json.dumps(obj, ensure_ascii=False) + "\n\n").encode()
        try:
            self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
            self.wfile.flush()
        except OSError as e:
            raise ClientGone from e

    def sse_resp(self, event):
        """Write one Responses API SSE frame: an ``event:`` line plus the
        ``data:`` line. The Responses wire format names each event with an
        ``event:`` field (the chat-completions stream is data-only); the JSON
        payload also carries the same name in its ``type`` field."""
        name = event.get("type", "message")
        data = ("event: " + name + "\ndata: " + json.dumps(event, ensure_ascii=False) + "\n\n").encode()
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

    def end_resp_stream(self):
        """Terminate a Responses API chunked stream. Unlike chat completions,
        the Responses stream has no ``[DONE]`` sentinel (llama.cpp ends it the
        same way), so only the terminating chunk is written."""
        self._stream_open = False
        self._stream_done = True
        self._responded = True
        try:
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        except OSError as e:
            raise ClientGone from e

    def _build_usage(self, m, stats, reasoning_text):
        eff_toks = stats["effective_prompt_tokens"]
        orig_toks = stats["original_prompt_tokens"]
        report_eff = m.compaction_config.report_effective_usage
        prompt_toks = eff_toks if report_eff else orig_toks
        comp_toks = stats["completion_tokens"]
        r_clean = (reasoning_text or "").strip("\n")
        reasoning_toks = m._count_text_tokens(r_clean) if r_clean else 0
        usage = {
            "prompt_tokens": prompt_toks,
            "completion_tokens": comp_toks,
            "total_tokens": prompt_toks + comp_toks,
            "prompt_tokens_details": {"cached_tokens": stats["cached_tokens"]},
            "completion_tokens_details": {"reasoning_tokens": reasoning_toks},
        }
        if stats.get("compaction") is not None:
            usage["shifter_compaction"] = stats["compaction"]
        return usage

    def _build_timings(self, stats):
        """llama.cpp-compatible timings object (tools/server/server-common.cpp,
        server_slot_stats::to_json), attached top-level as "timings" in streaming
        and non-streaming responses. prompt_n/prompt_ms cover only the tokens that
        were not served from cache (the cached count goes in cache_n); rates use
        predicted_n - 1 decode steps because the first token is free: the engine
        samples it from the logits left over by prefill, exactly like llama.cpp."""
        prompt_n = stats.get("prefilled", 0)
        prompt_ms = (stats.get("prefill_s") or 0.0) * 1e3
        pred_n = stats.get("completion_tokens", 0)
        pred_ms = (stats.get("decode_s") or 0.0) * 1e3
        steps = pred_n - 1 if pred_n > 0 else 0
        t = {
            "cache_n": stats.get("cached_tokens", 0),
            "prompt_n": prompt_n,
            "prompt_ms": round(prompt_ms, 3),
            "prompt_per_token_ms": round(prompt_ms / prompt_n, 3) if prompt_n else 0.0,
            "prompt_per_second": round(1e3 / prompt_ms * prompt_n, 2) if prompt_ms > 0 else 0.0,
            "predicted_n": pred_n,
            "predicted_ms": round(pred_ms, 3),
            "predicted_per_token_ms": round(pred_ms / steps, 3) if steps > 0 else 0.0,
            "predicted_per_second": round(1e3 / pred_ms * steps, 2) if pred_ms > 0 and steps > 0 else 0.0,
        }
        drafted = stats.get("spec_drafted", 0)
        if drafted > 0:
            t["draft_n"] = drafted
            t["draft_n_accepted"] = stats.get("spec_accepted", 0)
            if stats.get("draft_rounds"):
                t["draft_rounds"] = stats["draft_rounds"]
        return t

    def _record_timings(self, stats):
        timings = self._build_timings(stats)
        self.metrics.record(timings)
        return timings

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

    def _chat_prepare(self, body, ephemeral):
        """Validate the request and build the generation context.

        Shared by /v1/chat/completions and /v1/responses. Runs before any
        response bytes are written, so a validation failure (e.g. context
        capacity exceeded) is reported as a plain JSON error instead of
        corrupting an in-progress stream.

        Returns a dict with everything _chat_run needs.
        """
        m = self.model
        cap = m.chat_reasoning_budget(body, ephemeral)
        tkw = m.template_kwargs(body, ephemeral=ephemeral) if cap >= 0 else None
        prompt, ids, images, prep_ctx = m.prepare_chat(body, ephemeral=ephemeral, tkw=tkw)
        budget = None
        if cap >= 0:
            close_token = m.reasoning_close_token(prompt, ids, tkw)
            if close_token is not None:
                budget = (cap, close_token)
        if ephemeral:
            split = sys_split = query_split = preuser_split = None
        else:
            split, sys_split, query_split, preuser_split = m.compute_splits(body, ids, prep_ctx=prep_ctx)
        return {"body": body, "ephemeral": ephemeral, "ids": ids, "images": images,
                "prompt": prompt, "comp_ctx": (prep_ctx[2], prep_ctx[3]), "budget": budget,
                "split": split, "sys_split": sys_split,
                "query_split": query_split, "preuser_split": preuser_split,
                "thinking": prompt.endswith(("<think>\n", "<think>"))}

    def _chat_run(self, ctx, serial, on_delta=None, on_progress=None):
        """Run the generation loop over a context from _chat_prepare.

        on_delta: optional callback invoked as on_delta(kind, piece) for each
        logical output delta (kind is "reasoning" or "content"); invoked only
        when given, i.e. for streaming requests.
        on_progress: optional callback for prefill progress events.

        Returns {"reasoning", "content", "calls", "finish", "usage", "stats"}.
        Raises Preempted when a newer request superseded this one.
        """
        m = self.model
        body, ephemeral = ctx["body"], ctx["ephemeral"]
        ids, images, comp_ctx = ctx["ids"], ctx["images"], ctx["comp_ctx"]
        prompt = ctx["prompt"]
        budget, thinking = ctx["budget"], ctx["thinking"]
        split, sys_split = ctx["split"], ctx["sys_split"]
        query_split, preuser_split = ctx["query_split"], ctx["preuser_split"]
        stats = {}
        finish = None
        if m.is_inkling:
            init_mode = "text" if prompt.endswith("<|message_model|><|content_text|>") else "idle"
            ip = InklingParser(initial_mode=init_mode)
            for delta, fin in m.run(ids, body, split=split, sys_split=sys_split,
                                    query_split=query_split, preuser_split=preuser_split,
                                    serial=serial, ephemeral=ephemeral,
                                    on_progress=on_progress, images=images, comp_ctx=comp_ctx,
                                    stats_out=stats, prompt_text=prompt):
                if fin:
                    finish = fin
                if delta:
                    for kind, piece in ip.feed(delta):
                        if on_delta is not None and piece:
                            on_delta(kind, piece)
            if finish is None:
                raise Preempted
            for kind, piece in ip.finalize():
                if on_delta is not None and piece:
                    on_delta(kind, piece)
            reasoning = ip.reasoning
            content = ip.content
            calls = ip.calls
            if calls:
                finish = "tool_calls"
            usage = self._build_usage(m, stats, reasoning)
            sys.stderr.write("chat: %(prompt_tokens)d prompt (%(prefilled)d prefilled, %(prefill_s).2f s, %(cache)s), "
                             "%(completion_tokens)d out (%(decode_s).2f s, %(tok_s).1f tok/s%(spec_str)s)\n" % stats)
            return {"reasoning": reasoning, "content": content, "calls": calls,
                    "finish": finish, "usage": usage, "stats": stats}
        text, in_think, held, sent_content = "", thinking, "", ""
        close_at = None  # where in text the tag that ends the thinking starts
        call_tags = {TOOL_OPEN_TAG: [], TOOL_CLOSE_TAG: []}  # where in text these tokens start, after the thinking
        token_tags = getattr(m, "token_tags", ())
        close_by_text = THINK_CLOSE_TAG not in token_tags
        calls_by_token = TOOL_OPEN_TAG in token_tags

        def on_tag(tag, index):
            nonlocal close_at
            if thinking and close_at is None:
                if tag == THINK_CLOSE_TAG:
                    close_at = index
            elif tag in call_tags:
                call_tags[tag].append(index)

        for delta, fin in m.run(ids, body, split=split, sys_split=sys_split,
                                query_split=query_split, preuser_split=preuser_split,
                                serial=serial, ephemeral=ephemeral,
                                on_progress=on_progress, images=images, comp_ctx=comp_ctx,
                                reasoning_budget=budget, stats_out=stats, prompt_text=prompt,
                                on_tag=on_tag if token_tags else None):
            text += delta
            if fin:
                finish = fin
            if on_delta is None or not delta:
                continue
            held += delta
            if in_think:
                held_from = len(text) - len(held)
                if close_at is None and close_by_text:
                    i = _think_close_index(held)
                    if i is not None:
                        close_at = held_from + i
                if close_at is not None:
                    r, held = text[held_from:close_at], text[close_at + len(THINK_CLOSE_TAG):].lstrip("\n")
                    if r:
                        on_delta("reasoning", r)
                    in_think = False
                elif not THINK_CLOSE_TAG.startswith(held[-8:].lstrip()) or len(held) > 16:
                    keep = 8
                    r, held = held[:-keep], held[-keep:]
                    if r:
                        on_delta("reasoning", r)
            if not in_think and held:
                if not sent_content:
                    held = held.lstrip("\n")
                    if not held:
                        continue
                if calls_by_token:
                    # Calls are sent whole at the end. Trailing whitespace waits, as it may not be in the content.
                    first_call = next(iter(call_tags[TOOL_OPEN_TAG]), None)
                    safe = text[len(text) - len(held):first_call].rstrip()
                elif "<tool_call>" in (text if close_at is None else text[close_at + len(THINK_CLOSE_TAG):]):
                    continue  # tool calls are sent whole at the end
                else:
                    safe = held if "<" not in held[-12:] else held[:held.rfind("<")]
                if safe:
                    on_delta("content", safe)
                    sent_content += safe
                    held = held[len(safe):]
        if finish is None:
            raise Preempted
        reasoning, content = "", text
        if thinking:
            if close_at is None and close_by_text:
                close_at = _think_close_index(text)
                if close_at is None and THINK_CLOSE_TAG in text:
                    close_at = text.find(THINK_CLOSE_TAG)
            if close_at is not None:
                reasoning, content = text[:close_at], text[close_at + len(THINK_CLOSE_TAG):]
            else:
                reasoning, content = text, ""
        if calls_by_token:
            content, calls = parse_tool_calls_at(text, len(text) - len(content), call_tags[TOOL_OPEN_TAG],
                                                 call_tags[TOOL_CLOSE_TAG], body.get("tools"),
                                                 cut=not stats["has_next_token"])
            if not in_think:
                held = content[len(sent_content):]
        else:
            content, calls = parse_tool_calls(content.strip("\n"), body.get("tools"))
        if calls:
            finish = "tool_calls"
        usage = self._build_usage(m, stats, reasoning)
        if stats.get("compaction"):
            cm = stats["compaction"]
            comp_note = (f", compact orig={cm['original_prompt_tokens']} eff={cm['effective_prompt_tokens']} "
                         f"turns={cm['compacted_turns']}/{cm['completed_turns']} masked={cm['masked_tool_outputs']}")
        else:
            comp_note = ""
        sys.stderr.write(("chat: %(prompt_tokens)d prompt (%(prefilled)d prefilled, %(prefill_s).2f s, %(cache)s), "
                          "%(completion_tokens)d out (%(decode_s).2f s, %(tok_s).1f tok/s%(spec_str)s)" % stats)
                         + comp_note + "\n")
        if on_delta is not None:
            if held and not in_think and not calls:
                if not sent_content:
                    held = held.lstrip("\n")
                if held:
                    on_delta("content", held)
            elif in_think and held:
                on_delta("reasoning", held)
            if calls and content:
                if content.startswith(sent_content):
                    rem = content[len(sent_content):]
                elif sent_content.rstrip() == content.rstrip():
                    rem = ""
                else:
                    rem = "" if sent_content else content
                if rem:
                    on_delta("content", rem)
        return {"reasoning": reasoning, "content": content, "calls": calls,
                "finish": finish, "usage": usage, "stats": stats}

    def _chat_locked(self, body, ephemeral, serial=None):
        m = self.model
        ctx = self._chat_prepare(body, ephemeral)
        stream = bool(body.get("stream"))
        cid, created = "chatcmpl-" + uuid.uuid4().hex, int(time.time())
        base = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": m.name}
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

        def on_delta(kind, piece):
            field = "reasoning_content" if kind == "reasoning" else "content"
            self.sse(dict(base, choices=[{"index": 0, "delta": {field: piece}, "finish_reason": None}]))

        result = self._chat_run(ctx, serial,
                                on_delta=on_delta if stream else None,
                                on_progress=on_progress)
        reasoning, content, calls = result["reasoning"], result["content"], result["calls"]
        finish, usage = result["finish"], result["usage"]
        timings = self._record_timings(result["stats"])

        if stream:
            if calls:
                self.sse(dict(base, choices=[{"index": 0, "delta": {"tool_calls": [
                    dict(c, index=i) for i, c in enumerate(calls)]}, "finish_reason": None}]))
            self.sse(dict(base, choices=[{"index": 0, "delta": {}, "finish_reason": finish}],
                          usage=usage, timings=timings))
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
                             "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                             "usage": usage, "timings": timings})
        if not ephemeral:
            m.notify_turn_finished(body["messages"], msg, body.get("tools"), m.template_kwargs(body, ephemeral=False))

    def responses_post(self, body):
        """OpenAI Responses API (POST /v1/responses): convert the request to a
        chat body, run the shared generation pipeline, and format the result as
        a Responses object (or its SSE event stream)."""
        m = self.model
        chat_body = responses_api.responses_to_chat(body)
        ephemeral = is_ephemeral_request(chat_body)
        serial = m.engine.begin_fg_wait() if not ephemeral else None
        try:
            self._responses_locked(chat_body, body, ephemeral, serial if m.engine.preempt else None)
        finally:
            if not ephemeral:
                m.engine.end_fg_wait()

    def _responses_locked(self, chat_body, resp_body, ephemeral, serial=None):
        m = self.model
        ctx = self._chat_prepare(chat_body, ephemeral)
        stream = bool(resp_body.get("stream"))
        resp_id = "resp_" + uuid.uuid4().hex
        created_at = int(time.time())
        if stream:
            self.start_stream()
            emitter = responses_api.ResponsesStream(resp_id, m.name, created_at)
            for event in emitter.start_events():
                self.sse_resp(event)

            def on_delta(kind, piece):
                for event in (emitter.reasoning_delta(piece) if kind == "reasoning"
                              else emitter.content_delta(piece)):
                    self.sse_resp(event)
        else:
            emitter = None
            on_delta = None

        result = self._chat_run(ctx, serial, on_delta=on_delta)
        self._record_timings(result["stats"])
        reasoning, content, calls = result["reasoning"], result["content"], result["calls"]
        finish, usage = result["finish"], result["usage"]

        if stream:
            for event in emitter.final_events(reasoning, content, calls, finish, usage):
                self.sse_resp(event)
            self.end_resp_stream()
        else:
            self.send_json(200, responses_api.build_responses_response(
                resp_id, m.name, created_at, reasoning, content, calls, finish, usage))
        if not ephemeral:
            msg = {"role": "assistant", "content": content}
            if reasoning:
                msg["reasoning_content"] = reasoning.strip("\n")
            if calls:
                msg["tool_calls"] = calls
            m.notify_turn_finished(chat_body["messages"], msg, chat_body.get("tools"),
                                   m.template_kwargs(chat_body, ephemeral=False))

    def completion(self, body):
        m = self.model
        prompt = body["prompt"]
        ids = m.tok.encode(prompt, add_special_tokens=False).ids
        stats = {}
        text, finish = "", None
        for delta, fin in m.run(ids, body, skip_special_tokens=True, stats_out=stats,
                                prompt_text=prompt):
            text += delta
            finish = fin or finish
        self.send_json(200, {"id": "cmpl-" + uuid.uuid4().hex, "object": "text_completion",
                             "created": int(time.time()), "model": m.name,
                             "choices": [{"index": 0, "text": text, "finish_reason": finish}],
                             "usage": {"prompt_tokens": len(ids), "completion_tokens": stats["completion_tokens"]},
                             "timings": self._record_timings(stats)})
