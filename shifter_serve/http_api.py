"""HTTP request handling for the shifter-780m server."""

import json
import sys
import time
import uuid
from http.server import BaseHTTPRequestHandler

from shifter_serve.engine import ClientGone, Preempted
from shifter_serve.generation import Model
from shifter_serve.output import InklingParser, parse_tool_calls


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
        stats = {}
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
                                    on_progress=on_progress, images=images, comp_ctx=comp_ctx,
                                    stats_out=stats):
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
            usage = self._build_usage(m, stats, reasoning)
            sys.stderr.write("chat: %(prompt_tokens)d prompt (%(prefilled)d prefilled, %(prefill_s).2f s, %(cache)s), "
                             "%(completion_tokens)d out (%(decode_s).2f s, %(tok_s).1f tok/s%(spec_str)s)\n" % stats)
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
                                reasoning_budget=budget, stats_out=stats):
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
        stats = {}
        text, finish = "", None
        for delta, fin in m.run(ids, body, skip_special_tokens=True, stats_out=stats):
            text += delta
            finish = fin or finish
        self.send_json(200, {"id": "cmpl-" + uuid.uuid4().hex, "object": "text_completion",
                             "created": int(time.time()), "model": m.name,
                             "choices": [{"index": 0, "text": text, "finish_reason": finish}],
                             "usage": {"prompt_tokens": len(ids), "completion_tokens": stats["completion_tokens"]}})
