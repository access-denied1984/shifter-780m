"""Tool-call and Inkling control-token output parsing."""

import json
import re
import uuid


TOOL_RE = re.compile(r"<tool_call>\s*<function=([^>\n]+)>(.*?)</function>\s*</tool_call>", re.S)
PARAM_RE = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", re.S)
TOOL_OPEN_TAG, TOOL_CLOSE_TAG = "<tool_call>", "</tool_call>"
# For text that is one call from its first to its last tag, so its values may contain example calls.
WHOLE_TOOL_RE = re.compile(r"\A<tool_call>\s*<function=([^>\n]+)>(.*)</function>\s*</tool_call>\Z", re.S)
EXAMPLE_RE = re.compile(r"<tool_call>\s*<function=(?:(?!<tool_call>).)*?</function>\s*</tool_call>", re.S)
PARAM_END_RE = re.compile(r"</parameter>\s*(?:\Z|<parameter=([^>\n]+)>)")


def _is_string_schema(sch):
    """True when a JSON schema accepts a string: type "string" (alone or in a type list), an
    anyOf/oneOf branch that does, or an untyped enum of strings."""
    if not isinstance(sch, dict):
        return False
    t = sch.get("type")
    if t == "string" or (isinstance(t, list) and "string" in t):
        return True
    if any(_is_string_schema(b) for k in ("anyOf", "oneOf") for b in sch.get(k) or []):
        return True
    return t is None and bool(sch.get("enum")) and all(isinstance(e, str) for e in sch["enum"])


def _string_params(tools):
    """{tool name: names of its parameters whose schema accepts a string}."""
    out = {}
    for t in tools or []:
        fn = t.get("function", t) if isinstance(t, dict) else {}
        if not isinstance(fn, dict):
            continue
        props = (fn.get("parameters") or {}).get("properties") or {}
        out[fn.get("name")] = {k for k, sch in props.items() if _is_string_schema(sch)}
    return out


def _whole_params(body):
    """PARAM_RE matches over the body of one whole call. A value ends where the function ends or a new
    parameter follows, but not inside an example call; without such an end, at the first `</parameter>`."""
    masked = EXAMPLE_RE.sub(lambda m: "." * len(m.group()), body)
    used, p = set(), PARAM_RE.search(body)
    while p:
        used.add(p.group(1))
        end = next((e for e in PARAM_END_RE.finditer(masked, p.start(2)) if e.group(1) not in used), None)
        if end:
            p = PARAM_RE.fullmatch(body, p.start(), end.start() + len("</parameter>"))
        yield p
        p = PARAM_RE.search(body, p.end())


def parse_tool_calls(text, tools=None, whole=False):
    # whole: text is exactly one call; tags inside its parameter values are part of the values.
    # Parameter values are raw text in the Qwen XML format. Decode them as JSON (numbers, booleans,
    # arrays, objects) except where the tool's schema says the parameter is a string: there "42",
    # "true" or the body of a .json file must stay text (issue #14).
    strings = _string_params(tools)
    calls = []
    for m in (WHOLE_TOOL_RE if whole else TOOL_RE).finditer(text):
        args = {}
        keep = strings.get(m.group(1).strip(), set())
        for p in (_whole_params if whole else PARAM_RE.finditer)(m.group(2)):
            v = p.group(2)
            if p.group(1) in keep:
                args[p.group(1)] = v
                continue
            try:
                args[p.group(1)] = json.loads(v)
            except ValueError:
                args[p.group(1)] = v
        calls.append({"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                      "function": {"name": m.group(1).strip(), "arguments": json.dumps(args, ensure_ascii=False)}})
    content = TOOL_RE.sub("", text).strip() if calls else text
    return content, calls


def parse_tool_calls_at(text, start, opens, closes, tools=None, cut=False):
    """(content, calls) of text[start:], where opens and closes are the positions in text of the
    `<tool_call>` and `</tool_call>` tokens. Tags spelled in ordinary text are content. In a reply
    that was cut, a last call without its closing token is content too: it may end in a quoted example."""
    content, calls, pos = "", [], start
    for i, limit in zip(opens, [*opens[1:], len(text)]):
        found = []
        close = next((c for c in closes if i < c < limit), None)
        if close is not None:
            end = close + len(TOOL_CLOSE_TAG)
            found = parse_tool_calls(text[i:end], tools, whole=True)[1]
        if not found:
            # The engine's grammar also lets the model end a call with a spelled `</tool_call>`.
            m = None if cut and limit == len(text) else TOOL_RE.match(text, i, limit)
            if m is None:
                continue
            end = m.end()
            found = parse_tool_calls(m.group(), tools)[1]
        calls += found
        content += text[pos:i]
        pos = end
    content = (content + text[pos:]).strip("\n")
    return content.rstrip() if calls else content, calls


INKLING_TAGS = (
    "<|message_model|>",
    "<|content_thinking|>",
    "<|content_text|>",
    "<|content_invoke_tool_json|>",
    "<|end_message|>",
    "<|content_model_end_sampling|>",
)


def _safe_tag_cut(s, tags=INKLING_TAGS):
    idx = s.rfind("<")
    if idx < 0:
        return len(s)
    tail = s[idx:]
    for tag in tags:
        if tag.startswith(tail):
            return idx
    return len(s)


class InklingParser:
    """Incremental parser for Inkling-2-Mini typed control-token segments."""

    def __init__(self, initial_mode="idle"):
        self.buf = ""
        self.mode = initial_mode
        self.header = ""
        self.reasoning = ""
        self.content = ""
        self.calls = []

    def _find_next(self, tags):
        best_i, best_t = -1, None
        for tag in tags:
            i = self.buf.find(tag)
            if i >= 0 and (best_i < 0 or i < best_i):
                best_i, best_t = i, tag
        return best_i, best_t

    def _record_tool(self, raw):
        raw = raw.strip()
        fn_name = self.header
        fn_args = {}
        try:
            obj = json.loads(raw) if raw else {}
            if isinstance(obj, dict):
                fn_name = str(obj.get("name") or fn_name)
                args = obj.get("args", obj.get("arguments", {}))
                fn_args = args if isinstance(args, dict) else {"value": args}
        except ValueError:
            fn_args = {"raw": raw}
        if fn_name:
            self.calls.append({
                "id": "call_" + uuid.uuid4().hex[:24],
                "type": "function",
                "function": {"name": fn_name, "arguments": json.dumps(fn_args, ensure_ascii=False)},
            })

    def feed(self, chunk):
        self.buf += chunk
        out = []
        while self.buf:
            if self.mode == "idle":
                i, tag = self._find_next(INKLING_TAGS)
                if i < 0:
                    cut = _safe_tag_cut(self.buf)
                    self.buf = self.buf[cut:]
                    break
                self.buf = self.buf[i + len(tag):]
                if tag == "<|message_model|>":
                    self.mode, self.header = "header", ""
                elif tag == "<|content_thinking|>":
                    self.mode = "thinking"
                elif tag == "<|content_text|>":
                    self.mode = "text"
                elif tag == "<|content_invoke_tool_json|>":
                    self.mode = "tool"
            elif self.mode == "header":
                i, tag = self._find_next(("<|content_thinking|>", "<|content_text|>",
                                          "<|content_invoke_tool_json|>", "<|end_message|>",
                                          "<|content_model_end_sampling|>"))
                if i < 0:
                    break
                hdr = self.buf[:i]
                self.buf = self.buf[i + len(tag):]
                if tag == "<|content_thinking|>":
                    self.mode = "thinking"
                elif tag == "<|content_text|>":
                    self.mode = "text"
                elif tag == "<|content_invoke_tool_json|>":
                    self.header = hdr.strip()
                    self.mode = "tool"
                else:
                    self.mode = "idle"
            elif self.mode in ("thinking", "text"):
                i, tag = self._find_next(("<|end_message|>", "<|message_model|>",
                                          "<|content_model_end_sampling|>"))
                kind = "reasoning" if self.mode == "thinking" else "content"
                if i >= 0:
                    piece = self.buf[:i]
                    self.buf = self.buf[i + len(tag):]
                    if piece:
                        out.append((kind, piece))
                        if kind == "reasoning":
                            self.reasoning += piece
                        else:
                            self.content += piece
                    self.mode = "header" if tag == "<|message_model|>" else "idle"
                    self.header = ""
                else:
                    cut = _safe_tag_cut(self.buf)
                    if cut <= 0:
                        break
                    piece = self.buf[:cut]
                    self.buf = self.buf[cut:]
                    out.append((kind, piece))
                    if kind == "reasoning":
                        self.reasoning += piece
                    else:
                        self.content += piece
                    break
            elif self.mode == "tool":
                i, tag = self._find_next(("<|end_message|>", "<|content_model_end_sampling|>"))
                if i < 0:
                    break
                raw = self.buf[:i]
                self.buf = self.buf[i + len(tag):]
                self._record_tool(raw)
                self.mode = "idle"
                self.header = ""
        return out

    def finalize(self):
        out = []
        if self.buf:
            if self.mode == "thinking":
                out.append(("reasoning", self.buf))
                self.reasoning += self.buf
            elif self.mode == "text":
                out.append(("content", self.buf))
                self.content += self.buf
            elif self.mode == "tool":
                self._record_tool(self.buf)
            self.buf = ""
        return out
