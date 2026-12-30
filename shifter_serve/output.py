"""Tool-call and Inkling control-token output parsing."""

import json
import re
import uuid
from typing import NamedTuple

from .tool_grammar import tool_grammar_tools

TOOL_RE = re.compile(r"<tool_call>\s*<function=([^>\n]+)>(.*?)</function>\s*</tool_call>", re.S)
PARAM_RE = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", re.S)
TOOL_OPEN_TAG, TOOL_CLOSE_TAG = "<tool_call>", "</tool_call>"
# For text that is one call from its first to its last tag, so its values may contain example calls.
WHOLE_TOOL_RE = re.compile(r"\A<tool_call>\s*<function=([^>\n]+)>(.*)</function>\s*</tool_call>\Z", re.S)
PARAM_TAG_RE = re.compile(r"<(?:parameter|function)[=\s>]|</(?:parameter|function)>")
PARAM_OPEN_RE = re.compile(r"<parameter=([^>\n]+)>\n?")
# What may stand between two parameters: white space (canonically one newline), or a slip of the model.
NEXT_PARAM_RE = re.compile(r"(\s*|[^<]{0,80}\n)" + PARAM_OPEN_RE.pattern)
LAST_CLOSE_RE = re.compile(r"</parameter>[^<]{0,80}\Z")
MAX_SPLITS = 16  # bounds the work on a value with many tags
MISSING_PARAM_COST = 3  # in unpaired tags; if higher, a call would take a parameter it lacks from an example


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


class _Split(NamedTuple):
    """One way to split the body of a call into parameters, up to some tag."""
    names: frozenset
    starts: tuple  # (name, start of the value) per parameter; the last value is still open
    ends: tuple  # the ends of the values before it
    depth: int = 0  # tags open in the last value
    unpaired: int = 0  # tags without their pair in the values so far


def _read_tag(split, tag, next_param, declared):
    """The splits that follow from `split` when `tag` is part of the value and, if it can be, when it ends it."""
    if not tag.group().startswith("</"):
        return [split._replace(depth=split.depth + 1)]
    splits = [split._replace(depth=max(split.depth - 1, 0), unpaired=split.unpaired + (split.depth == 0))]
    if next_param and next_param.group(2) not in split.names:
        gap, name = next_param.groups()
        slips = (gap != "\n") + (declared is not None and name not in declared)
        splits.append(_Split(
            names=split.names | {name},
            starts=(*split.starts, (name, next_param.end())),
            ends=(*split.ends, tag.start()),
            depth=-1,  # the parameter's own opening tag is read next
            unpaired=split.unpaired + split.depth + slips))
    return splits


def _drop_second_close(value):
    """The model sometimes closes a parameter twice; the extra close is not part of the value."""
    extra = value.count("</parameter>") - value.count("<parameter")
    lines = value.split("\n")
    keep = len(lines)
    for i in reversed(range(len(lines))):
        line = lines[i].rstrip()
        if extra <= 0 or line not in ("", "</parameter>"):
            break
        if line:
            keep, extra = i, extra - 1
    return "\n".join(lines[:keep])


def _whole_params(body, declared, required):
    """[(name, value)] of the body of one whole call. `declared` is None when any name is allowed.

    The format has no escaping, so a value that quotes a call may hold text that looks like its own end and the
    next parameter. Of all ways to split the body, take the one that leaves the fewest tags unpaired."""
    first = PARAM_OPEN_RE.search(body)
    if not first:
        return []
    body = LAST_CLOSE_RE.sub("", body)
    name = first.group(1)
    splits = [_Split(frozenset([name]), ((name, first.end()),), ())]
    for tag in PARAM_TAG_RE.finditer(body, first.end()):
        next_param = NEXT_PARAM_RE.match(body, tag.end()) if tag.group() == "</parameter>" else None
        best = {}
        for split in splits:
            for new in _read_tag(split, tag, next_param, declared):
                key = new.names, new.depth
                if key not in best or new.unpaired < best[key].unpaired:
                    best[key] = new
        splits = sorted(best.values(), key=lambda s: s.unpaired)[:MAX_SPLITS]

    def cost(split):
        missing = len(required - split.names)
        return split.unpaired + split.depth + MISSING_PARAM_COST * missing, -len(split.names)

    split = min(splits, key=cost)
    return [(name, _drop_second_close(body[start:end].removesuffix("\n")))
            for (name, start), end in zip(split.starts, (*split.ends, len(body)))]


def parse_tool_calls(text, tools=None, whole=False):
    # whole: text is exactly one call; tags inside its parameter values are part of the values.
    # Parameter values are raw text in the Qwen XML format. Decode them as JSON (numbers, booleans,
    # arrays, objects) except where the tool's schema says the parameter is a string: there "42",
    # "true" or the body of a .json file must stay text (issue #14).
    strings = _string_params(tools)
    # One by one: a tool that the grammar cannot carry must not hide the schemas of the others.
    specs = {s["name"]: s for t in tools or [] for s in tool_grammar_tools([t]) or []} if whole else {}
    calls = []
    for m in (WHOLE_TOOL_RE if whole else TOOL_RE).finditer(text):
        args = {}
        keep = strings.get(m.group(1).strip(), set())
        if whole:
            spec = specs.get(m.group(1).strip(), {"params": None, "required": []})
            params = _whole_params(m.group(2), spec["params"], frozenset(spec["required"]))
        else:
            params = PARAM_RE.findall(m.group(2))
        for name, v in params:
            if name in keep:
                args[name] = v
                continue
            try:
                args[name] = json.loads(v)
            except ValueError:
                args[name] = v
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
