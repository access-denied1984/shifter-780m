"""Tool-call grammar: the worker constrains tool calls to the chat template's Qwen XML form
(src/tool_grammar.hpp); this module builds what it needs from the tokenizer and a request's tools."""

import re

# The Qwen XML tool-call form a template must write for the tool-call grammar (src/tool_grammar.hpp).
TOOL_XML_RE = re.compile(r"<tool_call>(?:\\n|\n)<function=")
TOOL_GRAMMAR_MAX_PARAMS = 64  # ToolSpec::kMaxParams


def _byte_decoder():
    """GPT-2 byte-level BPE: the unicode character each byte is spelled with -> the byte."""
    bs = [*range(ord("!"), ord("~") + 1), *range(ord("\xa1"), ord("\xac") + 1), *range(ord("\xae"), ord("\xff") + 1)]
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def token_byte_table(tokenizer_json, vocab):
    """(bytes per token id, added token ids) of a byte-level BPE tokenizer, or None for any other kind.

    The worker's tool-call grammar matches token bytes, so it needs this table once per worker."""
    model, decoder = tokenizer_json.get("model") or {}, tokenizer_json.get("decoder") or {}
    if model.get("type") != "BPE" or decoder.get("type") != "ByteLevel":
        return None
    dec = _byte_decoder()
    table, added_ids = [b""] * vocab, []
    for piece, tid in (model.get("vocab") or {}).items():
        if 0 <= tid < vocab:
            try:
                table[tid] = bytes(dec[ch] for ch in piece)
            except KeyError:
                return None
    for added in tokenizer_json.get("added_tokens") or []:
        tid = added.get("id", -1)
        if 0 <= tid < vocab:
            table[tid] = added["content"].encode()
            added_ids.append(tid)
    return table, added_ids


def tool_grammar_tools(tools):
    """The grammar's tool list for a request's `tools`, or None when calls cannot be constrained
    (no function tools, too many parameters, or a name the Qwen XML form cannot carry).

    A tool's parameters are its schema's `properties` (any name with `additionalProperties: true`);
    without `properties`, any name (none with `additionalProperties: false`)."""
    out = []
    for t in tools or []:
        if not isinstance(t, dict) or t.get("type", "function") != "function":
            continue
        fn = t.get("function") if isinstance(t.get("function"), dict) else t
        name = fn.get("name")
        if not isinstance(name, str) or not name or any(c in name for c in ">\n"):
            return None
        schema = fn.get("parameters") if isinstance(fn.get("parameters"), dict) else {}
        props = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
        extra = schema.get("additionalProperties")
        if props and extra is not True:
            params = [k for k in props if isinstance(k, str)]
            if len(params) > TOOL_GRAMMAR_MAX_PARAMS or any(not k or any(c in k for c in ">\n<") for k in params):
                return None
        elif extra is False:
            params = []
        else:
            params = None   # any parameter name
        required = schema.get("required") if isinstance(schema.get("required"), list) else []
        required = [r for r in required if isinstance(r, str) and params and r in params]
        out.append({"name": name, "params": params, "required": required})
    return out or None
