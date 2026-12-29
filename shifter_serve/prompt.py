"""Prompt normalization, image preparation and tokenizer loading helpers."""

import base64
import json
import math
import os
import urllib.request
import uuid

from .paths import sqref


DEFAULT_IMAGE_MIN_PIXELS = 65536
DEFAULT_IMAGE_MAX_TOKENS = 4096
# Stands before every control token that a Qwen4 chat template writes, so that after rendering they
# can be told from the same strings in client data. Never leaves the prompt encoder.
TEMPLATE_MARK = f"__SHIFTER_CTL_{uuid.uuid4().hex[:12]}__"


def find_mmproj_file(model_path):
    abs_p = os.path.abspath(model_path)
    dirs = [abs_p, os.path.dirname(abs_p), os.path.join(os.path.dirname(abs_p), "qwen4")] if os.path.isdir(abs_p) else [os.path.dirname(abs_p)]
    for d in dirs:
        for cand in ("mmproj-F16.gguf", "mmproj-BF16.gguf"):
            p = os.path.join(d, cand)
            if os.path.isfile(p):
                return p
    return ""


def smart_resize_image(w, h, factor=32, min_pixels=DEFAULT_IMAGE_MIN_PIXELS, max_pixels=DEFAULT_IMAGE_MAX_TOKENS * 1024):
    if w <= 0 or h <= 0:
        raise ValueError("image dimensions must be positive")
    h_bar = max(factor, round(h / factor) * factor)
    w_bar = max(factor, round(w / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((h * w) / max_pixels)
        h_bar = max(factor, math.floor(h / beta / factor) * factor)
        w_bar = max(factor, math.floor(w / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (h * w))
        h_bar = max(factor, math.ceil(h * beta / factor) * factor)
        w_bar = max(factor, math.ceil(w * beta / factor) * factor)
    return w_bar, h_bar


def fetch_image_bytes(url, allow_local=False):
    if url.startswith("data:"):
        hdr, sep, payload = url.partition(",")
        if not sep:
            raise ValueError("invalid data: image URL")
        if ";base64" in hdr.lower():
            return base64.b64decode(payload)
        raise ValueError("only base64 data: image URLs are supported")
    if url.startswith(("http://", "https://")):
        req = urllib.request.Request(url, headers={"User-Agent": "shifter-780m/1.0"})
        with urllib.request.urlopen(req, timeout=15) as r:
            data = r.read(64 * 1024 * 1024 + 1)
        if len(data) > 64 * 1024 * 1024:
            raise ValueError("remote image exceeds 64 MiB limit")
        return data
    if allow_local and (url.startswith("file://") or os.path.isfile(url)):
        path = url[7:] if url.startswith("file://") else url
        with open(path, "rb") as f:
            return f.read()
    raise ValueError(f"unsupported image URL scheme: {url[:32]!r}")


def _extract_image_url(part):
    if part.get("type") == "image_url":
        iu = part.get("image_url")
        if isinstance(iu, dict):
            u = iu.get("url")
            if isinstance(u, str) and u:
                return u
        elif isinstance(iu, str) and iu:
            return iu
    elif part.get("type") == "image":
        for k in ("image", "image_url", "url"):
            v = part.get(k)
            if isinstance(v, str) and v:
                return v
            if isinstance(v, dict) and isinstance(v.get("url"), str) and v["url"]:
                return v["url"]
    raise ValueError("image content part missing valid URL")


def normalize_messages(messages):
    """Parse JSON-string tool_call arguments into dicts for the Qwen Jinja template."""
    out = []
    for msg in messages:
        m = None
        if msg.get("role") == "assistant" and "reasoning_content" not in msg and isinstance(msg.get("reasoning"), str):
            m = dict(msg)
            m["reasoning_content"] = msg["reasoning"]
        if msg.get("tool_calls"):
            m = dict(msg) if m is None else m
            tcs = []
            for tc in msg["tool_calls"]:
                tc = dict(tc)
                fn = tc.get("function")
                if isinstance(fn, dict) and isinstance(fn.get("arguments"), str):
                    fn = dict(fn)
                    try:
                        parsed = json.loads(fn["arguments"]) if fn["arguments"].strip() else {}
                        fn["arguments"] = parsed if isinstance(parsed, dict) else {"value": parsed}
                    except ValueError:
                        fn["arguments"] = {"raw": fn["arguments"]}
                    tc["function"] = fn
                elif isinstance(tc.get("arguments"), str):
                    try:
                        parsed = json.loads(tc["arguments"]) if tc["arguments"].strip() else {}
                        tc["arguments"] = parsed if isinstance(parsed, dict) else {"value": parsed}
                    except ValueError:
                        tc["arguments"] = {"raw": tc["arguments"]}
                tcs.append(tc)
            m["tool_calls"] = tcs
        out.append(m if m is not None else msg)
    return out


# GGUF tokenizer.ggml.pre -> (split regex, trim_offsets, ignore_merges) for the
# metadata fallback when neither resources.text.tokenizer.json nor a sidecar
# tokenizer.json is present. Bare ByteLevel() uses the GPT-2 regex (\p{N}+),
# which merges 4-digit numbers as 2+2 instead of Inkling's 3+1 (\p{N}{1,3}) or
# Qwen's 1-digit (\p{N}) splits (issue #37).
_GGUF_PRE_TOKENIZERS = {
    "inkling2": (
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
        r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
        r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        True,
        True,
    ),
    "qwen2": (
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}"
        r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        False,
        True,
    ),
}
_GGUF_PRE_TOKENIZERS["qwen4"] = _GGUF_PRE_TOKENIZERS["qwen2"]


def _load_tokenizer(g, model_path):
    from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, pre_tokenizers
    if "resources.text.tokenizer.json" in g.table:
        return sqref.tokenizer(g)
    sidecar = os.path.join(os.path.dirname(os.path.abspath(model_path)), "tokenizer.json")
    if os.path.isfile(sidecar):
        return Tokenizer.from_file(sidecar)
    tokens = g.meta.get("tokenizer.ggml.tokens")
    merges = g.meta.get("tokenizer.ggml.merges")
    if not tokens or not merges:
        raise RuntimeError(f"no embedded or sidecar tokenizer found for {model_path}")
    ttypes = g.meta.get("tokenizer.ggml.token_type") or []
    vocab = {}
    specials = []
    for idx, tok in enumerate(tokens):
        tt = ttypes[idx] if idx < len(ttypes) else 1
        if tt == 5:  # UNUSED padding rows ([PADnnn]) are not part of the tokenizer
            continue
        # Control / user-defined tokens keep their own ids: they must be in the BPE vocab, or
        # add_special_tokens would append them under new ids after the vocabulary.
        vocab[tok] = idx
        if tt in (3, 4):
            specials.append(AddedToken(tok, special=(tt == 3), normalized=False))
    pair_merges = [tuple(m.split(" ", 1)) for m in merges if " " in m]
    pre = g.meta.get("tokenizer.ggml.pre")
    if isinstance(pre, bytes):
        pre = pre.decode("utf-8", errors="ignore")
    if not pre:
        arch = g.meta.get("general.architecture") or ""
        if isinstance(arch, bytes):
            arch = arch.decode("utf-8", errors="ignore")
        if arch == "inkling2_loop":
            pre = "inkling2"
        elif arch in ("qwen2", "qwen35", "qwen4"):
            pre = "qwen2"
    spec = _GGUF_PRE_TOKENIZERS.get(pre)
    if spec is not None:
        pattern, trim_offsets, ignore_merges = spec
        tk = Tokenizer(models.BPE(vocab=vocab, merges=pair_merges, ignore_merges=ignore_merges))
        tk.pre_tokenizer = pre_tokenizers.Sequence([
            pre_tokenizers.Split(Regex(pattern), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, trim_offsets=trim_offsets, use_regex=False),
        ])
    else:
        tk = Tokenizer(models.BPE(vocab=vocab, merges=pair_merges))
        tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    if specials:
        tk.add_special_tokens(specials)
    return tk
