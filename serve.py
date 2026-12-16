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
import argparse
import base64
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import threading
import time
import uuid
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from shifter_serve.paths import REPO_ROOT as HERE, sqref  # noqa: E402
from compaction import (  # noqa: E402
    CompactionConfig,
    CompactionManager,
    CompactionResult,
    DEFAULT_BG_CHUNK,
    DEFAULT_MIN_FREE_MIB,
    DEFAULT_MIN_SAVINGS,
    DEFAULT_MIN_TOOL_TOKENS,
    DEFAULT_PROTECT_TOKENS,
    DEFAULT_START_TOKENS,
    DEFAULT_TARGET_TOKENS,
)
from shifter_serve.output import (  # noqa: E402
    INKLING_TAGS,
    InklingParser,
    PARAM_RE,
    TOOL_RE,
    _is_string_schema,
    _safe_tag_cut,
    _string_params,
    parse_tool_calls,
)
from shifter_serve.prompt import (  # noqa: E402
    DEFAULT_IMAGE_MAX_TOKENS,
    DEFAULT_IMAGE_MIN_PIXELS,
    _extract_image_url,
    _load_tokenizer,
    fetch_image_bytes,
    find_mmproj_file,
    normalize_messages,
    smart_resize_image,
)

from shifter_serve.engine import (  # noqa: E402
    ACTIVE_SPLIT_SLOT,
    ACTIVE_SYS_SLOT,
    CAND_SLOT,
    ClientGone,
    DEFAULT_CACHE_DIR,
    Engine,
    FEED_CHUNK,
    FG_SAVE_SLOT,
    Preempted,
    QWEN_EOS,
    SESSION_MIN_TOKENS,
    WorkerFailure,
    WorkerInputError,
    _mem_available_mib,
    model_fingerprint,
    prefix_key,
)

INKLING_EOS = (200006, 199999)  # <|content_model_end_sampling|>, <|endoftext|>
QWEN4_IMAGE_TOKEN_ID = 248056   # <|image_pad|>


BG_MAX_SESSIONS = 8    # conversational sessions tracked for background compaction


def _http_url(host, port):
    host = host or "0.0.0.0"
    if ":" in host:
        host = f"[{host}]"
    return f"http://{host}:{port}/v1"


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


class Model:
    def __init__(self, args):
        g = None
        if os.path.isdir(args.model):
            with open(os.path.join(args.model, "config.json"), "r", encoding="utf-8") as f:
                cfg = json.load(f)
            mtype = str(cfg.get("model_type", "")).lower()
            self.is_inkling = False
            self.is_qwen4 = ("qwen4" in mtype)
            self.eos = QWEN_EOS
            from tokenizers import Tokenizer
            tok_path = os.path.join(args.model, "tokenizer.json")
            if not os.path.isfile(tok_path):
                raise RuntimeError(f"tokenizer.json not found in {args.model}")
            self.tok = Tokenizer.from_file(tok_path)
            jinja_path = os.path.join(args.model, "chat_template.jinja")
            if os.path.isfile(jinja_path):
                with open(jinja_path, "r", encoding="utf-8") as f:
                    tmpl_src = f.read()
            else:
                with open(os.path.join(args.model, "tokenizer_config.json"), "r", encoding="utf-8") as f:
                    tmpl_src = json.load(f)["chat_template"]
            default_name = os.path.basename(os.path.abspath(args.model))
        else:
            g = sqref.Gguf(args.model)
            arch = g.meta.get("general.architecture", "")
            self.is_inkling = (arch == "inkling2_loop")
            self.is_qwen4 = (arch == "qwen4exp")
            self.eos = INKLING_EOS if self.is_inkling else QWEN_EOS
            self.tok = _load_tokenizer(g, args.model)
            if "resources.text.chat_template.jinja" in g.table:
                tmpl_src = bytes(g.raw("resources.text.chat_template.jinja")).decode()
            else:
                tmpl_src = g.meta["tokenizer.chat_template"]
            default_name = "inkling-2-mini" if self.is_inkling else ("qwen4-35b-a3b-shi4" if self.is_qwen4 else "qwen3.6-35b-a3b-sq4")
        from jinja2.sandbox import ImmutableSandboxedEnvironment

        def raise_exception(msg):
            raise ValueError(msg)

        def _tojson(v, indent=None, sort_keys=False, separators=None):
            return json.dumps(v, ensure_ascii=False, indent=indent, sort_keys=sort_keys, separators=separators)

        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        env.globals["raise_exception"] = raise_exception
        env.filters["tojson"] = _tojson
        tmpl_src = re.sub(r"\{%-?\s*(?:end)?generation\s*-?%\}", "", tmpl_src)
        self.template = env.from_string(tmpl_src)
        self.name = args.name or default_name
        self.reasoning_budget = getattr(args, "reasoning_budget", -1)
        if self.reasoning_budget >= 0 and not self.is_qwen4:
            raise ValueError("--reasoning-budget requires a Qwen4 model")
        self.default_thinking = False if args.no_thinking else None
        self.preserve_thinking = not args.no_preserve_thinking
        spec_k = (7 if args.draft else 3) if args.spec_k is None else args.spec_k
        mtp_vocab = (0 if args.draft else 65536) if args.mtp_vocab is None else args.mtp_vocab
        mmproj = (args.mmproj or "").strip()
        if mmproj.lower() in ("none", "off", "false"):
            mmproj = ""
        elif not mmproj and self.is_qwen4:
            mmproj = find_mmproj_file(args.model)
        self.allow_local_images = args.host in ("127.0.0.1", "localhost", "::1")
        self.image_max_pixels = max(DEFAULT_IMAGE_MIN_PIXELS, int(args.image_max_tokens) * 1024)
        self._img_cache = {}
        self._img_lock = threading.Lock()
        self._tok_count_cache = {}
        self._tok_count_lock = threading.Lock()
        self.compaction_config = CompactionConfig(
            mode=getattr(args, "compaction", "off"),
            start_tokens=getattr(args, "compact_start_tokens", DEFAULT_START_TOKENS),
            target_tokens=getattr(args, "compact_target_tokens", DEFAULT_TARGET_TOKENS),
            protect_tokens=getattr(args, "compact_protect_tokens", DEFAULT_PROTECT_TOKENS),
            min_savings=getattr(args, "compact_min_savings", DEFAULT_MIN_SAVINGS),
            min_tool_tokens=getattr(args, "compact_min_tool_tokens", DEFAULT_MIN_TOOL_TOKENS),
            mask_reasoning=bool(getattr(args, "compact_mask_reasoning", False)),
            report_effective_usage=bool(getattr(args, "report_effective_usage", False)),
            bg_chunk=max(64, int(getattr(args, "compact_bg_chunk", DEFAULT_BG_CHUNK))),
            bg_start_tokens=max(0, int(getattr(args, "compact_bg_start_tokens", 0))),
            min_free_mib=max(0, int(getattr(args, "compact_min_free_mib", DEFAULT_MIN_FREE_MIB))),
        )
        self.compactor = CompactionManager(self.compaction_config, text_tok_fn=self._count_text_tokens)
        self._compaction_lock = threading.Lock()
        self.engine = Engine(args.model, args.capacity, args.engine, cache_dir=args.cache_dir,
                             draft=args.draft, engram=args.engram, mmproj=mmproj,
                             spec_k=spec_k, mtp_vocab=mtp_vocab, eos=self.eos,
                             session_slots=args.session_slots, session_max_tokens=args.session_max_tokens,
                             stall_timeout=args.worker_stall_timeout,
                             preempt=getattr(args, "preempt", False),
                             preempt_chunk=getattr(args, "preempt_chunk", FEED_CHUNK))
        self._bg_state_lock = threading.Lock()
        self._bg_event = threading.Event()
        self._bg_stop = False
        self._latest_convos: "OrderedDict[str, dict]" = OrderedDict()
        self._convo_rev = 0
        self._bg_candidate = None
        self._bg_promoted_info = None
        self._bg_thread = None
        if self.compaction_config.background_enabled():
            self._bg_thread = threading.Thread(target=self._bg_compaction_thread, daemon=True)
            self._bg_thread.start()
        if g is not None:
            del g

    def template_kwargs(self, body, ephemeral=False):
        def as_bool(v, name):
            if not isinstance(v, bool):
                raise ValueError(f"{name} must be a boolean")
            return v

        raw_kwargs = body.get("chat_template_kwargs")
        if raw_kwargs is not None and not isinstance(raw_kwargs, dict):
            raise ValueError("chat_template_kwargs must be an object")
        kwargs = dict(raw_kwargs) if raw_kwargs else {}
        effort = kwargs.pop("reasoning_effort", None)
        if effort is None:
            effort = body.get("reasoning_effort")
        if effort is None and isinstance(body.get("reasoning"), dict):
            effort = body["reasoning"].get("effort")

        if self.is_inkling:
            preserve = kwargs.get("preserve_thinking")
            if preserve is None:
                preserve = as_bool(body["preserve_thinking"], "preserve_thinking") if body.get("preserve_thinking") is not None else self.preserve_thinking
            else:
                preserve = as_bool(preserve, "preserve_thinking")
            re_eff = None
            if kwargs.get("reasoning_effort") is not None:
                re_eff = kwargs["reasoning_effort"]
            elif effort is not None:
                re_eff = effort
            elif kwargs.get("enable_thinking") is not None:
                re_eff = 0.9 if as_bool(kwargs["enable_thinking"], "enable_thinking") else 0.0
            elif body.get("enable_thinking") is not None:
                re_eff = 0.9 if as_bool(body["enable_thinking"], "enable_thinking") else 0.0
            elif ephemeral or self.default_thinking is False:
                re_eff = 0.0
            if isinstance(re_eff, str):
                norm = re_eff.strip().lower()
                if norm in ("off", "disabled", "false"):
                    re_eff = 0.0
                elif norm in ("on", "true"):
                    re_eff = 0.9
                elif norm in ("none", "minimal", "low", "medium", "high", "xhigh", "max"):
                    re_eff = norm
                else:
                    try:
                        re_eff = float(norm)
                    except ValueError as exc:
                        raise ValueError(f"unsupported reasoning_effort: {re_eff!r}") from exc
            elif isinstance(re_eff, bool):
                re_eff = 0.9 if re_eff else 0.0
            elif isinstance(re_eff, (int, float)):
                re_eff = float(re_eff)
            elif re_eff is not None:
                raise ValueError(f"unsupported reasoning_effort: {re_eff!r}")
            keep = {"preserve_thinking": preserve}
            if re_eff is not None:
                keep["reasoning_effort"] = re_eff
            return keep

        if self.is_qwen4:
            if kwargs.get("preserve_thinking") is None:
                kwargs.pop("preserve_thinking", None)
                if body.get("preserve_thinking") is not None:
                    kwargs["preserve_thinking"] = as_bool(body["preserve_thinking"], "preserve_thinking")
                elif self.preserve_thinking:
                    kwargs["preserve_thinking"] = True
            else:
                kwargs["preserve_thinking"] = as_bool(kwargs["preserve_thinking"], "preserve_thinking")
            if effort is not None:
                if not isinstance(effort, str):
                    raise ValueError("reasoning_effort must be a string")
                norm = effort.strip().lower()
                q4_map = {"none": "off", "off": "off", "disabled": "off", "false": "off",
                          "minimal": "low", "low": "low", "medium": "high", "high": "high",
                          "on": "high", "true": "high", "xhigh": "xhigh", "max": "xhigh"}
                if norm not in q4_map:
                    raise ValueError(f"unsupported reasoning_effort: {effort!r}")
                kwargs["reasoning_effort"] = q4_map[norm]
            elif kwargs.get("enable_thinking") is None:
                kwargs.pop("enable_thinking", None)
                if body.get("enable_thinking") is not None:
                    kwargs["enable_thinking"] = as_bool(body["enable_thinking"], "enable_thinking")
                elif ephemeral:
                    kwargs["reasoning_effort"] = "off"
                elif self.default_thinking is not None:
                    kwargs["enable_thinking"] = self.default_thinking
            else:
                kwargs["enable_thinking"] = as_bool(kwargs["enable_thinking"], "enable_thinking")
            return kwargs

        if kwargs.get("preserve_thinking") is None:
            kwargs.pop("preserve_thinking", None)
            if body.get("preserve_thinking") is not None:
                kwargs["preserve_thinking"] = as_bool(body["preserve_thinking"], "preserve_thinking")
            elif self.preserve_thinking:
                kwargs["preserve_thinking"] = True
        else:
            kwargs["preserve_thinking"] = as_bool(kwargs["preserve_thinking"], "preserve_thinking")

        if kwargs.get("enable_thinking") is None:
            kwargs.pop("enable_thinking", None)
            if body.get("enable_thinking") is not None:
                kwargs["enable_thinking"] = as_bool(body["enable_thinking"], "enable_thinking")
            elif effort is not None:
                if not isinstance(effort, str):
                    raise ValueError("reasoning_effort must be a string")
                norm = effort.strip().lower()
                if norm in ("none", "off", "disabled", "false"):
                    kwargs["enable_thinking"] = False
                elif norm in ("minimal", "low", "medium", "high", "xhigh", "max", "on", "true"):
                    kwargs["enable_thinking"] = True
                else:
                    raise ValueError(f"unsupported reasoning_effort: {effort!r}")
            elif ephemeral:
                kwargs["enable_thinking"] = False
            elif self.default_thinking is not None:
                kwargs["enable_thinking"] = self.default_thinking
        else:
            kwargs["enable_thinking"] = as_bool(kwargs["enable_thinking"], "enable_thinking")
        return kwargs

    def _prep_image(self, url):
        raw = fetch_image_bytes(url, allow_local=self.allow_local_images)
        key = hashlib.sha256(raw).hexdigest()[:24] + f":{self.image_max_pixels}"
        with self._img_lock:
            hit = self._img_cache.get(key)
            if hit is not None:
                return hit
        from PIL import Image, ImageOps
        with Image.open(io.BytesIO(raw)) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            w_bar, h_bar = smart_resize_image(im.width, im.height, factor=32,
                                              min_pixels=DEFAULT_IMAGE_MIN_PIXELS,
                                              max_pixels=self.image_max_pixels)
            if (w_bar, h_bar) != (im.width, im.height):
                im = im.resize((w_bar, h_bar), Image.Resampling.BICUBIC)
            rgb_bytes = im.tobytes()
        nx, ny = w_bar // 32, h_bar // 32
        img_hash = hashlib.sha256(rgb_bytes).hexdigest()[:16] + f":{nx}x{ny}"
        rec = {
            "width": w_bar,
            "height": h_bar,
            "nx": nx,
            "ny": ny,
            "n_vis": nx * ny,
            "hash": img_hash,
            "rgb_b64": base64.b64encode(rgb_bytes).decode("ascii"),
        }
        with self._img_lock:
            if len(self._img_cache) >= 32:
                self._img_cache.pop(next(iter(self._img_cache)))
            self._img_cache[key] = rec
        return rec

    def _substitute_images(self, msgs):
        """Replace image parts with unique sentinels so Jinja preserves order cleanly."""
        uid = uuid.uuid4().hex[:12]
        sentinels = {}
        out = []
        idx = 0
        for m in msgs:
            c = m.get("content")
            if isinstance(c, list):
                new_parts = []
                changed = False
                for part in c:
                    if isinstance(part, dict) and part.get("type") in ("image", "image_url"):
                        if not self.is_qwen4 or not self.engine.vision:
                            raise ValueError("image inputs require a Qwen4 model loaded with --mmproj")
                        url = _extract_image_url(part)
                        info = self._prep_image(url)
                        tag = f"__SHIFTER_IMG_{uid}_{idx}__"
                        idx += 1
                        sentinels[tag] = info
                        new_parts.append({"type": "text", "text": f"<|vision_start|>{tag}<|vision_end|>"})
                        changed = True
                    else:
                        new_parts.append(part)
                if changed:
                    m2 = dict(m)
                    m2["content"] = new_parts
                    out.append(m2)
                    continue
            out.append(m)
        return out, sentinels

    def _encode_with_sentinels(self, text, sentinels):
        if not sentinels:
            return self.tok.encode(text, add_special_tokens=False).ids, []
        pat = re.compile("|".join(re.escape(k) for k in sentinels))
        keys = []
        spans = []
        pos = 0
        for m in pat.finditer(text):
            if m.start() > pos:
                keys.extend(self.tok.encode(text[pos:m.start()], add_special_tokens=False).ids)
            info = sentinels[m.group(0)]
            spans.append({"offset": len(keys), **info})
            keys.extend([(QWEN4_IMAGE_TOKEN_ID, info["hash"])] * info["n_vis"])
            pos = m.end()
        if pos < len(text):
            keys.extend(self.tok.encode(text[pos:], add_special_tokens=False).ids)
        return keys, spans

    def _count_text_tokens(self, text):
        if not text:
            return 0
        key = hashlib.sha256(text.encode("utf-8", errors="replace")).digest()
        with self._tok_count_lock:
            hit = self._tok_count_cache.get(key)
            if hit is not None:
                return hit
        count = len(self.tok.encode(text, add_special_tokens=False).ids)
        with self._tok_count_lock:
            if len(self._tok_count_cache) >= 8192:
                self._tok_count_cache.pop(next(iter(self._tok_count_cache)))
            self._tok_count_cache[key] = count
        return count

    def _compute_masked_token_delta(self, orig_msgs, eff_msgs):
        """Exact token difference across messages whose text content changed."""
        delta = 0
        for om, em in zip(orig_msgs, eff_msgs):
            if om is em:
                continue
            oc = om.get("content")
            ec = em.get("content")
            if oc != ec and isinstance(oc, str) and isinstance(ec, str):
                delta += self._count_text_tokens("\n" + oc + "\n") - self._count_text_tokens("\n" + ec + "\n")
            for rk in ("reasoning_content", "reasoning"):
                orv = om.get(rk)
                erv = em.get(rk)
                if orv != erv and isinstance(orv, str) and isinstance(erv, str):
                    delta += self._count_text_tokens(orv) - self._count_text_tokens(erv)
        return max(0, delta)

    def _render_and_encode(self, msgs, tools, tkw, add_generation_prompt=True):
        msgs_sub, sentinels = self._substitute_images(msgs)
        prompt = self.template.render(
            messages=msgs_sub, tools=tools, add_generation_prompt=add_generation_prompt, **tkw
        )
        if add_generation_prompt and self.is_inkling and not tools and tkw.get("reasoning_effort") in (0.0, "none"):
            prompt += "<|message_model|><|content_text|>"
        keys, spans = self._encode_with_sentinels(prompt, sentinels)
        return prompt, keys, spans, msgs_sub, sentinels

    def chat_reasoning_budget(self, body, ephemeral):
        cap = body.get("reasoning_budget_tokens", -1 if ephemeral else self.reasoning_budget)
        if type(cap) is not int or cap < -1:
            raise ValueError("reasoning_budget_tokens must be an integer >= -1")
        if cap >= 0 and (ephemeral or not self.is_qwen4):
            raise ValueError("reasoning_budget_tokens requires a non-ephemeral Qwen4 chat request")
        return cap

    def reasoning_close_token(self, prompt, ids, tkw):
        thinking_off = tkw.get("enable_thinking") is False or tkw.get("reasoning_effort") == "off"
        if thinking_off:
            if prompt.endswith(("<think>", "<think>\n")):
                raise ValueError("Qwen4 template opens a thinking block with thinking disabled")
            return None
        opener = "<|im_start|>assistant\n<think>"
        if not prompt.endswith((opener, opener + "\n")):
            raise ValueError("reasoning_budget_tokens requires a Qwen4 assistant thinking prefix")
        encode = lambda text: self.tok.encode(text, add_special_tokens=False).ids
        open_ids, close_ids = encode("<think>"), encode("</think>")
        if (len(open_ids) != 1 or len(close_ids) != 1 or open_ids == close_ids
                or not all(0 <= tok < self.engine.vocab for tok in open_ids + close_ids)
                or close_ids[0] in self.eos
                or self.tok.decode(open_ids, skip_special_tokens=False) != "<think>"
                or self.tok.decode(close_ids, skip_special_tokens=False) != "</think>"):
            raise ValueError("reasoning_budget_tokens requires single-token Qwen4 thinking markers")
        tail = open_ids + (encode("\n") if prompt.endswith("\n") else [])
        if ids[-len(tail):] != tail:
            raise ValueError("Qwen4 assistant thinking prefix does not end in the expected tokens")
        return close_ids[0]

    def prepare_chat(self, body, ephemeral=False, *, tkw=None):
        if tkw is None:
            tkw = self.template_kwargs(body, ephemeral=ephemeral)
        preserve = tkw.pop("preserve_thinking", True) if self.is_inkling else True
        msgs = normalize_messages(body["messages"])
        if self.is_inkling and not preserve:
            msgs = [{k: v for k, v in m.items() if k != "reasoning_content"} if m.get("role") == "assistant" else m
                    for m in msgs]
        comp_res = None
        tok_delta = 0
        if not ephemeral and self.compaction_config.enabled():
            with self._compaction_lock:
                comp_res = self.compactor.apply(msgs, tools=body.get("tools"))
            if comp_res.applied:
                tok_delta = self._compute_masked_token_delta(msgs, comp_res.messages)
                msgs = comp_res.messages
            if comp_res.rebuilt and self.compaction_config.background_enabled():
                with self._bg_state_lock:
                    cand = self._bg_candidate
                    if cand is not None and comp_res.session_key and cand["session_key"] == comp_res.session_key:
                        self._bg_candidate = None
                    pinfo = self._bg_promoted_info
                    if pinfo is not None and comp_res.session_key and pinfo["session_key"] == comp_res.session_key:
                        self._bg_promoted_info = None
        prompt, keys, spans, msgs_sub, sentinels = self._render_and_encode(
            msgs, body.get("tools"), tkw, add_generation_prompt=True
        )
        return prompt, keys, spans, (msgs_sub, sentinels, comp_res, tok_delta)

    def notify_turn_finished(self, orig_messages, assistant_msg, tools, tkw):
        """Record the latest authoritative state of this conversation's session."""
        if not self.compaction_config.background_enabled():
            return
        full_msgs = normalize_messages(list(orig_messages) + [assistant_msg])
        key = self.compactor.session_key_for(full_msgs, tools)
        if key is None:
            return
        with self._bg_state_lock:
            self._convo_rev += 1
            rec = self._latest_convos.get(key)
            if rec is None:
                rec = {"messages": [], "tools": None, "tkw": {}, "revision": 0}
                self._latest_convos[key] = rec
            rec["messages"] = full_msgs
            rec["tools"] = tools
            rec["tkw"] = dict(tkw)
            rec["revision"] = self._convo_rev
            self._latest_convos.move_to_end(key)
            while len(self._latest_convos) > BG_MAX_SESSIONS:
                self._latest_convos.popitem(last=False)
        self._bg_event.set()

    def _abandon_bg_candidate(self, e):
        if e.p is None:  # nothing to clean up on a dead worker
            return
        if e.live_owner == "candidate":
            e.ensure_active_live()
        e.call(op="free_snapshot", slot=CAND_SLOT)
        e.call(op="free_snapshot", slot=FG_SAVE_SLOT)
        e.fg_saved_tokens = None

    def _drop_stale_bg_candidate(self, reason):
        """Drop candidate and promotion metadata without touching a failed worker."""
        with self._bg_state_lock:
            self._bg_candidate = None
            self._bg_promoted_info = None
        sys.stderr.write(f"bg_compact: dropped candidate ({reason})\n")

    def _bg_compaction_loop(self):
        """Opportunistic, resumable background candidate prefill loop (Phase 3)."""
        e = self.engine
        bg_chunk = self.compaction_config.bg_chunk
        while not self._bg_stop:
            self._bg_event.wait(timeout=1.0)
            self._bg_event.clear()
            while not self._bg_stop:
                # Never respawn from here: recovery belongs to the next request.
                if e.p is None:
                    break
                if e.fg_waiting > 0:
                    break
                avail_mib = _mem_available_mib()
                if avail_mib is not None and avail_mib < self.compaction_config.min_free_mib:
                    with self._bg_state_lock:
                        had_cand = self._bg_candidate is not None
                        self._bg_candidate = None
                    if had_cand:
                        with e.lock:
                            self._abandon_bg_candidate(e)
                        sys.stderr.write(f"bg_compact: paused due to low MemAvailable ({avail_mib:.0f} MiB)\n")
                    break

                with self._bg_state_lock:
                    convos = dict(self._latest_convos)
                    cand = self._bg_candidate
                if not convos:
                    break

                # Resume/update the active candidate for its own session, or pick
                # the most recently updated session that still warrants one.
                need_abandon = False
                latest = None
                plan = None
                if cand is not None:
                    latest = convos.get(cand["session_key"])
                    if latest is None:
                        need_abandon = True
                else:
                    for key in reversed(list(convos)):
                        rec = convos[key]
                        with self._compaction_lock:
                            plan = self.compactor.plan_candidate(
                                rec["messages"], tools=rec["tools"], allow_last_turn=True
                            )
                        if plan is not None:
                            latest = rec
                            break

                if cand is None and latest is None:
                    break
                if need_abandon:
                    pass
                elif cand is None:
                    _, keys, spans, _, _ = self._render_and_encode(
                        plan.compacted_messages, latest["tools"], latest["tkw"], add_generation_prompt=False
                    )
                    if len(keys) >= e.capacity:
                        break
                    cand = {
                        "session_key": plan.session_key,
                        "target_turn_hashes": plan.target_turn_hashes,
                        "pos": 0,
                        "tokens": keys,
                        "images": spans,
                        "revision": latest["revision"],
                        "bg_tokens_fed": 0,
                        "generation": e.generation,
                    }
                    with self._bg_state_lock:
                        self._bg_candidate = cand
                    sys.stderr.write(
                        f"bg_compact: planned candidate@{len(keys)} "
                        f"(orig~={plan.original_est_tokens}, turns={plan.target_k})\n"
                    )
                elif cand["revision"] != latest["revision"]:
                    with self._compaction_lock:
                        eff_msgs = self.compactor.render_for_candidate(
                            latest["messages"], cand["target_turn_hashes"], tools=latest["tools"]
                        )
                    if eff_msgs is None:
                        need_abandon = True
                    else:
                        _, keys, spans, _, _ = self._render_and_encode(
                            eff_msgs, latest["tools"], latest["tkw"], add_generation_prompt=False
                        )
                        if len(keys) >= e.capacity:
                            need_abandon = True
                        else:
                            old_pos = cand["pos"]
                            if old_pos > len(keys) or keys[:old_pos] != cand["tokens"][:old_pos]:
                                cand["pos"] = 0
                            cand["tokens"] = keys
                            cand["images"] = spans
                            cand["revision"] = latest["revision"]
                            sys.stderr.write(
                                f"bg_compact: catchup candidate@{len(keys)} (pos={cand['pos']})\n"
                            )

                if need_abandon:
                    with self._bg_state_lock:
                        self._bg_candidate = None
                    with e.lock:
                        self._abandon_bg_candidate(e)
                    sys.stderr.write("bg_compact: abandoned diverged candidate\n")
                    continue

                # Run preemptible prefill slices under Engine.lock while idle.
                if e.fg_waiting > 0:
                    break
                promoted = False
                with e.lock:
                    if e.fg_waiting > 0:
                        break
                    if e.p is None:  # retired while we waited for the lock
                        break
                    if cand["generation"] != e.generation:
                        # The worker that prefilled this candidate is gone.
                        self._drop_stale_bg_candidate("worker generation changed")
                        continue
                    if e.live_owner == "active" and e.fg_saved_tokens != e.tokens and len(e.tokens) > 0:
                        e.call(op="snapshot", slot=FG_SAVE_SLOT, kv=True)
                        e.fg_saved_tokens = list(e.tokens)

                    toks = cand["tokens"]
                    imgs = cand["images"]
                    if e.live_owner != "candidate":
                        if cand["pos"] > 0:
                            res = e.call(op="restore", slot=CAND_SLOT)
                            if not res.get("ok"):
                                cand["pos"] = 0
                        if cand["pos"] == 0:
                            best_len, best_slot = 0, None
                            for slot, rec in e.pinned.items():
                                ptoks = rec["tokens"]
                                n = len(ptoks)
                                if n < len(toks) and n > best_len and toks[:n] == ptoks:
                                    best_len, best_slot = n, slot
                            if best_slot is not None:
                                e.call(op="restore", slot=best_slot)
                                cand["pos"] = best_len
                            else:
                                e.call(op="reset")
                                cand["pos"] = 0
                        e.live_owner = "candidate"

                    while not self._bg_stop and cand["pos"] < len(toks):
                        if e.fg_waiting > 0:
                            break
                        with self._bg_state_lock:
                            rec = self._latest_convos.get(cand["session_key"])
                            if rec is None or rec["revision"] != cand["revision"]:
                                break
                        avail_now = _mem_available_mib()
                        if avail_now is not None and avail_now < self.compaction_config.min_free_mib:
                            break
                        start = cand["pos"]
                        end = min(len(toks), start + bg_chunk)
                        for im in imgs or ():
                            s0 = im["offset"]
                            s1 = s0 + im["n_vis"]
                            if s0 < end < s1:
                                end = s1
                        e._feed_slice(toks, start, end, images=imgs)
                        cand["bg_tokens_fed"] += end - start
                        cand["pos"] = end

                    with self._bg_state_lock:
                        rec = self._latest_convos.get(cand["session_key"])
                        cur_rev = rec["revision"] if rec is not None else None
                        fg_wait = e.fg_waiting

                    if cand["pos"] == len(toks) and cur_rev == cand["revision"] and fg_wait == 0:
                        e.tokens = list(toks)
                        e.live_owner = "active"
                        e.active = {}
                        e.fg_saved_tokens = None
                        e.call(op="free_snapshot", slot=CAND_SLOT)
                        e.call(op="free_snapshot", slot=FG_SAVE_SLOT)
                        with self._compaction_lock:
                            self.compactor.promote_candidate(cand["session_key"], cand["target_turn_hashes"])
                        with self._bg_state_lock:
                            self._bg_promoted_info = {
                                "session_key": cand["session_key"],
                                "bg_tokens": cand["bg_tokens_fed"],
                            }
                            self._bg_candidate = None
                        promoted = True
                        sys.stderr.write(
                            f"bg_compact: promoted candidate@{len(toks)} "
                            f"(turns={len(cand['target_turn_hashes'])}, bg_fed={cand['bg_tokens_fed']})\n"
                        )
                    else:
                        e.call(op="snapshot", slot=CAND_SLOT, kv=True)
                        sys.stderr.write(
                            f"bg_compact: paused candidate@{cand['pos']}/{len(toks)} "
                            f"(fg_wait={fg_wait}, rev={cur_rev}/{cand['revision']})\n"
                        )

                if promoted:
                    break
                time.sleep(0.01)

    def _bg_compaction_thread(self):
        """Restart the background loop after a worker fault; drops stale state."""
        while not self._bg_stop:
            try:
                self._bg_compaction_loop()
                return
            except (WorkerFailure, WorkerInputError) as exc:
                self._drop_stale_bg_candidate(f"worker failure: {exc}")

    def render(self, body, ephemeral=False):
        prompt, _, _, _ = self.prepare_chat(body, ephemeral=ephemeral)
        return prompt

    def sampling(self, body):
        def num(key, default, cast=float):
            v = body.get(key)
            return default if v is None else cast(v)

        top_k = num("top_k", 20, int)
        if top_k < 0:
            raise ValueError("top_k must be >= 0")
        rep = num("repetition_penalty", 1.0)
        if not (rep > 0.0):
            raise ValueError("repetition_penalty must be > 0")
        s = {
            "temperature": num("temperature", 0.6),
            "top_p": num("top_p", 0.95),
            "top_k": top_k,
            "min_p": num("min_p", 0.0),
            "presence_penalty": num("presence_penalty", 0.0),
            "repetition_penalty": rep,
        }
        if body.get("seed") is not None:
            s["seed"] = int(body["seed"])
        return s

    def compute_splits(self, body, ids, prep_ctx=None):
        """Return (split, sys_split, query_split) token boundaries for prefix caching."""
        if prep_ctx is not None:
            msgs, sentinels = prep_ctx[0], prep_ctx[1]
        else:
            msgs = normalize_messages(body["messages"])
            sentinels = {}
        tools = body.get("tools")
        kwargs = self.template_kwargs(body)
        preserve = kwargs.pop("preserve_thinking", True) if self.is_inkling else True
        if self.is_inkling and not preserve:
            msgs = [{k: v for k, v in m.items() if k != "reasoning_content"} if m.get("role") == "assistant" else m
                    for m in msgs]

        split = None
        try:
            base = self.template.render(messages=msgs, tools=tools, add_generation_prompt=False, **kwargs)
            b, _ = self._encode_with_sentinels(base, sentinels)
            if len(b) < len(ids) and ids[:len(b)] == b:
                split = len(b)
            elif self.is_inkling and len(b) == len(ids):
                split = len(b)
        except Exception:
            pass

        sys_split = None
        try:
            first_non_sys = 0
            while first_non_sys < len(msgs) and msgs[first_non_sys].get("role") in ("system", "developer"):
                first_non_sys += 1
            if first_non_sys > 0 or tools:
                sentinel = "__SHIFTER_SYS_SPLIT__"
                probe = self.template.render(
                    messages=msgs[:first_non_sys] + [{"role": "user", "content": sentinel}],
                    tools=tools, add_generation_prompt=False, **kwargs,
                )
                marker = ("<|message_user|><|content_text|>" if self.is_inkling else "<|im_start|>user\n") + sentinel
                idx = probe.rfind(marker)
                if idx > 0:
                    s, _ = self._encode_with_sentinels(probe[:idx], sentinels)
                    if 0 < len(s) < len(ids) and ids[:len(s)] == s:
                        sys_split = len(s)
        except Exception:
            pass

        query_split = None
        try:
            last_q = -1
            for i in range(len(msgs) - 1, -1, -1):
                if msgs[i].get("role") == "user":
                    c = msgs[i].get("content")
                    if isinstance(c, str) and c.strip().startswith("<tool_response>") and c.strip().endswith("</tool_response>"):
                        continue
                    last_q = i
                    break
            if 0 <= last_q < len(msgs) - 1:
                q_str = self.template.render(messages=msgs[:last_q + 1], tools=tools,
                                             add_generation_prompt=False, **kwargs)
                q, _ = self._encode_with_sentinels(q_str, sentinels)
                if 0 < len(q) < len(ids) and ids[:len(q)] == q:
                    query_split = len(q)
        except Exception:
            pass

        preuser_split = None
        try:
            if len(msgs) > 1:
                pre_str = self.template.render(messages=msgs[:-1], tools=tools,
                                               add_generation_prompt=False, **kwargs)
                p, _ = self._encode_with_sentinels(pre_str, sentinels)
                if 0 < len(p) < len(ids) and ids[:len(p)] == p:
                    preuser_split = len(p)
        except Exception:
            pass

        return split, sys_split, query_split, preuser_split

    def run(self, prompt_ids, body, split=None, sys_split=None, query_split=None, ephemeral=False,
            skip_special_tokens=None, on_progress=None, images=None, comp_ctx=None,
            reasoning_budget=None, serial=None, preuser_split=None):
        """Yield (delta_text, finish) pieces; holds the engine lock throughout.

        reasoning_budget is None or (remaining_tokens, close_token_id); while it is
        active, consumed samples are charged and the close token is forced at zero."""
        if skip_special_tokens is None:
            skip_special_tokens = not (self.is_inkling or self.is_qwen4)
        max_tokens = int(body.get("max_completion_tokens") or body.get("max_tokens") or 4096)
        stops = body.get("stop") or []
        if isinstance(stops, str):
            stops = [stops]
        e = self.engine
        budget = None
        close_text = "</think" + ">"
        if reasoning_budget is not None and not ephemeral:
            left, close_id = reasoning_budget
            budget = {"active": True, "left": int(left)}

            def force_token():
                return close_id if budget["active"] and budget["left"] <= 0 else None
        with e.lock:
            t0 = time.time()
            limit = min(max_tokens, e.capacity - len(prompt_ids) - 1)
            if ephemeral:
                fed = len(prompt_ids)
                gen = e.run_ephemeral(prompt_ids, limit, self.sampling(body),
                                      allow_spec=not stops, progress_cb=on_progress, images=images)
                t1 = None
            else:
                fed = e.prepare(prompt_ids, split=split, sys_split=sys_split,
                                query_split=query_split, preuser_split=preuser_split,
                                progress_cb=on_progress, images=images,
                                preempted=(lambda: e.fg_serial != serial) if serial is not None else None)
                t1 = time.time()
                gen = e.generate(limit, self.sampling(body), allow_spec=not stops,
                                 reasoning_budget=force_token if budget is not None else None,
                                 budget_active=(lambda: budget["active"]) if budget is not None else None,
                                 budget_left=(lambda: budget["left"]) if budget is not None else None)
            out, text, finish = [], "", "length"
            # Incremental detokenization over a short window (prefix/read offsets).
            pre, rd = 0, 0
            clean = False  # False => the consumer vanished mid-decode (client gone)
            try:
                for item in gen:
                    if serial is not None and e.fg_serial != serial:
                        finish = None  # superseded by a newer request; handler stops quietly
                        break
                    tok, consumed = item if budget is not None else (item, True)
                    if t1 is None:
                        t1 = time.time()
                    if tok in self.eos:
                        finish = "stop"
                        clean = True
                        break
                    if not consumed:
                        break
                    out.append(tok)
                    canonical_close = budget is not None and budget["active"] and tok == close_id
                    if budget is not None and budget["active"] and not canonical_close:
                        budget["left"] -= 1
                    prev = self.tok.decode(out[pre:rd], skip_special_tokens=skip_special_tokens)
                    cur = self.tok.decode(out[pre:], skip_special_tokens=skip_special_tokens)
                    delta = cur[len(prev):]
                    if canonical_close:
                        # Flush buffered bytes at the committed close before resuming answer decoding.
                        if not cur.startswith(prev) or not delta.endswith(close_text):
                            delta = self.tok.decode(out[rd:-1], skip_special_tokens=skip_special_tokens) + close_text
                        pre = rd = len(out)
                        budget["active"] = False
                    else:
                        if not delta or cur.endswith("\ufffd"):
                            continue
                        pre, rd = rd, len(out)
                    full = text + delta
                    cut = min((full.find(s, max(0, len(text) - len(s))) for s in stops if s in full), default=-1)
                    if cut >= 0:
                        yield full[len(text):cut], None
                        finish = "stop"
                        clean = True
                        break
                    if budget is not None and budget["active"] and (
                            close_text in full[max(0, len(text) - len(close_text) + 1):]):
                        budget["active"] = False
                    yield delta, None
                    text = full
                else:
                    clean = True
            finally:
                gen.close()
                if not clean and not ephemeral:
                    # Rewind past the discarded partial answer so the live prefix
                    # cache still matches the next request for this conversation.
                    try:
                        e.rollback_to_prompt()
                    except Exception:
                        pass  # engine already failed; nothing sane to roll back to
            if t1 is None:
                t1 = time.time()
            decode_s = max(1e-6, time.time() - t1)
            rounds, acc, dr = e.last_spec
            spec_str = f", spec {len(out)/rounds:.2f}/rnd ({acc}/{dr})" if rounds and dr else ""
            eff_prompt_tokens = len(prompt_ids)
            comp_res, tok_delta = comp_ctx if comp_ctx is not None else (None, 0)
            orig_prompt_tokens = eff_prompt_tokens + (tok_delta if comp_res and comp_res.applied else 0)
            comp_meta = None
            if comp_res is not None and self.compaction_config.enabled():
                bg_toks = 0
                if self.compaction_config.background_enabled():
                    with self._bg_state_lock:
                        pinfo = self._bg_promoted_info
                        if pinfo is not None and (not comp_res.session_key or pinfo["session_key"] == comp_res.session_key):
                            bg_toks = pinfo["bg_tokens"]
                            self._bg_promoted_info = None
                comp_meta = comp_res.to_metadata(
                    original_prompt_tokens=orig_prompt_tokens,
                    effective_prompt_tokens=eff_prompt_tokens,
                    cached_tokens=e.last_cached_tokens,
                    newly_prefilled_tokens=fed,
                    background_compaction_tokens=bg_toks,
                )
            self.stats = {"prompt_tokens": eff_prompt_tokens,
                          "original_prompt_tokens": orig_prompt_tokens,
                          "effective_prompt_tokens": eff_prompt_tokens,
                          "cached_tokens": e.last_cached_tokens,
                          "prefilled": fed,
                          "cache": e.last_cache,
                          "completion_tokens": len(out), "prefill_s": t1 - t0,
                          "decode_s": decode_s,
                          "tok_s": len(out) / decode_s if len(out) else 0.0,
                          "spec_str": spec_str,
                          "compaction": comp_meta}
            yield "", finish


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

    def _build_usage(self, m, reasoning_text):
        eff_toks = m.stats["effective_prompt_tokens"]
        orig_toks = m.stats["original_prompt_tokens"]
        report_eff = m.compaction_config.report_effective_usage
        prompt_toks = eff_toks if report_eff else orig_toks
        comp_toks = m.stats["completion_tokens"]
        r_clean = (reasoning_text or "").strip("\n")
        reasoning_toks = m._count_text_tokens(r_clean) if r_clean else 0
        usage = {
            "prompt_tokens": prompt_toks,
            "completion_tokens": comp_toks,
            "total_tokens": prompt_toks + comp_toks,
            "prompt_tokens_details": {"cached_tokens": m.stats["cached_tokens"]},
            "completion_tokens_details": {"reasoning_tokens": reasoning_toks},
        }
        if m.stats.get("compaction") is not None:
            usage["shifter_compaction"] = m.stats["compaction"]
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
                                    on_progress=on_progress, images=images, comp_ctx=comp_ctx):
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
            usage = self._build_usage(m, reasoning)
            sys.stderr.write("chat: %(prompt_tokens)d prompt (%(prefilled)d prefilled, %(prefill_s).2f s, %(cache)s), "
                             "%(completion_tokens)d out (%(decode_s).2f s, %(tok_s).1f tok/s%(spec_str)s)\n" % m.stats)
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
                                reasoning_budget=budget):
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
        usage = self._build_usage(m, reasoning)
        if m.stats.get("compaction"):
            cm = m.stats["compaction"]
            comp_note = (f", compact orig={cm['original_prompt_tokens']} eff={cm['effective_prompt_tokens']} "
                         f"turns={cm['compacted_turns']}/{cm['completed_turns']} masked={cm['masked_tool_outputs']}")
        else:
            comp_note = ""
        sys.stderr.write(("chat: %(prompt_tokens)d prompt (%(prefilled)d prefilled, %(prefill_s).2f s, %(cache)s), "
                          "%(completion_tokens)d out (%(decode_s).2f s, %(tok_s).1f tok/s%(spec_str)s)" % m.stats)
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
        text, finish = "", None
        for delta, fin in m.run(ids, body, skip_special_tokens=True):
            text += delta
            finish = fin or finish
        self.send_json(200, {"id": "cmpl-" + uuid.uuid4().hex, "object": "text_completion",
                             "created": int(time.time()), "model": m.name,
                             "choices": [{"index": 0, "text": text, "finish_reason": finish}],
                             "usage": {"prompt_tokens": len(ids), "completion_tokens": m.stats["completion_tokens"]}})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(HERE, "models/Qwen3.6-35B-A3B-SQ4.gguf"))
    ap.add_argument("--draft", default="",
                    help="Optional DSpark drafter GGUF (e.g. models/inkling2/Inkling-2-Mini-DSpark.gguf)")
    ap.add_argument("--engram", default="",
                    help="Optional PLE engram GGUF for Qwen4 (auto-detected next to --model if omitted)")
    ap.add_argument("--mmproj", default="",
                    help="Optional vision mmproj GGUF for Qwen4 (auto-detected next to --model; pass 'none' to disable)")
    ap.add_argument("--image-max-tokens", type=int, default=DEFAULT_IMAGE_MAX_TOKENS,
                    help="Max visual tokens per image before resizing (default: 4096)")
    ap.add_argument("--engine", default=os.path.join(HERE, "build/engine"))
    ap.add_argument("--name", default=None,
                    help="Model id reported by /v1/models (default: inferred from checkpoint)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--capacity", type=int, default=204800)
    ap.add_argument("--cache-dir", default=DEFAULT_CACHE_DIR,
                    help="Directory for persisted system-prompt KV caches (empty to disable)")
    ap.add_argument("--reasoning-budget", type=int, default=-1,
                    help="Limit generated reasoning tokens on Qwen4 chat requests (-1 is unlimited)")
    ap.add_argument("--session-slots", type=int, default=0,
                    help="Conversations kept parked in GPU snapshots when another one takes over the engine, "
                         "so clients alternating between chats do not prefill them again (default 0: off)")
    ap.add_argument("--session-max-tokens", type=int, default=32768,
                    help="Do not park conversations longer than this (each parked one holds a KV copy)")
    ap.add_argument("--worker-stall-timeout", type=float, default=0.0,
                    help="Kill and restart the engine worker after this many seconds without any reply "
                         "or progress while a request is pending (default 0: off)")
    ap.add_argument("--no-thinking", action="store_true",
                    help="Default thinking off when requests do not set enable_thinking or reasoning_effort")
    ap.add_argument("--no-preserve-thinking", action="store_true",
                    help="Strip <think> blocks from earlier turns (default keeps them for KV cache reuse)")
    ap.add_argument("--preempt", action="store_true",
                    help="A newer chat request stops the one in flight (prefill or decode) instead of "
                         "queueing behind it; the stopped request gets a request_superseded error. "
                         "Meant for one interactive user whose client does not close abandoned streams")
    ap.add_argument("--preempt-chunk", type=int, default=FEED_CHUNK,
                    help="Tokens per engine feed call while --preempt is on (default 4096). "
                         "Trade-off: cancel wait is roughly N divided by prefill speed (4096 ~= 7 s "
                         "at ~650 tok/s), while each extra feed call costs ~5-10%% prefill throughput "
                         "on iGPUs; prefer a larger N (e.g. 8192) when long prefills are much more "
                         "common than cancels")
    ap.add_argument("--spec-k", type=int, default=None,
                    help="Speculative draft tokens per step (0 to disable; defaults to 7 with --draft, else 3)")
    ap.add_argument("--mtp-vocab", type=int, default=None,
                    help="Draft shortlist vocabulary size (0 for full vocab; defaults to 0 with --draft, else 65536)")
    ap.add_argument("--compaction", choices=("off", "mask", "bg_mask"), default="off",
                    help="Transparent server-side context compaction mode (default: off)")
    ap.add_argument("--compact-start-tokens", type=int, default=DEFAULT_START_TOKENS,
                    help="Effective prompt token threshold to trigger compaction (default: 24576)")
    ap.add_argument("--compact-target-tokens", type=int, default=DEFAULT_TARGET_TOKENS,
                    help="Target effective prompt tokens after compaction (default: 16384)")
    ap.add_argument("--compact-protect-tokens", type=int, default=DEFAULT_PROTECT_TOKENS,
                    help="Minimum recent tokens protected verbatim at turn boundaries (default: 12288)")
    ap.add_argument("--compact-min-savings", type=int, default=DEFAULT_MIN_SAVINGS,
                    help="Minimum estimated token reduction required before compacting (default: 2048)")
    ap.add_argument("--compact-min-tool-tokens", type=int, default=DEFAULT_MIN_TOOL_TOKENS,
                    help="Minimum tool output size in tokens eligible for masking (default: 128)")
    ap.add_argument("--compact-mask-reasoning", action="store_true",
                    help="Also strip historical reasoning_content inside compacted turns")
    ap.add_argument("--compact-bg-chunk", type=int, default=DEFAULT_BG_CHUNK,
                    help="Tokens per preemptible background prefill slice in bg_mask mode (default: 512)")
    ap.add_argument("--compact-bg-start-tokens", type=int, default=0,
                    help="Effective tokens to start background candidate prefill (default: auto)")
    ap.add_argument("--compact-min-free-mib", type=int, default=DEFAULT_MIN_FREE_MIB,
                    help="Minimum MemAvailable MiB required for background candidate state (default: 4096)")
    ap.add_argument("--report-effective-usage", action="store_true",
                    help="Report post-compaction effective tokens in OpenAI usage.prompt_tokens")
    args = ap.parse_args()
    if args.reasoning_budget < -1:
        ap.error("--reasoning-budget must be >= -1")
    try:
        os.nice(10)
    except OSError:
        pass
    sys.stderr.write(f"starting server on {_http_url(args.host, args.port)} (loading model)\n")
    sys.stderr.flush()
    tLoad = time.time()
    Handler.model = Model(args)
    loadSec = time.time() - tLoad
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    url = _http_url(args.host, srv.server_address[1])
    sys.stderr.write(f"serving {Handler.model.name} on {url} (port {srv.server_address[1]}) in {loadSec:.1f} s\n")
    sys.stderr.flush()
    srv.serve_forever()


if __name__ == "__main__":
    main()
