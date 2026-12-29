"""Chat model metadata, chat templating and generation for shifter-780m."""

import base64
import hashlib
import io
import json
import os
import re
import sys
import threading
import time
import uuid
from collections import OrderedDict
from functools import cached_property

from compaction import (
    CompactionConfig,
    CompactionManager,
    DEFAULT_BG_CHUNK,
    DEFAULT_MIN_FREE_MIB,
    DEFAULT_MIN_SAVINGS,
    DEFAULT_MIN_TOOL_TOKENS,
    DEFAULT_PROTECT_TOKENS,
    DEFAULT_START_TOKENS,
    DEFAULT_TARGET_TOKENS,
)
from .engine import (
    CAND_SLOT,
    Engine,
    FEED_CHUNK,
    FG_SAVE_SLOT,
    QWEN_EOS,
    WorkerFailure,
    WorkerInputError,
    _mem_available_mib,
)
from .output import TOOL_CLOSE_TAG, TOOL_OPEN_TAG
from .paths import sqref
from .prompt import (
    DEFAULT_IMAGE_MIN_PIXELS,
    TEMPLATE_MARK,
    _extract_image_url,
    _load_tokenizer,
    fetch_image_bytes,
    find_mmproj_file,
    normalize_messages,
    smart_resize_image,
)
from .tool_grammar import TOOL_XML_RE, token_byte_table, tool_grammar_tools

INKLING_EOS = (200006, 199999)  # <|content_model_end_sampling|>, <|endoftext|>
QWEN4_IMAGE_TOKEN_ID = 248056   # <|image_pad|>
# These tags split the thinking block from the answer. For Qwen4 the block ends at the close
# tag's own token, wherever that stands in a line; the same text spelled with ordinary tokens
# is not a close. For other models the end is found by text (http_api._think_close_index).
# Qwen4's tool calls are found by the tokens of their tags in the same way.
THINK_OPEN_TAG = "<think" + ">"
THINK_CLOSE_TAG = "</think" + ">"
OUTPUT_TAGS = frozenset((THINK_CLOSE_TAG, TOOL_OPEN_TAG, TOOL_CLOSE_TAG))


BG_MAX_SESSIONS = 8    # conversational sessions tracked for background compaction


# Sampling defaults for requests that omit them (--temperature / --top-p / --top-k).
DEFAULT_SAMPLING = {"temperature": 0.6, "top_p": 0.95, "top_k": 20}
# Completion tokens when a request gives no max_tokens (--max-tokens); 0 = to the end of the context.
DEFAULT_MAX_TOKENS = 0


class Model:
    tool_grammar_base = None  # the tool-call grammar's token ids (_init_tool_grammar), if supported
    token_tags = frozenset()  # the OUTPUT_TAGS to find by their token (Qwen4), not by text
    # Per-run task identifier published as /slots id_task (llama.cpp's task id
    # analogue); run() increments it, so a class default keeps partial Model
    # instances (tests) working without an explicit __init__.
    task_seq = 0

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
        self.token_tags = self._find_token_tags()
        from jinja2.sandbox import ImmutableSandboxedEnvironment

        def raise_exception(msg):
            raise ValueError(msg)

        def _tojson(v, indent=None, sort_keys=False, separators=None):
            return json.dumps(v, ensure_ascii=False, indent=indent, sort_keys=sort_keys, separators=separators)

        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        env.globals["raise_exception"] = raise_exception
        env.filters["tojson"] = _tojson
        tmpl_src = re.sub(r"\{%-?\s*(?:end)?generation\s*-?%\}", "", tmpl_src)
        self.template = env.from_string(self._mark_control(tmpl_src))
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
        # llama.cpp-compatible slots surface: GET /slots can be turned off with
        # --no-slots; POST /slots actions need --slot-save-path (empty = off).
        self.endpoint_slots = bool(getattr(args, "slots", True))
        self.slot_save_path = str(getattr(args, "slot_save_path", "") or "")
        self.engine = Engine(args.model, args.capacity, args.engine, cache_dir=args.cache_dir,
                             device=getattr(args, "device", ""),
                             draft=args.draft, engram=args.engram, mmproj=mmproj,
                             spec_k=spec_k, mtp_vocab=mtp_vocab, mtp_file=args.mtp_file, eos=self.eos,
                             session_slots=args.session_slots, session_max_tokens=args.session_max_tokens,
                             kv_budget=getattr(args, "kv_budget", 0),
                             stall_timeout=args.worker_stall_timeout,
                             preempt=getattr(args, "preempt", False),
                             preempt_chunk=getattr(args, "preempt_chunk", FEED_CHUNK))
        self.tool_grammar_base = self._init_tool_grammar(tmpl_src, getattr(args, "tool_grammar", True))
        # Counters of the most recently completed run (written at the end of
        # run(), read by GET /slots); None until the first request completes.
        self.last_stats = None
        # Counters of the run currently in flight, published by run() for GET
        # /slots while it executes (every generation path, not just foreground
        # ones); None when no run is active.
        self.live_stats = None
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

    def _single_token(self, text):
        """The id of the one token that spells `text`, or None."""
        ids = self.tok.encode(text, add_special_tokens=False).ids
        return ids[0] if len(ids) == 1 and self.tok.decode(ids, skip_special_tokens=False) == text else None

    def _find_token_tags(self):
        """The value of token_tags: the call tags only as a pair and together with `</think>`."""
        if not self.is_qwen4 or self._single_token(THINK_CLOSE_TAG) is None:
            return frozenset()
        if any(self._single_token(tag) is None for tag in OUTPUT_TAGS):
            return frozenset((THINK_CLOSE_TAG,))
        return OUTPUT_TAGS

    def _init_tool_grammar(self, template_src, enabled):
        """Token ids of the tool-call grammar for this model, or None (then calls are parsed as written).

        Needs a template that writes Qwen XML calls, a single-token `<tool_call>`, a byte-level BPE
        tokenizer and an engine with caps.tool_grammar; sends the engine the token table."""
        if not enabled or not TOOL_XML_RE.search(template_src) or not self.engine.caps.get("tool_grammar"):
            return None

        one = self._single_token
        base = {"trigger": one("<tool_call>"), "think_open": one("<think>"), "think_close": one("</think>")}
        table = token_byte_table(json.loads(self.tok.to_str()), self.engine.vocab)
        if base["trigger"] is None or table is None:
            return None
        token_bytes, added = table
        # No control token may appear inside a call: the added tokens, whatever their `special` flag
        # (GGUF vocabularies may mark them user-defined), and the stop and grammar tokens themselves.
        special = set(added) | {t for t in base.values() if t is not None}
        special |= {t for t in self.eos if 0 <= t < len(token_bytes)}
        self.engine.set_token_table(token_bytes, sorted(special))
        return base

    def tool_grammar(self, body, prompt_ids):
        """The worker grammar for a request: its tools and whether the prompt leaves a thinking block open."""
        base = self.tool_grammar_base
        if base is None or not body.get("tools") or body.get("tool_choice") == "none" or not self.engine.grammar_ok():
            return None
        tools = tool_grammar_tools(body.get("tools"))
        if tools is None:
            return None
        # The prompt leaves a thinking block open when its last think tag is an opening one.
        marks = (base["think_open"], base["think_close"])
        last = next((t for t in reversed(prompt_ids) if t in marks), None)
        return dict(base, in_think=last is not None and last == base["think_open"], tools=tools)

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

    @cached_property
    def _control_re(self):
        """Matches the string of any added (control) token, longest first."""
        added = sorted((t.content for t in self.tok.get_added_tokens_decoder().values()), key=len, reverse=True)
        return re.compile("|".join(map(re.escape, added)))

    def _mark_control(self, text):
        """Qwen4 template text with TEMPLATE_MARK before each control token it writes."""
        return self._control_re.sub(lambda m: TEMPLATE_MARK + m[0], text) if self.is_qwen4 else text

    def _encode(self, text):
        """Token ids of rendered text. Where the template's control tokens are marked, the same strings
        without a mark are client data and become ordinary tokens, as in Qwen4's own encoder."""
        plain = text.replace(TEMPLATE_MARK, "")
        marks = text.count(TEMPLATE_MARK)
        if not marks or marks == len(self._control_re.findall(plain)):
            return self.tok.encode(plain, add_special_tokens=False).ids
        ids = []
        normalizer = self.tok.normalizer
        for i, piece in enumerate(re.split(f"{TEMPLATE_MARK}({self._control_re.pattern})", text)):
            if i % 2:
                ids.append(self.tok.token_to_id(piece))
            else:  # the tokenizer's own steps after its search for added tokens
                if normalizer is not None:
                    piece = normalizer.normalize_str(piece)
                for word, _ in self.tok.pre_tokenizer.pre_tokenize_str(piece):
                    ids += [t.id for t in self.tok.model.tokenize(word)]
        return ids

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
                        new_parts.append({"type": "text", "text": self._mark_control(f"<|vision_start|>{tag}<|vision_end|>")})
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
            return self._encode(text), []
        pat = re.compile("|".join(re.escape(k) for k in sentinels))
        keys = []
        spans = []
        pos = 0
        for m in pat.finditer(text):
            if m.start() > pos:
                keys.extend(self._encode(text[pos:m.start()]))
            info = sentinels[m.group(0)]
            spans.append({"offset": len(keys), **info})
            keys.extend([(QWEN4_IMAGE_TOKEN_ID, info["hash"])] * info["n_vis"])
            pos = m.end()
        if pos < len(text):
            keys.extend(self._encode(text[pos:]))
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
        return prompt.replace(TEMPLATE_MARK, ""), keys, spans, msgs_sub, sentinels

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
            if prompt.endswith((THINK_OPEN_TAG, THINK_OPEN_TAG + "\n")):
                raise ValueError("Qwen4 template opens a thinking block with thinking disabled")
            return None
        opener = "<|im_start|>assistant\n" + THINK_OPEN_TAG
        if not prompt.endswith((opener, opener + "\n")):
            raise ValueError("reasoning_budget_tokens requires a Qwen4 assistant thinking prefix")
        encode = lambda text: self.tok.encode(text, add_special_tokens=False).ids
        open_ids, close_ids = encode(THINK_OPEN_TAG), encode(THINK_CLOSE_TAG)
        if (len(open_ids) != 1 or len(close_ids) != 1 or open_ids == close_ids
                or not all(0 <= tok < self.engine.vocab for tok in open_ids + close_ids)
                or close_ids[0] in self.eos
                or self.tok.decode(open_ids, skip_special_tokens=False) != THINK_OPEN_TAG
                or self.tok.decode(close_ids, skip_special_tokens=False) != THINK_CLOSE_TAG):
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
                        if not e.call(op="snapshot", slot=FG_SAVE_SLOT, kv=True).get("ok"):
                            self._drop_stale_bg_candidate("out of GPU memory")
                            break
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
                    elif not e.call(op="snapshot", slot=CAND_SLOT, kv=True).get("ok"):
                        e.ensure_active_live()
                        self._drop_stale_bg_candidate("out of GPU memory")
                    else:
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

        top_k = num("top_k", DEFAULT_SAMPLING["top_k"], int)
        if top_k < 0:
            raise ValueError("top_k must be >= 0")
        rep = num("repetition_penalty", 1.0)
        if not (rep > 0.0):
            raise ValueError("repetition_penalty must be > 0")
        s = {
            "temperature": num("temperature", DEFAULT_SAMPLING["temperature"]),
            "top_p": num("top_p", DEFAULT_SAMPLING["top_p"]),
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
                marker = ("<|message_user|><|content_text|>" if self.is_inkling else self._mark_control("<|im_start|>user\n")) + sentinel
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
            reasoning_budget=None, serial=None, preuser_split=None, *, stats_out=None,
            prompt_text=None, on_tag=None):
        """Yield (delta_text, finish) pieces; holds the engine lock throughout.

        reasoning_budget is None or (remaining_tokens, close_token_id); while it is
        active, consumed samples are charged and the close token is forced at zero.
        stats_out, when given, receives the completed run's counters once under the lock.
        prompt_text, when given, is the rendered prompt text published to GET /slots
        as the slot's prompt (llama.cpp detokenizes its prompt tokens instead).
        on_tag, when given, is called as on_tag(tag, position in the generated text) for each
        token that is one of OUTPUT_TAGS, just before the piece that ends with it is yielded."""
        if skip_special_tokens is None:
            skip_special_tokens = not (self.is_inkling or self.is_qwen4)
        # Without a limit in the request the reply may run to the end of the context, as with the OpenAI API
        # and llama-server: a fixed default cut long reasoning short, and agents then got no answer at all.
        max_tokens = int(body.get("max_completion_tokens") or body.get("max_tokens") or DEFAULT_MAX_TOKENS or self.engine.capacity)
        limitless = not (body.get("max_completion_tokens") or body.get("max_tokens") or DEFAULT_MAX_TOKENS)
        stops = body.get("stop") or []
        if isinstance(stops, str):
            stops = [stops]
        e = self.engine
        budget = None
        if reasoning_budget is not None and not ephemeral:
            left, close_id = reasoning_budget
            budget = {"active": True, "left": int(left)}

            def force_token():
                return close_id if budget["active"] and budget["left"] <= 0 else None
        with e.lock:
            t0 = time.time()
            limit = min(max_tokens, e.capacity - len(prompt_ids) - 1)
            self.task_seq += 1
            task_id = self.task_seq
            params = self.sampling(body)
            # Live counters for GET /slots, published for the whole run and
            # cleared on every exit path; the prefill progress callback keeps
            # them current while the engine feeds the prompt.
            live = {"prompt_tokens": len(prompt_ids), "prefilled": 0,
                    "cached_tokens": 0 if ephemeral else None, "decoded": 0,
                    "id_task": task_id, "params": params,
                    "prompt": prompt_text or "", "generated": "",
                    "limit": None if limitless else limit}

            def live_progress(info):
                live["prefilled"] = info["done"]
                live["cached_tokens"] = info["cached_tokens"]
                if on_progress is not None:
                    on_progress(info)

            self.live_stats = live
            try:
                if ephemeral:
                    fed = len(prompt_ids)
                    gen = e.run_ephemeral(prompt_ids, limit, params,
                                          allow_spec=not stops, progress_cb=live_progress, images=images)
                    t1 = None
                else:
                    fed = e.prepare(prompt_ids, split=split, sys_split=sys_split,
                                    query_split=query_split, preuser_split=preuser_split,
                                    progress_cb=live_progress, images=images,
                                    preempted=(lambda: e.fg_serial != serial) if serial is not None else None)
                    live["prefilled"] = fed
                    live["cached_tokens"] = max(0, len(prompt_ids) - fed)
                    t1 = time.time()
                    gen = e.generate(limit, params, allow_spec=not stops,
                                     reasoning_budget=force_token if budget is not None else None,
                                     budget_active=(lambda: budget["active"]) if budget is not None else None,
                                     budget_left=(lambda: budget["left"]) if budget is not None else None,
                                     grammar=self.tool_grammar(body, prompt_ids))
            except BaseException:
                self.live_stats = None
                raise
            out, text, finish = [], "", "length"
            # Incremental detokenization over a short window (prefix/read offsets).
            pre, rd = 0, 0
            clean = False  # False => the consumer vanished mid-decode (client gone)
            stop_word = False  # True => a full stop sequence ended the run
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
                    live["decoded"] = len(out)
                    tag = None
                    if on_tag is not None or (budget is not None and budget["active"]):
                        piece = self.tok.decode([tok], skip_special_tokens=skip_special_tokens)
                        tag = piece if piece in OUTPUT_TAGS else None
                    if budget is not None and budget["active"]:
                        if tag == THINK_CLOSE_TAG:
                            budget["active"] = False
                        else:
                            budget["left"] -= 1
                    prev = self.tok.decode(out[pre:rd], skip_special_tokens=skip_special_tokens)
                    cur = self.tok.decode(out[pre:], skip_special_tokens=skip_special_tokens)
                    delta = cur[len(prev):]
                    if tag is not None:
                        # Flush buffered bytes at the committed tag before decoding what follows it.
                        if not cur.startswith(prev) or not delta.endswith(tag):
                            delta = self.tok.decode(out[rd:-1], skip_special_tokens=skip_special_tokens) + tag
                        pre = rd = len(out)
                    else:
                        if not delta or cur.endswith("\ufffd"):
                            continue
                        pre, rd = rd, len(out)
                    full = text + delta
                    cut = min((full.find(s, max(0, len(text) - len(s))) for s in stops if s in full), default=-1)
                    if cut >= 0:
                        live["generated"] = full[:cut]
                        yield full[len(text):cut], None
                        text = full[:cut]
                        finish = "stop"
                        stop_word = True
                        clean = True
                        break
                    if tag is not None and on_tag is not None:
                        on_tag(tag, len(full) - len(tag))
                    live["generated"] = full
                    yield delta, None
                    text = full
                else:
                    clean = True
            finally:
                self.live_stats = None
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
            stats = {"prompt_tokens": eff_prompt_tokens,
                     "original_prompt_tokens": orig_prompt_tokens,
                     "effective_prompt_tokens": eff_prompt_tokens,
                     "cached_tokens": e.last_cached_tokens,
                     "prefilled": fed,
                     "cache": e.last_cache,
                     "completion_tokens": len(out), "prefill_s": t1 - t0,
                     "decode_s": decode_s,
                     "tok_s": len(out) / decode_s if len(out) else 0.0,
                     "spec_str": spec_str,
                     "draft_rounds": getattr(e, "last_draft_rounds", 0),
                     "spec_rounds": rounds, "spec_accepted": acc, "spec_drafted": dr,
                     "compaction": comp_meta,
                     # GET /slots task fields (llama.cpp's task/task_prev shape).
                     "id_task": task_id,
                     "params": params,
                     "prompt": prompt_text or "",
                     "generated": text,
                     "has_next_token": finish != "length" and not stop_word,
                     "has_new_line": "\n" in text,
                     "n_remain": -1 if limitless else limit - len(out)}
            if finish is not None:
                self.last_stats = stats
                if stats_out is not None:
                    stats_out.update(stats)
            yield "", finish

    def slots_payload(self):
        """Build the GET /slots response body: a one-element array.

        llama.cpp returns one slot object per parallel sampling slot; shifter
        runs a single sequence at a time, so there is exactly one. The idle
        fields are always present. The task fields follow llama.cpp's
        task/task_prev behavior: live while a run() is in flight
        (self.live_stats, published by every generation path:
        n_prompt_tokens_processed grows during prefill, next_token[0].n_decoded
        during decode) and describing the most recently completed request
        (self.last_stats) when idle. n_prompt_tokens_cache may be absent during
        the first moments of a prefill, until the engine reports the cache-hit
        count. is_processing is true while any run() is in flight: the
        foreground counter (bracketed by the chat and Responses endpoints) or
        live_stats (published by every generation path, including raw
        /v1/completions and ephemeral runs).

        prompt and generated carry the conversation text (the rendered prompt
        and the generated answer), as llama.cpp's detokenized prompt does, so
        /slots exposes request content and must be treated as sensitive.
        params is the request's sampling parameters. has_next_token is false
        when the run ended on the token limit or a full stop sequence;
        n_remain is -1 when the request has no token limit.
        The payload carries only fields llama.cpp defines
        for a slot -- no timings: llama.cpp reports throughput in the OAI
        responses' `timings` and via /metrics, not in /slots.
        """
        e = self.engine
        live = self.live_stats
        slot = {
            "id": 0,
            "n_ctx": e.capacity,
            "speculative": e.spec_k > 0,
            "is_processing": e.fg_waiting > 0 or live is not None,
        }
        if live is not None:
            slot.update({
                "id_task": live["id_task"],
                "n_prompt_tokens": live["prompt_tokens"],
                "n_prompt_tokens_processed": live["prefilled"],
                "params": live["params"],
                "next_token": [{
                    "has_next_token": True,
                    "has_new_line": "\n" in live["generated"],
                    "n_remain": -1 if live["limit"] is None else live["limit"] - live["decoded"],
                    "n_decoded": live["decoded"],
                }],
                "prompt": live["prompt"],
                "generated": live["generated"],
            })
            if live["cached_tokens"] is not None:
                slot["n_prompt_tokens_cache"] = live["cached_tokens"]
            return [slot]
        stats = self.last_stats
        if stats is not None:
            slot.update({
                "id_task": stats["id_task"],
                "n_prompt_tokens": stats["prompt_tokens"],
                "n_prompt_tokens_processed": stats["prefilled"],
                "n_prompt_tokens_cache": stats["cached_tokens"],
                "params": stats["params"],
                "next_token": [{
                    "has_next_token": stats["has_next_token"],
                    "has_new_line": stats["has_new_line"],
                    "n_remain": stats["n_remain"],
                    "n_decoded": stats["completion_tokens"],
                }],
                "prompt": stats["prompt"],
                "generated": stats["generated"],
            })
        return [slot]
