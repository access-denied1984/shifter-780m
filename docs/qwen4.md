# Qwen4-35B-A3B (`qwen4exp`) Technical Details

Model-specific architecture, vision pipeline, performance measurements, and tooling for **Qwen4-35B-A3B** on **AMD Radeon 780M (`gfx1103`, Zen 4 / Mesa RADV)**.

- **Shifter GGUF (target + MTP + tokenizer):** [`chrisjaustin/Qwen4-35B-A3B-SHI4-GGUF`](https://huggingface.co/chrisjaustin/Qwen4-35B-A3B-SHI4-GGUF) (`Qwen4-35B-A3B-SHI4.gguf`, `20.06 GiB`)
- **Native EXL3 Safetensors (direct load, zero conversion):** [`turboderp/Qwen4-35B-A3B-exl3`](https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3) (`4.17bpw_h5_ng8` ~`20.9 GiB` resident, and `3.17bpw_h4_ng8` ~`16.9 GiB` resident)
- **Companion SSD Engram + Vision Projector:** [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (`engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file`, `21.76 GB`, and `mmproj-F16.gguf`, `899 MB`)
- **Upstream Base Model:** [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- **Quick Start & API Docs:** [`../README.md`](../README.md) · [`../SERVING.md`](../SERVING.md) · [`../ARCHITECTURE.md`](../ARCHITECTURE.md)

---

## Architecture summary

- **Layers:** `40`-layer hybrid GDN-sigmoid + QSA Lightning Indexer block-sparse attention (`30` GDN + `10` QSA layers, giving `O(1)` top-512 sparse attention past `pos=2051`) + 4-stream Hyper-Connections.
- **Format & footprint:** `SHI4-G8` (`4.5 bpw`, `H512`) routed experts + `SQ6-G8A1S1` (`H512`) output head + `int8-channel` dense weights (`~22.86 GiB` Vulkan resident @ 65K MTP shortlist; `+ ~889 MB` VRAM when vision `mmproj-F16.gguf` is loaded).
- **External SSD Engram (PLE):** Layer-1 Per-Layer N-gram Embedding table (`160M` rows, `21.76 GB` in `Q8_0`; `Q5_1`, `IQ4_NL`, and `BF16` also supported) streamed asynchronously from NVMe SSD via a persistent 16-thread CPU/io pool overlapped with Layer-0 Vulkan work.
- **Built-in drafter:** `mtp.layers.0` QSA + Hyper-Connections (updated with the Dec 7 `Qwen/Qwen4-35B-A3B` MTP weights; `--spec-k 3 --mtp-vocab 65536` packed shortlist default in `serve.py`).
- **Thinking control:** Binary `enable_thinking` (`true`/`false`) or tiered `reasoning_effort` (`"off"`, `"low"`, `"high"`, `"xhigh"`).

---

## Measured performance (Radeon 780M, Ryzen 7 8745HS, DDR5-5600, RADV)

Measured with `Qwen4-35B-A3B-SHI4-SQ6Head.gguf` (`~22.86 GiB` resident with 65K MTP, patched with the Dec 7 MTP head) and SSD-backed `Qwen4-35B-A3B-engram-Q8_0.gguf_file`:

| Workload | Cold-engram (evicted NVMe) | Warm-engram | Notes |
|---|---:|---:|---|
| **Prefill, 1,000 tokens** | 600–651 tok/s (`1.54–1.67 s`) | **837 tok/s** (`1.19 s`) | Dense WMMA FA (`pos < 2051`) |
| **Prefill, 4,000 tokens** | **799–808 tok/s** (`4.95–5.01 s`) | **1,054 tok/s** (`3.80 s`) | Grouped masked WMMA QSA + fused H512 MoE quant + fused SwiGLU epilogue + fused HC inject |
| **Prefill, 8,000 tokens** | **807 tok/s** (`9.91 s`) | **1,040 tok/s** (`7.70 s`) | Linear scaling past `2K` via top-512 QSA |
| **Decode, 1.5K / 4K / 8K (1-tok)** | — | **22.1–22.5 tok/s** (`42.3–43.5 ms`) | `0.42–0.57 ms` wall-vs-GPU gap via Layer-0 PLE overlap |
| **Decode + lossless MTP (`K=3`), `1K` / `4K` (`ids`)** | — | **39.3 / 40.4 tok/s** (`2.65 / 2.95 tok/rnd`, `76.7% / 74.3%` accept) | `--mtp-vocab 65536`, `2.39 ms` GPU / `2.89 ms` wall (`79.7%` step-1, `52.4%` chain-2, `32.3%` chain-3) |
| **Decode + lossless MTP (`K=3`), `1.5K` (WikiText-2) / `8K` (`ids8000`)** | — | **31.7 / 33.4 tok/s** | `2.05 / 2.15 tok/rnd` (`51.6% / 61.8%` accept) |

**If prefill is well below these numbers,** compare wall time with GPU time: `build/engine --prefill --timing` prints both. Wall time far above the GPU `total` means the engram reads are the bottleneck, not the GPU. Prefill reads on the order of 100k random 136-byte rows at 8K, so the filesystem under the engram matters:

- **ZFS:** keep the engram on its own dataset with `recordsize=4K` and compression off; `primarycache=metadata` keeps the 21.8 GB file out of ARC at no cost on NVMe (cold 8K prefill 916 tok/s, the same as warm; 16K gave 894). With `recordsize=1M`, every row read costs about 170 µs even from ARC; on a 780M box that cut 8K prefill from ~810 to ~300 tok/s ([#2](https://github.com/busterwood/shifter-780m/issues/2)). On OpenZFS 2.2+, `cp` block-clones the file and keeps the old record size: copy it with `dd` or another tool that rewrites the data.
- Compressed filesystems and network storage may have the same problem (not measured): a plain local NVMe filesystem is the safe choice.

---

## Kernel and architectural breakdown

- **0 register spills across all 118 RADV pipelines:**
  - **1-token decode (`42.5 ms` GPU vs Qwen3.6 `36.4–37.4 ms`):** `95%` of the GPU delta (`+5.20 ms`) comes directly from Qwen4's **4-stream Hyper-Connections** (`338.4 MB` of active INT8 HC weights per token across 40 layers, `4.34 ms` DRAM floor at `78 GB/s`). QSA sparse attention (`0.85–0.92 ms`) is already faster than Qwen3.6 dense GQA (`1.45 ms`) at `4K`, and Layer-0 async Vulkan submit overlap + a persistent 16-thread PLE pool hides the SSD n-gram lookup (`0.42–0.57 ms` wall-vs-GPU gap vs Qwen3.6's `0.95 ms`).
  - **4K & 8K prefill (`3.93 s` / `1,017 tok/s` wall @ 4K, `3,898 ms` GPU; `7.79 s` / `1,026 tok/s` wall @ 8K, `7,744 ms` GPU):** Driven by the 4-stream HC residual/mix traffic (`hc.attn 472 ms`, `hc.ffn 873 ms`, `combine 536 ms` @ 8K), with every major memory-bound stage (`combine`, `moe.quant1`, `moe.quant2`, `gdn.conv`) pinned at `93–98%` of DDR5-5600 DRAM peak. Key kernel wins:
    - **FA3/FA4-inspired Attention & QSA:** Bank-conflict-free in-register `V` transpose + `ColumnMajor` `Ps` eliminating all `1,088` `ds_load_u16_d16*` in `attn_fa` / `qwen4_qsa_fa`, branchless `V`/`next-K` prefetch overlapped with WMMAs, FA4 LPT causal scheduling + future-pool skipping in `qwen4_qsa_score_wmma`, and parallel 256-bin subgroup-scan + 4-register-cached `qwen4_qsa_topk` (`3.6×` faster, `79.9 → 22.2 ms`), cutting 8K `attn.core` by **`-37%`** (`956 → 598 ms`) and dense `bench_fa` by **`1.41×`** (`87.6–88.3 → 62.2 ms`, `8.84 TFLOPS` useful).
    - **GDN Chunkwise Recurrence (`gdn_rec_b.comp`):** Eliminated all `448` `ds_load_u16_d16*`, register-direct `S -> Sh` FP16 transpose via `subgroupShuffleXor(16)` (saving 4 barriers & 32K LDS ops/chunk), warp-specialized `K_d^T` decay/transpose, and block-parallel FP32 `(I + L)^{-1}` + 16-wave WMMA `Delta = A @ R` replacing the 4-wave serial 32-step forward substitution (`gdn.rec` `444 → 403 ms` @ 8K, `-9.2%`).
    - **Token-Major Fused H512 + 8-Expert Quantization (`quant_moe_h512.comp`):** Reads FP16 `cur[t]` once per token, rotates once in full FP32 registers, and quantizes all 8 selected experts directly into `rece[pos[t*8 + j]]`, eliminating `h512_rot_hh` and `7×` redundant `xrot` DRAM reads (`moe.quant1` **`2.09×` faster**, `220.7 → 105.6 ms` @ 8K; `router` `-48%` total from `194 → 100.9 ms` alongside branchless `gemm_bf16`).
    - **Faster SHI4 SWAR Decode (`gemm_sq128.comp` & `gemm.comp`):** Tighter clamp detection (`f8 = (u & ~t) & 0x08080808u`), single `v_bfi_b32`, `bitfieldExtract` sign-masking, hoisted weight/correction row bases, and uniform `nt <= 64` `A8` skip cut `VALU` ops `-11%` (`moe.gateup` `1,449 → 1,339 ms`, `moe.down` `885 → 842 ms` @ 8K; `bench_moe_vk` `gate/up` `+13%` to `4.36 TOPS`, exact).
    - **Fused HC Inject in `qwen4_hc_combine.comp` + FP16 Handoffs:** Computes the 4-row `hc_inject` dot product directly from register-resident quantized `q` and outliers inside `q4_hc_combine` (L2-resident `32 KB` weights, ping-ponged `hc_inj`/`hc_inj2`), eliminating `78/80` `q4_hc_inject` dispatches and `~5.2 GB` of redundant `recs` DRAM reads at 8K (`hc.down` `-52 ms` @ 8K with `0.0 ms` overhead on `combine`), alongside end-to-end FP16 `cur` handoffs.
    - **Column-Permutation SwiGLU Epilogue Fusion (`permute_gu.comp`):** Interleaves `SHI4` routed `moe.experts.0.gate` rows in 16-row blocks in-place on GPU arenas (`0.337–0.344 s` at load, zero extra VRAM, preserves `pread()`), cutting `moe.quant2` by **`-27.5%`** (`56.1 → 40.7 ms` @ 4K). `ENGINE_NO_FUSE_SWIGLU=1` disables.
- **MTP & verification:** Packed `SQ6` 65K shortlist drafts in **`2.80 ms` wall** (`6.67 ms` full vocab) with overlapped PLE prefetch during drafting; `T=2..5` grouped-union WMMA QSA verify runs in **`53.9–68.5 ms`** (`100%` `argmax` match, `2.7–3.6 ms` rollback).

---

### Optional long-context QSA selection

Set `QWEN4_QSA_WINDOW=1` before starting the engine to try the windowed top-512
selector. It uses a 1,024-thread workgroup and only runs when the largest row
in the batch has 2,049–65,536 pools and the score stride is a multiple of four.
Other shapes and the default configuration keep the existing selector.

The first pass bins common score exponents. A cutoff in a clipped edge bin
triggers full-width radix refinement. Output preserves the order used by sparse
attention, with higher scores first in pool order followed by the earliest ties.
The flag changes selection only. Scoring and attention kernels stay the same.

To compare both shaders with a CPU reference without loading weights, run the
following from the repository root on a Wave32 device.

```sh
make build/vk.o build/spv/.stamp
c++ -std=c++20 -O2 -Isrc tests/qwen4_qsa_window.cpp build/vk.o -lvulkan -o build/qsa_check
build/qsa_check build/spv --bench
```

Omit `--bench` to check correctness only. The reported medians cover selector
dispatches including submission and synchronization. End-to-end generation
also depends on score computation, attention and the rest of the model.

## Native EXL3 (`mul1` trellis) support

`shifter-780m` loads [`turboderp/Qwen4-35B-A3B-exl3`](https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3) safetensors directories directly (`src/exl3_loader.cpp` + `src/shaders/exl3_*.comp`) in pure Vulkan with **zero conversion step** and **0 VGPR/SGPR spills across all EXL3 pipelines**.

### Measured performance: EXL3 `4.17bpw` vs `SHI4` (Radeon 780M, quiet machine)

`4.17bpw_h5_ng8` keeps MoE experts at native `4 bpw` EXL3, `lm_head` at native `5 bpw` EXL3, and decodes the `8 bpw` dense/GDN/QSA/HC layers to `int8-channel` at load (~`6.1 s` CPU decode, `~20.87 GiB` resident with 65K MTP shortlist — `~1.5–2.1 GiB` smaller than `SHI4`):

| Workload | EXL3 `4.17bpw` | `SHI4` GGUF | Notes |
|---|---:|---:|---|
| **Prefill, 1K / 4K / 8K (warm)** | **785 / 1,005–1,036 / 995 tok/s** | 801–818 / 1,017–1,018 / 1,007–1,026 tok/s | `TM=128` fused INT8 WMMA `exl3_gemm.comp` + `posix_fadvise` page-cache release |
| **Decode, 1K / 4K / 8K (1-tok)** | **24.2 / 25.0 / 24.1 tok/s** *(**29.5 tok/s** w/ `ENGINE_DENSE_SQ=4`)* | 22.3 / 22.2 / 21.8 tok/s | EXL3 GEMVs at `89–95%` DDR5 peak + 8-load `gemv_i8` ILP (#12) & LDS BF16 router (#22) |
| **Decode + lossless MTP (`K=3`), 1K (`ids1000`)** | **43.6 tok/s** (`2.89 tok/rnd`, `79.0%` accept) | 39.3 tok/s (`2.65 tok/rnd`) | `2.00 ms` GPU / `2.19 ms` wall via `SQ4` 65K shortlist (`68 MiB`) |
| **Decode + lossless MTP (`K=3`), 4K (`ids4000`)** | **47.1 tok/s** (`3.34 tok/rnd`, `80.9%` accept) | 40.4 tok/s (`2.95 tok/rnd`) | Dec 7 MTP: `chain2=63.5%`, `chain3=48.4%`, `avg_toks=2.92`; `T=4` verify `61.9 ms` |
| **Decode + lossless MTP (`K=3`), 1.5K (WikiText-2) / 8K (`ids8000`)** | **32.7 / 31.6 tok/s** (`1.98 / 1.92 tok/rnd`) | 31.7 / 33.4 tok/s | `53.4% / 51.7%` accept on EXL3; `51.6% / 61.8%` on SHI4 |
| **WikiText-2 PPL (40 chunks, ctx 512)** | **6.4518** | 6.4113 | `+0.6%` PPL delta; `100%` `argmax=OK` on `--check-verify` (`T=2..5`) & `--check-decode` |

*`3.17bpw_h4_ng8` (`3 bpw` experts, `4 bpw` head, `~16.97 GiB` resident with MTP) is also supported out of the box (`948–996 tok/s` prefill @ 4K–8K, `23.8–24.0 tok/s` 1-tok decode, **43.5 tok/s** MTP `K=3` @ 4K with `3.10 tok/rnd` / `75.7%` accept / `3.22` `avg_toks`, `100%` `argmax=OK` verify).*

**Server startup (cold, NVMe):** `3.17bpw_h4_ng8` reaches serving in ~`42 s`, `SHI4` in ~`41 s`, and `4.17bpw_h5_ng8` in ~`20 s` (weight upload `1.8 GiB/s`; the other two were measured before the parallel reads). The weight upload is batched (one submit per `64 MiB` staging fill) and sourced via `pread()` rather than mmap page faults (contributed by `@crisco-13` in #31), with 8 threads for EXL3 shards; per-phase load timings are logged to `server.log`.

**Opt-in memory & speed tuning (contributed by `@MikManenti`):**
- `ENGINE_KV_Q8=1` (#19): Q8 KV cache (`272 B` vs `512 B` per head/pos, `-47%` main KV memory; `2,750 MiB` vs `4,625 MiB` virtual at 200K capacity including unchanged QSA buffers, `100%` `argmax=OK` verify).
- `ENGINE_KV_Q4=1`: Q4 KV cache for Qwen4 (`144 B` vs `512 B` per head/pos, `-72%` main KV memory; `1,750 MiB` vs `4,625 MiB` virtual at 200K capacity including unchanged QSA buffers). Each row contains 128 bytes of packed signed 4-bit codes plus 8 FP16 block maxima (one per 32 values); `build/bench_kvq4 build/spv` checks the writer and decode reader.
  Both quantized formats require cooperativeMatrix (RDNA3); otherwise the engine falls back to FP16. If both `ENGINE_KV_Q8=1` and `ENGINE_KV_Q4=1` are set, Q8 takes precedence and a warning is printed.
- `ENGINE_DENSE_SQ=4` (or `5`, #13): Quantizes dense projections + shared experts for decode, freeing `~3 GB` on EXL3 and lifting 4K 1-tok decode on `4.17bpw` from **25.0 → 29.5 tok/s** (`+20%`) and `T=4` verify from `61.1 → 54.4 ms` (prefill stays at **1,057 tok/s**).
  - **Tool-calling caveat (#42):** `ENGINE_DENSE_SQ` is applied by the EXL3 loader and by the llama.cpp GGUF loader ([`docs/gguf.md`](gguf.md)); it is a silent no-op for SHI4 checkpoints. With Unsloth `UD-IQ2_S` GGUF and `ENGINE_DENSE_SQ=4` the #42 request kept its tool call in 120/120 replies (t=0.2/0.6, English and Italian). On some checkpoints the dense requantization shifts the sampled distribution enough to change tool-call behavior at temperature > 0 (e.g. a no-argument tool call skipped in favour of a direct answer on EXL3 `4.17bpw`), while greedy output and perplexity look unchanged; the effect also depends on the sampling/reasoning settings. **`ENGINE_DENSE_SQ=5` is the safer choice for tool-calling agents than `4`** (the issue prompt went from 11/30, 0/30 and 5/30 on SQ4 to 30/30, 30/30 and 27/30 on SQ5 across three independent tests), **but it is a mitigation, not a guarantee**: another borderline no-arg tool still failed at every precision (SQ5 0/30 vs no flag 20/30), and one explicit line in the tool description or system prompt brought it back to 30/30. Test on your checkpoint and tool schemas (try `5`), make tool descriptions explicit about when a call is required, or leave the flag off if calls are missed.
- `ENGINE_MTP_VOCAB_FILE=<path>` (#26): Custom language-ranked MTP draft shortlist (see [`docs/mtp-vocab.md`](mtp-vocab.md) and `tools/build_mtp_vocab.py`).
- `ENGINE_PROMPT_LOOKUP=3` with `ENGINE_PROMPT_LOOKUP_MIN=2`: Prompt-lookup (n-gram) drafting next to MTP. When the last 3 (down to 2) tokens occurred earlier in the conversation (prompt or reply), the tokens that followed there are proposed as the draft (up to `max_verify-1`) and verified like MTP drafts; with no match MTP drafts as before. Off by default (`0`). Repeating code edit on 780M, `4.17bpw`, `ENGINE_DENSE_SQ=5`, `ENGINE_KV_Q8=1`, K=3, greedy: **50.7 → 58.3 tok/s** (`+15%`, `3.90 → 4.42` tokens/round); prose unchanged; tool-call checks identical (30/30).

### EXL3 Vulkan kernel highlights

- **Direct safetensors loader (`src/exl3_loader.cpp`):** Reads `model.safetensors.index.json` + `.safetensors` shards directly via `mmap`, auto-discovers standalone `mtp*.safetensors` shards (`mtp4.safetensors` / `mtp3.safetensors`) even when not listed in `model.safetensors.index.json`, decodes dense/attention/HC weights in parallel across 16 CPU threads, runs 16-thread CPU `embed_exl3` during prefill, and calls `posix_fadvise(POSIX_FADV_DONTNEED)` after Vulkan upload (preserving `embed_tokens`) so the 20 GB load does not evict the SSD engram from OS page cache.
- **Fused gate+up activation quantizer (`exl3_quant_gu.comp`):** 128-thread (4 waves/WG, `64 VGPRs` / max `16 waves/SIMD`) token-major (`TOKEN_MAJOR=1`) prefill quantizer that reads FP16 `x[t]` once per token across all 8 experts and writes coalesced gate/up `H128` records (`TOKEN_MAJOR=0` for decode/verify/MTP).
- **Fused INT8 WMMA prefill (`exl3_gemm.comp`):** Decodes 3/4-bit `mul1` trellis tiles on the fly via `(dotPacked4x8EXT(mul1_hash(w), 0x01010101u) + 3u) >> 2u` directly into WMMA shared memory (`TM=64` @ `64 VGPRs`, `TM=128` @ `112 VGPRs` for `Tn >= 512`) with fused right-`H128 * svh` epilogue.
- **Hybrid 1-tok & batched verify GEMVs (`exl3_gemv.comp`, `exl3_gemv_b.comp`):**
  - 1-token decode and MoE verify use exact 10-bit `mul1_hash` with a uniform `nTok == 1` fast path (~88% of active MoE experts in `T=4` verify) at `64 VGPRs / 16 waves/SIMD`. MoE decode/verify defaults to 1-pass INT8 activations matching prefill (set `EXL3_MOE_RES=1` for 2-pass ~16-bit residual activations on MoE); `lm_head` always uses full 2-pass residual precision.
  - Multi-token `lm_head` verify (`T=2..5`) packs 4 decoded EXL3 weights into one INT8 word (`decode_mul1_i8_quad`, `4×` fewer `dp4a`s, zero `splat_u8`) and splits output columns across waves with exact compile-time `T` pipelines, cutting `lm_head` `T=4` verify from `240 → 96 VGPRs` and `11.73 ms → 5.5–6.1 ms`.
- **Compact `SQ4` 65K MTP shortlist:** `decode_exl3_head_shortlist` packs the 65,536-row MTP draft head into `SQ4-G8A1S1` (`68 MiB` VRAM, down from `128 MiB` INT8), cutting draft latency from `2.79 → 1.97 ms/draft` GPU while preserving lossless main-model verification.

---

## Vision encoder and 3D interleaved MRoPE

Qwen4 multimodal image input runs natively on Vulkan alongside text without re-quantizing the text checkpoint:

- **Vision encoder (`src/vision.cpp` + `src/shaders/vit_*.comp`):** Loads `mmproj-F16.gguf` (`~888.9 MB` VRAM) and executes `Conv3D(kt=2)` dual-patch projection, bilinear `align_corners=true` `48×48` position-embedding resize, the 27-layer F16 ViT (`1152`-dim, `16` heads, `4304` SwiGLU/GELU MLP zero-padded to `4320`, 4-wave `64×64` transposed WMMA FlashAttention in `vit_attn.comp` with LDS-staged `Q`, in-register `V` transpose, and `32 KB` LDS / 2 WGs per CU, plus 256-thread `128×128` `SW=4` branchless WMMA `vit_gemm_f16.comp` at `18.4 KB` LDS / 3 WGs per CU), `v.post_ln`, and 2×2 `qwen3vl_merger` (`2048` output dim).
- **Vision accuracy & speed (`--probe-vision`):** A `128×96` probe image encodes to `12 × 2048` embeddings in **`33.64 ms`** (`cos = 0.99999329` vs FP64 oracle). With WMMA `vit_attn.comp` + `128×128` `vit_gemm_f16.comp` (with fused `vit_gelu_tanh` epilogue, bit-exact `maxAbs = 0.0` vs separate pass), full 27-layer encoding runs **`512×512`** (`1,024` patches) in **`242.0 ms`** (down from `256.4 ms` pre-fusion and `1,176 ms` pre-WMMA, **`-5.6%`** from fusion), **`768×768`** (`2,304` patches) in **`~650–824 ms`** (previously hit >10 s GPU TDR timeout), and **`1024×1024`** (`4,096` patches) in **`1,290.3 ms`** (down from `1,363.6 ms` pre-fusion, **`-5.4%`**).
- **3D interleaved MRoPE & splicing:** Layer-0 residual splices ViT outputs directly over `<|image_pad|>` (`248056`) positions (while keeping `248056` as the PLE n-gram token ID). `attn_prep.comp`, `qwen4_qsa_prep.comp`, and `qwen4_qsa_pool.comp` apply 3D interleaved MRoPE (`sections=[11, 11, 10]`, `freq_base=1e7`) and propagate `ropeDelta_` across decode, speculative verification, MTP drafting, and snapshots.
- **Server caching (`serve.py`):** Resizes images with `smart_resize` (`32×32` patch-merge grid, capped at `--image-max-tokens 4096`), caches decoded inputs in an in-memory 32-entry LRU cache, and keys live/snapshot KV prefixes by `(248056, sha256)` so distinct same-size images never collide.

---

## Comparing Qwen4 kernels

Batched INT8 projections already issue up to four independent weight loads per
lane. The hyper-connection (HC) down projection during verification and GDN recurrence
also use split kernels by default. These paths apply to native EXL3 as well
as GGUF models when using the corresponding projections.

- `ENGINE_GDN_SPL` sets workgroups per GDN head for decode, verification and
  state replay. The default is `4`. Valid values are `1`, `2`, `4`, `8` and
  `16`, the divisors of the 16 Wave32 subgroups covering each head.
  A value of `1` still uses a separate normalization and gating dispatch
  when producing output.
- To compare against the original kernels, set `ENGINE_NO_GDN_SPLIT=1` or
  `ENGINE_NO_HC_SPLIT=1` separately. Unset the variable to restore its
  default. Both switches test for presence, so even `0` disables the split.

## Direct CLI and tools

```sh
# Shifter SHI4 GGUF
build/engine \
  --model models/qwen4/Qwen4-35B-A3B-SHI4.gguf \
  --engram models/qwen4/Qwen4-35B-A3B-engram-Q8_0.gguf_file \
  --mmproj models/qwen4/mmproj-F16.gguf \
  --ids 760,6511,314,9338,369 --spec-k 3 --mtp-vocab 65536 --gen 64

# Native EXL3 safetensors directory (auto-finds companion engram in ../qwen4/)
build/engine \
  --model models/qwen4-exl3-4.17bpw \
  --ids 760,6511,314,9338,369 --spec-k 3 --mtp-vocab 65536 --gen 64
```

Conversion & oracle tooling: `tools/qwen4_ref.py`, `tools/convert_qwen4_shi4.cpp`, `tools/pack_qwen4_shi4.py`, `tools/patch_qwen4_sq6_head.py`, `tools/patch_qwen4_mtp.py`.
