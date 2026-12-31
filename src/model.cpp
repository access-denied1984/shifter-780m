#include "model.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>

namespace eng {

namespace {
// Push-constant blocks; field order and types mirror the shaders (scalar layout).
struct QuantPush { uint64_t x, signs, scaleIn, sel, scaleMap, tok, out; uint32_t K, xStride, rowBase, rowStride, outStride; float beta, lb; };
struct GemvI8Push { uint64_t w, a8, scaleOut, out, sel; uint32_t K, rows, a8Stride, outStride; };
struct GemvSqPush { uint64_t w, a8, scaleOut, out, sel; uint32_t K, rowsPerExpert, a8Stride, outStride; };
struct GemvShi4Push { uint64_t w, corr, a8, scaleOut, out, sel; uint32_t K, rowsPerExpert, a8Stride, outStride; };
struct NormPush { uint64_t x, w, y, gate; uint32_t n, offset; float eps; };
struct Bf16Push { uint64_t w, x, y; uint32_t K, rows; };
struct ConvPush { uint64_t x, w, ring, y; uint32_t C, qkHeads, dk; float eps; };
struct RecPush { uint64_t qkv, ab, alog, dtb, state, out, normW, gate; uint32_t qkHeads, vHeads; float eps; };
struct PrepPush { uint64_t x, qnorm, knorm, q, kcache, vcache, qh; uint32_t nh, nkv, pos0, capacity, rot, xStride; float eps, theta; uint64_t ropePosBuf = 0; int32_t ropeOffset = 0; uint32_t ropeBufBase = 0; };
struct AttnPush { uint64_t q, kcache, vcache, part; uint32_t nh, nkv, n, capacity, chunks; };
struct MergePush { uint64_t part, gate, out; uint32_t chunks, n0, gateStride, nh, chunkSize; };
struct TopkPush { uint64_t logits, sel, wts; uint32_t E, K; };
struct SwigluPush { uint64_t gu, act; uint32_t F; };
struct CombinePush { uint64_t x, y, wts; uint32_t n, K; };
struct CombineNormPush { uint64_t x, add, w, y; uint32_t n, offset; float eps; };
struct CombineMoeNormPush { uint64_t x, yd, ys, wts, pos, normW, yn; uint32_t n, K; float eps; };
struct GemmPush { uint64_t w, a8, scaleOut, y, cnt, off, corr, tiles; uint32_t K, rows, rowsPerExpert, rowBase, T, ldy, yCol, wuStride, wuRow0; };
struct H512Push { uint64_t x, signs, y; uint32_t K; };
struct GroupPush { uint64_t sel, cnt, off, tok, exp, pos, ind, tiles; uint32_t T, K, E, gxGu, gxDn, tm; };
struct CombineMoePush { uint64_t x, yd, ys, wts, pos; uint32_t n, K; };
struct ConvBPush { uint64_t x, w, ring, y, ringOut; uint32_t C, qkHeads, dk, T, xStride; float eps; };
struct RecBPush { uint64_t qkv, ab, alog, dtb, state, out, normW, gate; uint32_t qkHeads, vHeads, T, C; float eps; };
struct MtpPrepPush { uint64_t emb, hid, embW, hidW, out; uint32_t H, swapOrder; float eps; };
struct MtpArgmaxP1Push { uint64_t logits, wgVal, wgSum, wgIdx; uint32_t N, stride; };
struct MtpArgmaxP2Push { uint64_t wgVal, wgSum, wgIdx, outPair; uint32_t numWg; };
struct GemvI8BPush { uint64_t w, a8, scaleOut, out; uint32_t K, rows, a8Stride, outStride; };
struct GemvSqBPush { uint64_t w, a8, scaleOut, out, actExp, cntBuf, offBuf; uint32_t K, rowsPerExpert, a8Stride, outStride, T; };
struct RecSPush { uint64_t qkv, ab, alog, dtb, stateIn, stateOut, out, normW, gate; uint32_t qkHeads, vHeads, T, C, gateStride; float eps; };
struct GroupSmallPush { uint64_t sel, cnt, off, tok, exp, pos, actExp, ind; uint32_t T, K, E, gxGu, gxDn; };

constexpr uint32_t A8Stride = 4608; // 512-byte header + up to 4096 codes
constexpr uint32_t A8Slots = 16;
constexpr uint32_t AttnChunk = 128; // positions per attn_dec workgroup (its CHUNK)

std::string L(uint32_t i) { return "text/layers/" + std::to_string(i) + "/"; }
std::string T(uint32_t i) { return "text.layers." + std::to_string(i) + "."; }
} // namespace

Model::Model(const std::filesystem::path &gguf, const std::filesystem::path &spv, Options o)
    : ck_(gguf), modelPath_(gguf), opt_(o), gpu_(o.verbose, o.device) {
  if (opt_.chunk > opt_.capacity)
    opt_.chunk = opt_.capacity;
  // Standalone MTP override file (e.g. mtp4.safetensors): load/replace the MTP
  // weights before anything reads ck_.has_mtp() / uploads weights.
  if (!opt_.mtpFile.empty())
    ck_.load_mtp_file(opt_.mtpFile);
  // Routed experts from a llama.cpp GGUF (prototype): ENGINE_GGUF_EXPERTS=/path/model-00001-of-0000N.gguf
  if (const char *gx = std::getenv("ENGINE_GGUF_EXPERTS"); gx && *gx && !ck_.gguf_only())
    ck_.load_gguf_experts(gx);
  const auto &c = ck_.config();
  isInkling_ = (c.modelType == "inkling2_loop_text");
  isQwen4_ = (c.modelType == "qwen4_moe_text");
  if (isInkling_) {
    if (opt_.draft.empty() && (opt_.mtp || opt_.specK > 0)) {
      auto cand = gguf.parent_path() / "Inkling-2-Mini-DSpark.gguf";
      if (std::filesystem::exists(cand)) opt_.draft = cand;
    }
    inkling_init(spv);
    return;
  }
  if (isQwen4_) {
    qwen4_init(spv);
    return;
  }
  auto mk = [&](const char *name, uint32_t push, std::vector<uint32_t> spec = {}) {
    return gpu_.pipeline(spv / (std::string(name) + ".spv"), push, std::move(spec));
  };
  // Pipelines built from cooperative-matrix/WMMA shaders (RDNA3 only).
  const bool hasCoop = gpu_.info().cooperativeMatrix;
  for (uint32_t k : {512u, 1024u, 2048u, 4096u}) {
    pipe_["quant_" + std::to_string(k)] = mk("quant", sizeof(QuantPush), {k / 16, 0u, 0u});
    pipe_["quant_h_" + std::to_string(k)] = mk("quant", sizeof(QuantPush), {k / 16, 0u, 1u});
  }
  pipe_["quant_swiglu_512"] = mk("quant", sizeof(QuantPush), {512u / 16, 1u, 0u});
  pipe_["quant_swiglu_h_512"] = mk("quant", sizeof(QuantPush), {512u / 16, 1u, 1u});
  pipe_["quant_swiglu_p_512"] = mk("quant", sizeof(QuantPush), {512u / 16, 1u, 0u, 512u, 1u, 1u});
  pipe_["h512_rot"] = mk("h512_rot", sizeof(H512Push), {c.hidden / 16, 0u});
  pipe_["h512_rot_h"] = mk("h512_rot", sizeof(H512Push), {c.hidden / 16, 1u});
  pipe_["gemv_i8"] = mk("gemv_i8", sizeof(GemvI8Push));
  for (uint32_t bits : {4u, 5u, 6u})
    for (uint32_t lanes : {16u, 32u})
      pipe_["sq" + std::to_string(bits) + "_" + std::to_string(lanes)] =
          mk("gemv_sq", sizeof(GemvSqPush), {bits, lanes, 0u});
  pipe_["sq6_32_idx"] = mk("gemv_sq", sizeof(GemvSqPush), {6u, 32u, 1u});
  pipe_["mtp_prep"] = mk("mtp_prep", sizeof(MtpPrepPush));
  pipe_["mtp_argmax_p1"] = mk("mtp_argmax_p1", sizeof(MtpArgmaxP1Push));
  pipe_["mtp_argmax_p2"] = mk("mtp_argmax_p2", sizeof(MtpArgmaxP2Push));
  for (uint32_t bt = 2; bt <= 5; ++bt) {
    pipe_["gemv_i8_b" + std::to_string(bt)] = mk("gemv_i8_b", sizeof(GemvI8BPush), {bt});
    if (hasCoop)
      pipe_["attn_dec_b" + std::to_string(bt)] = mk("attn_dec_b", sizeof(AttnPush), {bt});
  }
  for (uint32_t bits : {4u, 5u, 6u})
    for (uint32_t lanes : {16u, 32u})
      pipe_["sqb" + std::to_string(bits) + "_" + std::to_string(lanes)] =
          mk("gemv_sq_b", sizeof(GemvSqBPush), {bits, lanes, MaxVerify});
  pipe_["gdn_rec_s"] = mk("gdn_rec_s", sizeof(RecSPush));
  pipe_["group_small"] = mk("group_small", sizeof(GroupSmallPush));
  for (uint32_t lanes : {16u, 32u})
    pipe_["shi4_" + std::to_string(lanes)] = mk("gemv_shi4", sizeof(GemvShi4Push), {lanes});
  pipe_["rmsnorm"] = mk("rmsnorm", sizeof(NormPush));
  pipe_["gemv_bf16"] = mk("gemv_bf16", sizeof(Bf16Push));
  pipe_["gdn_conv"] = mk("gdn_conv", sizeof(ConvPush));
  pipe_["gdn_rec"] = mk("gdn_rec", sizeof(RecPush));
  pipe_["attn_prep"] = mk("attn_prep", sizeof(PrepPush));
  pipe_["attn"] = mk("attn", sizeof(AttnPush));
  pipe_["attn_dec"] = mk("attn_dec", sizeof(AttnPush));
  pipe_["attn_merge"] = mk("attn_merge", sizeof(MergePush));
  pipe_["topk"] = mk("topk", sizeof(TopkPush));
  pipe_["swiglu"] = mk("swiglu", sizeof(SwigluPush));
  pipe_["combine"] = mk("combine", sizeof(CombinePush));
  pipe_["combine_norm"] = mk("combine_norm", sizeof(CombineNormPush), {0u});
  pipe_["combine_norm_h"] = mk("combine_norm", sizeof(CombineNormPush), {1u});
  pipe_["combine_moe_norm"] = mk("combine_moe_norm", sizeof(CombineMoeNormPush), {0u});
  pipe_["combine_moe_norm_h"] = mk("combine_moe_norm", sizeof(CombineMoeNormPush), {1u});
  if (hasCoop) {
    for (uint32_t codec : {4u, 5u, 6u, 8u, 14u})
      for (uint32_t rps : {16u, 32u})
        pipe_["gemm" + std::to_string(codec) + "_" + std::to_string(rps)] =
            mk("gemm", sizeof(GemmPush), {codec, rps, 0u});
    for (uint32_t codec : {4u, 5u, 6u, 14u}) {
      pipe_["gemm" + std::to_string(codec) + "_32_h"] = mk("gemm", sizeof(GemmPush), {codec, 32u, 1u});
      pipe_["gemm" + std::to_string(codec) + "_32_hs"] = mk("gemm", sizeof(GemmPush), {codec, 32u, 1u, 4608u, 1u});
      pipe_["gemm128_" + std::to_string(codec)] = mk("gemm_sq128", sizeof(GemmPush), {codec, 0u});
      pipe_["gemm128_h_" + std::to_string(codec)] = mk("gemm_sq128", sizeof(GemmPush), {codec, 1u});
      pipe_["gemm128_hs_" + std::to_string(codec)] = mk("gemm_sq128", sizeof(GemmPush), {codec, 1u, 1u});
    }
    pipe_["gemm8_32_h"] = mk("gemm", sizeof(GemmPush), {8u, 32u, 1u});
    pipe_["gemm_i8_128"] = mk("gemm_i8", sizeof(GemmPush), {2u, 0u});
    pipe_["gemm_i8_128_h"] = mk("gemm_i8", sizeof(GemmPush), {2u, 1u});
  }
  pipe_["group"] = mk("group", sizeof(GroupPush));
  pipe_["combine_moe"] = mk("combine_moe", sizeof(CombineMoePush));
  pipe_["gdn_conv_b"] = mk("gdn_conv_b", sizeof(ConvBPush), {0u, 0u});
  pipe_["gdn_conv_b_h"] = mk("gdn_conv_b", sizeof(ConvBPush), {1u, 1u});
  if (hasCoop) {
    pipe_["gdn_rec_b"] = mk("gdn_rec_b", sizeof(RecBPush), {1u, 1u, 1u});
    pipe_["attn_fa"] = mk("attn_fa", 80, {0u, 0u});
    pipe_["attn_fa_h"] = mk("attn_fa", 80, {1u, 0u});
    pipe_["attn_fa_s"] = mk("attn_fa", 80, {1u, 1u});
  }
  pipe_["attn_fa_merge_h"] = mk("attn_fa_merge", 40, {1u});
  if (hasCoop)
    pipe_["gemm_bf16"] = mk("gemm_bf16", 40);
  pipe_["logprob"] = mk("logprob", 32);
  pipe_["act_a4"] = mk("act_a4", 104); // 100-byte block, C++ struct padded to 104
  pipe_["prep_qs"] = mk("prep_qs", 32);
  if (hasCoop)
    pipe_["gemm_a4"] = mk("gemm_a4", 128);
  pipe_["outlier_union"] = mk("outlier_union", 24);
  pipe_["outlier_gather"] = mk("outlier_gather", 40);
  pipe_["permute_gu"] = mk("permute_gu", 24);

  if (c.linKeyDim != 128 || c.linValueDim != 128 || c.headDim != 256 || c.experts != 256 ||
      c.hidden % 512 || c.topK + 1 > A8Slots)
    throw sq::Error("model geometry differs from the kernels' assumptions");

  mtpEnabled_ = (opt_.mtp || opt_.specK > 0) && ck_.has_mtp();
  permGateUp_ = hasCoop && !opt_.a4 && (c.expertFf % 16u == 0u) && (c.expertFf <= 512u) &&
                !std::getenv("ENGINE_NO_FUSE_SWIGLU");
  upload_weights();

  // Scratch regions.
  uint64_t at = 0;
  auto region = [&](const char *name, uint64_t bytes) {
    off_[name] = at;
    at += (bytes + 255) & ~uint64_t(255);
  };
  const uint32_t H = c.hidden, F = c.expertFf;
  const uint32_t maxChunks = (opt_.capacity + AttnChunk - 1) / AttnChunk;
  region("x", H * 4);
  region("xn", H * 4);
  region("a8", uint64_t(A8Slots) * A8Stride);
  region("big", 12288 * 4);
  region("conv", 8192 * 4);
  region("ab", 64 * 4);
  region("gdn_o", 4096 * 4);
  region("gated", 4096 * 4);
  region("q", c.heads * 256 * 4);
  region("part", uint64_t(c.heads) * maxChunks * 258 * 4);
  region("attn_o", c.heads * 256 * 4);
  region("tmp", H * 4);
  region("rlog", (c.experts + 1) * 4);
  region("sel", 16 * 4);
  region("wts", 16 * 4);
  region("gu", (c.topK + 1) * 2 * F * 4);
  region("act", (c.topK + 1) * F * 4);
  region("yd", (c.topK + 1) * H * 4);
  region("lp", 32 * 4);
  region("mtp_last_h", H * 4);
  region("mtp_chain_h", H * 4);
  region("mtp_emb", H * 4);
  region("mtp_cat", 2 * H * 4);
  scratch_ = gpu_.alloc(at, "scratch");

  // Recurrent and attention state.
  uint32_t gdnLayers = 0, attnLayers = 0;
  for (bool full : c.fullAttention)
    (full ? attnLayers : gdnLayers)++;
  gdnLayers_ = gdnLayers;
  mtpKvLayer_ = attnLayers;
  uint32_t totalKvLayers = attnLayers + (mtpEnabled_ ? 1u : 0u);
  uint64_t gdnBytes = uint64_t(c.linValueHeads) * 128 * 128 * 4 + 3 * 8192 * 4;
  state_ = gpu_.alloc(gdnLayers * gdnBytes, "gdn state");
  const uint64_t kvTotalBytes = allocate_kv_banks(totalKvLayers);
  if (mtpEnabled_) {
    uint32_t C = 2 * c.linKeyHeads * 128 + c.linValueHeads * 128;
    specState_ = gpu_.alloc(state_.size, "spec gdn backup");
    specGdnQkv_ = gpu_.alloc(uint64_t(gdnLayers) * MaxVerify * C * 4, "spec gdn qkv");
    specGdnAb_ = gpu_.alloc(uint64_t(gdnLayers) * MaxVerify * 2 * c.linValueHeads * 4, "spec gdn ab");
    specHiddens_ = gpu_.alloc(uint64_t(MaxVerify) * H * 4, "spec hiddens");
  }
  uint64_t logitsRegion = uint64_t(mtpEnabled_ ? MaxVerify : 1u) * c.vocab * 4;
  ioLogitsOff_ = H * 4 + 256;
  ioEmbedOff_ = (ioLogitsOff_ + logitsRegion + uint64_t(c.layers) * H * 4 + 4095) & ~uint64_t(4095);
  io_ = gpu_.alloc_host(ioEmbedOff_ + uint64_t(opt_.chunk) * H * 4, "io");
  alloc_batch();
  if (opt_.a4 && opt_.a4hsa) {
    if (opt_.hipDir.empty())
      opt_.hipDir = spv.parent_path() / "hip";
    init_a4();
  } else if (opt_.a4) {
    prep_qs_vk();
  }

  auto emb = ck_.weight("text.token_embedding");
  embed_ = ck_.tensor(emb.core).data;
  embedScaleOut_ = ck_.bf16_vector(emb.outputScale);
  embedScaleIn_ = ck_.bf16_vector(emb.inputScale);
  reset();
  if (opt_.verbose)
    std::fprintf(stderr,
                 "model: %u layers, resident %.2f GiB, state %.1f MiB, kv %.1f MiB (%u positions%s)\n",
                 c.layers, gpu_.allocated() / 1073741824.0, state_.size / 1048576.0,
                 kvTotalBytes / 1048576.0, opt_.capacity, kv_.sparse ? ", sparse paged" : "");
}

Model::~Model() {
  for (auto &sn : snapshots_) {
    gpu_.free(sn.state);
    for (auto &b : sn.kv) gpu_.free(b);
    gpu_.free(sn.dsparkKv);
    gpu_.free(sn.qsaRawK);
    gpu_.free(sn.qsaPooledK);
  }
  for (auto &b : arenas_)
    gpu_.free(b);
  for (auto &[n, b] : scaleMaps_)
    gpu_.free(b);
  gpu_.free(scratch_);
  gpu_.free(state_);
  gpu_.free(kv_);
  for (auto &b : kvExtra_) gpu_.free(b);
  gpu_.free(io_);
  gpu_.free(batch_);
  gpu_.free(mtpShortlist_);
  gpu_.free(mtpHeadCore_);
  gpu_.free(mtpHeadScale_);
  gpu_.free(mtpArgmaxBuf_);
  gpu_.free(specState_);
  gpu_.free(specGdnQkv_);
  gpu_.free(specGdnAb_);
  gpu_.free(specHiddens_);
  gpu_.free(specTaps_);
  gpu_.free(qsaRawK_);
  gpu_.free(qsaPooledK_);
  gpu_.free(specPleNorm_);
  gpu_.free(ropePosBuf_);
}

void Model::upload_weights() {
  std::vector<std::string> names;
  std::map<std::string, uint64_t> sizes;
  const auto &m = ck_;
  // Every text weight except the host-side embedding: core and companions.
  auto add = [&](const std::string &t) {
    if (!t.empty() && !sizes.count(t))
      names.push_back(t), sizes[t] = m.tensor(t).size;
  };
  std::vector<const sq::Weight *> all;
  for (const char *top : {"text.final_norm", "text.output_head"})
    all.push_back(&m.weight(top));
  for (uint32_t i = 0; i < m.config().layers; ++i) {
    std::string p = T(i);
    std::vector<std::string> ws = {p + "input_norm", p + "post_attention_norm", p + "moe.router",
                                   p + "moe.experts.0.gate", p + "moe.experts.0.down",
                                   p + "moe.shared.gate", p + "moe.shared.down"};
    if (m.config().fullAttention[i])
      for (auto s : {"attention.query", "attention.output", "attention.query_norm",
                     "attention.key_norm"})
        ws.push_back(p + s);
    else
      for (auto s : {"gdn.query", "gdn.output", "gdn.a_projection", "gdn.a_log", "gdn.dt_bias",
                     "gdn.convolution", "gdn.norm"})
        ws.push_back(p + s);
    for (auto &n : ws)
      all.push_back(&m.weight(n));
  }
  if (mtpEnabled_) {
    for (const char *wname : {
             "mtp.input_projection", "mtp.embedding_norm", "mtp.hidden_norm", "mtp.final_norm",
             "mtp.layers.0.input_norm", "mtp.layers.0.post_attention_norm",
             "mtp.layers.0.attention.query", "mtp.layers.0.attention.output",
             "mtp.layers.0.attention.query_norm", "mtp.layers.0.attention.key_norm",
             "mtp.layers.0.moe.router", "mtp.layers.0.moe.experts.0.gate",
             "mtp.layers.0.moe.experts.0.down", "mtp.layers.0.moe.shared.gate",
             "mtp.layers.0.moe.shared.down"})
      all.push_back(&m.weight(wname));
  }
  for (auto *w : all) {
    add(w->core), add(w->inputScale), add(w->outputScale), add(w->signs), add(w->corrections);
    if (opt_.a4 && w->codec == sq::Codec::SHI4P) {
      // A4 prefill planes, filled by prep_qs after the HSA import.
      names.push_back(w->core + ".qs"), sizes[w->core + ".qs"] = w->n * w->k / 16;
      names.push_back(w->core + ".wsc"), sizes[w->core + ".wsc"] = w->n * 4;
      shi4Weights_.push_back(w);
    }
  }
  for (uint32_t i = 0; i < m.config().layers; ++i)
    for (auto s : {"moe.experts.0.gate", "moe.experts.0.down"}) {
      auto &w = m.weight(T(i) + s);
      auto map = expert_scale_rows(w);
      vk::Buffer b = gpu_.alloc(map.size() * 4, "scale map");
      gpu_.upload(b, 0, map.data(), map.size() * 4);
      scaleMaps_[w.name] = b;
    }
  if (mtpEnabled_) {
    for (auto s : {"mtp.layers.0.moe.experts.0.gate", "mtp.layers.0.moe.experts.0.down"}) {
      auto &w = m.weight(s);
      auto map = expert_scale_rows(w);
      vk::Buffer b = gpu_.alloc(map.size() * 4, "scale map");
      gpu_.upload(b, 0, map.data(), map.size() * 4);
      scaleMaps_[w.name] = b;
    }
    const auto prop = mtp_proposal_order(m.mtp_proposal(), m.config().vocab);
    if (opt_.mtpVocab > 0 && opt_.mtpVocab < m.config().vocab && !prop.empty()) {
      uint32_t target = std::min<uint32_t>(opt_.mtpVocab, uint32_t(prop.size()));
      target = (target / 4u) * 4u;
      std::vector<uint32_t> special;
      for (uint32_t id : prop)
        if (id >= 248000u && id < m.config().vocab)
          special.push_back(id);
      std::vector<uint8_t> seen(m.config().vocab, 0);
      mtpVocabIds_.clear();
      mtpVocabIds_.reserve(target);
      for (uint32_t id : special) {
        if (!seen[id] && mtpVocabIds_.size() < target) {
          seen[id] = 1;
          mtpVocabIds_.push_back(id);
        }
      }
      for (uint32_t id : prop) {
        if (mtpVocabIds_.size() >= target)
          break;
        if (id < m.config().vocab && !seen[id]) {
          seen[id] = 1;
          mtpVocabIds_.push_back(id);
        }
      }
      mtpShortlist_ = gpu_.alloc(mtpVocabIds_.size() * 4, "mtp shortlist");
      gpu_.upload(mtpShortlist_, 0, mtpVocabIds_.data(), mtpVocabIds_.size() * 4);
      const auto &hw = m.weight("text.output_head");
      if (hw.codec == sq::Codec::SQ4 || hw.codec == sq::Codec::SQ5 || hw.codec == sq::Codec::SQ6) {
        sq::Bytes hwCore = m.tensor(hw.core);
        sq::Bytes hwScale = m.tensor(hw.outputScale);
        uint64_t rowBytes = hwCore.size / m.config().vocab;
        std::vector<uint8_t> packedCore(mtpVocabIds_.size() * rowBytes);
        std::vector<uint16_t> packedScale(mtpVocabIds_.size());
        const uint16_t *srcScale = reinterpret_cast<const uint16_t *>(hwScale.data);
        for (size_t r = 0; r < mtpVocabIds_.size(); ++r) {
          uint32_t id = mtpVocabIds_[r];
          std::memcpy(packedCore.data() + r * rowBytes, hwCore.data + uint64_t(id) * rowBytes, rowBytes);
          packedScale[r] = srcScale[id];
        }
        mtpHeadCore_ = gpu_.alloc(packedCore.size(), "mtp head core");
        mtpHeadScale_ = gpu_.alloc(packedScale.size() * 2, "mtp head scale");
        gpu_.upload(mtpHeadCore_, 0, packedCore.data(), packedCore.size());
        gpu_.upload(mtpHeadScale_, 0, packedScale.data(), packedScale.size() * 2);
      }
    }
    // Partial buffer for GPU argmax+softmax (256 * 3 * 4 B + 64 B pair)
    mtpArgmaxBuf_ = gpu_.alloc(4096, "mtp argmax");
  }
  // Place tensors in arenas of up to 1 GiB (exportable for HSA when A4 is on),
  // first-fit decreasing so little of each arena is left unused.
  const uint64_t cap = 1ull << 30;
  std::vector<std::string> order = names;
  std::stable_sort(order.begin(), order.end(),
                   [&](const std::string &a, const std::string &b) { return sizes[a] > sizes[b]; });
  std::vector<uint64_t> used;
  std::vector<uint64_t> capOf;
  for (auto &n : order) {
    uint64_t sz = (sizes[n] + 64 + 255) & ~uint64_t(255);
    uint32_t a = 0;
    while (a < used.size() && used[a] + sz > capOf[a]) ++a;
    if (a == used.size()) {
      used.push_back(0);
      capOf.push_back(std::max(cap, sz));
    }
    weights_[n] = {a, used[a], sizes[n]};
    used[a] += sz;
  }
  for (std::size_t a = 0; a < used.size(); ++a)
    arenas_.push_back(opt_.a4 ? gpu_.alloc_exportable(used[a], "weight arena")
                              : gpu_.alloc(used[a], "weight arena"));
  // Optional 16-row interleaved gate/up permutation (§4.2) performed in-place on GPU arenas.
  std::vector<std::string> permTensors;
  if (permGateUp_) {
    for (uint32_t i = 0; i < m.config().layers; ++i) {
      const auto &gw = m.weight(T(i) + "moe.experts.0.gate");
      if (!gw.core.empty()) permTensors.push_back(gw.core);
      if (!gw.outputScale.empty()) permTensors.push_back(gw.outputScale);
      if (!gw.corrections.empty()) permTensors.push_back(gw.corrections);
    }
    if (mtpEnabled_) {
      const auto &gw = m.weight("mtp.layers.0.moe.experts.0.gate");
      if (!gw.core.empty()) permTensors.push_back(gw.core);
      if (!gw.outputScale.empty()) permTensors.push_back(gw.outputScale);
      if (!gw.corrections.empty()) permTensors.push_back(gw.corrections);
    }
  }
  for (auto &n : names) {
    if (!ck_.has_tensor(n))
      continue; // derived A4 plane, filled on the GPU
    auto b = m.tensor(n);
    const Placed &pl = weights_[n];
    gpu_.upload(arenas_[pl.arena], pl.off, b.data, b.size);
  }
  if (permGateUp_ && !permTensors.empty()) {
    const uint32_t nExp = m.config().experts, twoF = 2u * m.config().expertFf, nBlks = m.config().expertFf / 16u;
    struct PermPush { uint64_t base; uint32_t nExp, nBlks, blkBytes; };
    gpu_.begin();
    for (const auto &tn : permTensors) {
      const Placed &pl = weights_.at(tn);
      if (pl.size % (uint64_t(nExp) * twoF) != 0) continue;
      const uint32_t blkBytes = uint32_t(16u * (pl.size / (uint64_t(nExp) * twoF)));
      if (blkBytes == 0u || (blkBytes & 15u) != 0u) continue;
      PermPush pp{arenas_[pl.arena].address + pl.off, nExp, nBlks, blkBytes};
      gpu_.dispatch(pipe_["permute_gu"], pp, ((blkBytes >> 4) + 255u) / 256u, nExp);
    }
    gpu_.barrier();
    gpu_.submit_wait();
  }
}

uint64_t Model::addr(const std::string &tensor) {
  auto it = weights_.find(tensor);
  if (it == weights_.end())
    throw sq::Error("weight not resident: " + tensor);
  return arenas_[it->second.arena].address + it->second.off;
}

// MTP draft shortlist: the ids listed in ENGINE_MTP_VOCAB_FILE first, then the default order.
std::vector<uint32_t> mtp_proposal_order(const std::vector<uint32_t> &prop, uint32_t vocab) {
  const char *path = std::getenv("ENGINE_MTP_VOCAB_FILE");
  if (!path || !*path || prop.empty())
    return prop;
  std::ifstream f(path);
  if (!f)
    throw std::runtime_error(std::string("ENGINE_MTP_VOCAB_FILE: cannot open ") + path);
  std::vector<uint32_t> out;
  std::vector<uint8_t> seen(vocab, 0);
  std::string line;
  size_t lineNo = 0, fromFile = 0;
  while (std::getline(f, line)) {
    ++lineNo;
    const size_t hash = line.find('#');
    if (hash != std::string::npos)
      line.resize(hash);
    const size_t b = line.find_first_not_of(" \t\r");
    if (b == std::string::npos)
      continue;
    char *end = nullptr;
    const unsigned long id = std::strtoul(line.c_str() + b, &end, 10);
    if (end == line.c_str() + b || line.find_first_not_of(" \t\r", size_t(end - line.c_str())) != std::string::npos)
      throw std::runtime_error(std::string("ENGINE_MTP_VOCAB_FILE: bad token id at line ") + std::to_string(lineNo));
    if (id < vocab && !seen[id]) {
      seen[id] = 1;
      out.push_back(uint32_t(id));
      ++fromFile;
    }
  }
  for (uint32_t id : prop)
    if (id < vocab && !seen[id]) {
      seen[id] = 1;
      out.push_back(id);
    }
  std::fprintf(stderr, "mtp: draft shortlist order from %s (%zu ids, then default order)\n", path, fromFile);
  return out;
}

// Expert -> input-scale row for a stacked expert weight. Each expert's rows
// must lie inside one segment; several experts may share a segment.
std::vector<uint32_t> Model::expert_scale_rows(const sq::Weight &w) const {
  const uint32_t experts = ck_.config().experts;
  const uint64_t rows = w.n / experts;
  std::vector<uint32_t> map(experts);
  for (uint32_t e = 0; e < experts; ++e) {
    bool found = false;
    for (auto &s : w.segments)
      if (s.begin <= e * rows && (e + 1) * rows <= s.end) {
        map[e] = s.scaleIndex;
        found = true;
      }
    if (!found)
      throw sq::Error("expert " + std::to_string(e) + " straddles input-scale segments in " + w.name);
  }
  return map;
}

uint64_t Model::scale_map(const sq::Weight &w) {
  auto it = scaleMaps_.find(w.name);
  if (it == scaleMaps_.end())
    throw sq::Error("no scale map for " + w.name);
  return it->second.address;
}


void Model::ensure_kv(uint32_t needPositions) {
  if (dspark_) dspark_->ensure_kv(needPositions);
  if (isQwen4_) qwen4_ensure_qsa(needPositions);
  if (!kv_.sparse || needPositions <= kvCommitted_)
    return;
  const uint32_t SlabTokens = kvSlabTokens_;
  uint32_t target = ((needPositions + SlabTokens - 1) / SlabTokens) * SlabTokens;
  if (target > opt_.capacity)
    target = opt_.capacity;
  if (target <= kvCommitted_)
    return;
  uint64_t sliceStride = uint64_t(opt_.capacity) * kvElemBytes_;
  const uint64_t oldOff = uint64_t(kvCommitted_) * kvElemBytes_;
  uint32_t bank = 0;
  try {
    for (; bank < kv_bank_count(); ++bank)
      gpu_.bind_sparse_slices(kv_bank(bank), kv_bank_slices(bank), sliceStride,
                              oldOff, uint64_t(target) * kvElemBytes_, "kv slab");
  } catch (...) {
    // Keep sparse ranges synchronized when a subsequent allocation fails.
    while (bank > 0) {
      --bank;
      gpu_.unbind_sparse_tail(kv_bank(bank), kv_bank_slices(bank), sliceStride, oldOff);
    }
    throw;
  }
  kvCommitted_ = target;
}

uint32_t Model::trim_kv(uint32_t keepPositions) {
  if (dspark_ || !kv_.sparse)
    return kvCommitted_;
  const uint32_t keep = std::max(keepPositions, pos_);
  {
    const uint32_t S = kvSlabTokens_;
    const uint64_t keepOff = uint64_t((keep + S - 1) / S) * S * kvElemBytes_;
    const uint64_t stride = uint64_t(opt_.capacity) * kvElemBytes_;
    const uint64_t left = gpu_.unbind_sparse_tail(kv_, kv_bank_slices(0), stride, keepOff);
    for (uint32_t bank = 1; bank < kv_bank_count(); ++bank)
      if (gpu_.unbind_sparse_tail(kv_bank(bank), kv_bank_slices(bank), stride, keepOff) != left)
        throw sq::Error("inconsistent KV bank ranges");
    kvCommitted_ = uint32_t(left / kvElemBytes_);
  }
  if (isQwen4_ && qsaRawK_.sparse) {
    constexpr uint32_t S = 1024;
    const uint32_t keepQ = ((keep + S - 1) / S) * S;
    const uint64_t leftRaw = gpu_.unbind_sparse_tail(qsaRawK_, qsaLayers_, uint64_t(opt_.capacity) * 256u, uint64_t(keepQ) * 256u);
    gpu_.unbind_sparse_tail(qsaPooledK_, qsaLayers_, uint64_t(opt_.capacity / 4u) * 256u, uint64_t(keepQ / 4u) * 256u);
    qsaCommitted_ = uint32_t(leftRaw / 256u);
  }
  return kvCommitted_;
}

uint64_t Model::kv_bytes_per_position() const {
  uint64_t b = uint64_t(kv_slice_count()) * kvElemBytes_;
  if (isQwen4_)
    b += uint64_t(qsaLayers_) * (256u + 64u);
  return b;
}

void Model::reset() {
  if (isQwen4_) {
    qwen4_reset();
    return;
  }
  pos_ = 0;
  lastLogits_.clear();
  gpu_.fill_zero(state_);
  reset_kv_banks();
}

// Final norm of the residual in scratch x, A8 + rotation, SQ6 head into the
// io logits region.
void Model::record_head() {
  const auto &c = ck_.config();
  const uint32_t H = c.hidden;
  const uint64_t S = scratch_.address;
  record_norm(S + off_["x"], "text/final_norm", S + off_["xn"], H, 1, true);
  gpu_.barrier();
  const sq::Weight &hw = ck_.weight("text.output_head");
  record_quant(S + off_["xn"], addr(hw.signs), addr(hw.inputScale), 0, H, 0, 0, 0, 1);
  gpu_.barrier();
  uint32_t headRows = uint32_t(hw.n);
  if (const char *e = std::getenv("ENGINE_HEAD_ROWS"))
    headRows = uint32_t(std::stoul(e));
  GemvSqPush hd{addr(hw.core), S + off_["a8"], addr(hw.outputScale), io_.address + ioLogitsOff_, 0,
                H, headRows, A8Stride, 0};
  gpu_.dispatch(sq_pipe(hw), hd, headRows / 4, 1);
}

void Model::stamp(const char *what) {
  if (!opt_.timing)
    return;
  gpu_.write_ts(uint32_t(stamps_.size()));
  stamps_.push_back(what);
}

void Model::record_quant(uint64_t x, uint64_t signs, uint64_t scaleIn, uint64_t sel, uint32_t K,
                         uint32_t xStride, uint32_t rowBase, uint32_t slot, uint32_t count,
                         uint64_t scaleMap, bool swiglu) {
  QuantPush q{x, signs, scaleIn, sel, scaleMap, 0,
              scratch_.address + off_["a8"] + uint64_t(slot) * A8Stride,
              K, xStride, rowBase, 1, A8Stride};
  gpu_.dispatch(quant_pipe(K, swiglu), q, count);
}

const vk::Pipeline &Model::quant_pipe(uint32_t K, bool swiglu, bool inFp16) {
  std::string name = swiglu ? (inFp16 ? "quant_swiglu_h_" : "quant_swiglu_")
                            : (inFp16 ? "quant_h_" : "quant_");
  auto it = pipe_.find(name + std::to_string(K));
  if (it == pipe_.end())
    throw sq::Error("no quant pipeline for " + name + std::to_string(K));
  return it->second;
}

void Model::record_norm(uint64_t x, const std::string &param, uint64_t y, uint32_t n,
                        uint32_t rows, bool offset, uint64_t gate) {
  NormPush p{x, addr(ck_.param_tensor(param)), y, gate, n, offset ? 1u : 0u, ck_.config().eps};
  gpu_.dispatch(pipe_["rmsnorm"], p, rows);
}

// A whole INT8 weight applied to `in` (FP32), all rows, into `out`.
// One A8 record per input-scale segment (slots slotBase...).
// A whole dense weight (INT8 or SHI4, rotated or not) applied to `in` (FP32),
// all rows, into `out`: one A8 record per input-scale segment (slots
// slotBase...), then one GEMV per segment.
void Model::record_linear_quant(const sq::Weight &w, uint64_t in, uint32_t slotBase, bool swiglu) {
  if (w.codec != sq::Codec::I8 && w.codec != sq::Codec::SHI4P)
    throw sq::Error("record_linear: unsupported codec on " + w.name);
  const uint32_t nseg = uint32_t(w.segments.size());
  if (slotBase + nseg > A8Slots)
    throw sq::Error("too many input-scale segments in " + w.name);
  const uint64_t signs = w.rotated ? addr(w.signs) : 0;
  for (uint32_t s = 0; s < nseg; ++s)
    record_quant(in, signs, addr(w.inputScale), 0, uint32_t(w.k), 0, w.segments[s].scaleIndex,
                 slotBase + s, 1, 0, swiglu);
}

void Model::record_linear_gemv(const sq::Weight &w, uint64_t out, uint32_t slotBase) {
  const uint32_t nseg = uint32_t(w.segments.size());
  for (uint32_t s = 0; s < nseg; ++s) {
    const auto &seg = w.segments[s];
    uint32_t rows = uint32_t(seg.end - seg.begin);
    uint64_t a8 = scratch_.address + off_["a8"] + uint64_t(slotBase + s) * A8Stride;
    if (w.codec == sq::Codec::I8) {
      GemvI8Push p{addr(w.core) + seg.begin * w.k, a8, addr(w.outputScale) + seg.begin * 2,
                   out + seg.begin * 4, 0, uint32_t(w.k), rows, 0, 0};
      gpu_.dispatch(pipe_["gemv_i8"], p, (rows + 3) / 4);
    } else {
      GemvShi4Push p{addr(w.core) + seg.begin * (w.k / 2), addr(w.corrections) + seg.begin * (w.k / 16),
                     a8, addr(w.outputScale) + seg.begin * 2, out + seg.begin * 4, 0,
                     uint32_t(w.k), rows, 0, 0};
      uint32_t lanes = w.k == 512 ? 16 : 32;
      gpu_.dispatch(pipe_["shi4_" + std::to_string(lanes)], p, rows / (4 * 32 / lanes), 1);
    }
  }
}

void Model::record_linear(const std::string &name, uint64_t in, uint64_t out, uint32_t slotBase) {
  const sq::Weight &w = ck_.weight(name);
  record_linear_quant(w, in, slotBase);
  gpu_.barrier();
  record_linear_gemv(w, out, slotBase);
}

// Routed-expert projection for the E selected experts (slot y = expert sel[y]):
// A8 records at a8 + y*A8Stride, output rows at out + y*outStride floats.
void Model::record_expert_gemv(const sq::Weight &w, uint64_t a8, uint64_t out, uint32_t outStride,
                               uint32_t E) {
  const uint32_t rows = uint32_t(w.n / ck_.config().experts);
  const uint32_t lanes = w.k == 512 ? 16 : 32;
  const uint64_t sel = scratch_.address + off_["sel"];
  if (w.codec == sq::Codec::SHI4P) {
    GemvShi4Push p{addr(w.core), addr(w.corrections), a8, addr(w.outputScale), out, sel,
                   uint32_t(w.k), rows, A8Stride, outStride};
    gpu_.dispatch(pipe_["shi4_" + std::to_string(lanes)], p, rows / (4 * 32 / lanes), E);
  } else if (w.codec == sq::Codec::I8) {
    GemvI8Push p{addr(w.core), a8, addr(w.outputScale), out, sel,
                 uint32_t(w.k), rows, A8Stride, outStride};
    gpu_.dispatch(pipe_["gemv_i8"], p, (rows + 3) / 4, E);
  } else {
    GemvSqPush p{addr(w.core), a8, addr(w.outputScale), out, sel, uint32_t(w.k), rows, A8Stride,
                 outStride};
    gpu_.dispatch(sq_pipe(w), p, rows / (4 * 32 / lanes), E);
  }
}

const vk::Pipeline &Model::sq_pipe(const sq::Weight &w) {
  int bits = sq::codec_bits(w.codec);
  if (bits < 4 || bits > 6 || (w.k != 512 && w.k % 1024))
    throw sq::Error("no SQ kernel for " + w.name);
  bool narrow = w.k == 512 || std::getenv("ENGINE_FORCE16");
  return pipe_["sq" + std::to_string(bits) + (narrow ? "_16" : "_32")];
}

void Model::record_layer(uint32_t i, bool normDone, uint64_t nextNormW) {
  const auto &c = ck_.config();
  const uint64_t S = scratch_.address;
  auto R = [&](const char *n) { return S + off_[n]; };
  const uint32_t H = c.hidden;
  std::string p = T(i);

  if (!normDone) {
    record_norm(R("x"), L(i) + "input_norm", R("xn"), H, 1, true);
    gpu_.barrier();
    stamp("norm");
  }
  if (!c.fullAttention[i]) {
    uint32_t g = 0;
    for (uint32_t j = 0; j < i; ++j)
      g += !c.fullAttention[j];
    uint64_t st = state_.address + uint64_t(g) * (uint64_t(c.linValueHeads) * 128 * 128 * 4 + 3 * 8192 * 4);
    uint64_t ring = st + uint64_t(c.linValueHeads) * 128 * 128 * 4;
    const sq::Weight &gq = ck_.weight(p + "gdn.query");
    record_linear_quant(gq, R("xn"), 0);
    Bf16Push ab{addr(p + "gdn.a_projection"), R("xn"), R("ab"), H, 2 * c.linValueHeads};
    gpu_.dispatch(pipe_["gemv_bf16"], ab, (2 * c.linValueHeads + 3) / 4);
    gpu_.barrier();
    record_linear_gemv(gq, R("big"), 0);
    gpu_.barrier();
    stamp("gdn.in");
    uint32_t C = 2 * c.linKeyHeads * 128 + c.linValueHeads * 128;
    ConvPush cv{R("big"), addr(p + "gdn.convolution"), ring, R("conv"), C, c.linKeyHeads, 128, c.eps};
    gpu_.dispatch(pipe_["gdn_conv"], cv, C / 128);
    gpu_.barrier();
    RecPush rc{R("conv"), R("ab"), addr(p + "gdn.a_log"), addr(p + "gdn.dt_bias"), st, R("gated"),
               addr(ck_.param_tensor(L(i) + "gdn/norm")), R("big") + uint64_t(C) * 4,
               c.linKeyHeads, c.linValueHeads, c.eps};
    gpu_.dispatch(pipe_["gdn_rec"], rc, c.linValueHeads);
    gpu_.barrier();
    stamp("gdn.core");
    record_linear(p + "gdn.output", R("gated"), R("tmp"), 0);
    gpu_.barrier();
    stamp("gdn.out");
  } else {
    uint32_t a = 0;
    for (uint32_t j = 0; j < i; ++j)
      a += c.fullAttention[j];
    uint64_t kvBytes = uint64_t(c.kvHeads) * opt_.capacity * kv_row_bytes();
    uint64_t kc = kv_layer_address(a), vc = kc + kvBytes;
    record_linear(p + "attention.query", R("xn"), R("big"), 0);
    gpu_.barrier();
    stamp("attn.in");
    PrepPush pp{R("big"), addr(ck_.param_tensor(L(i) + "attention/query_norm")),
                addr(ck_.param_tensor(L(i) + "attention/key_norm")), R("q"), kc, vc, 0,
                c.heads, c.kvHeads, pos_, opt_.capacity, c.rotaryDim, 0, c.eps, c.ropeTheta};
    gpu_.dispatch(pipe_["attn_prep"], pp, c.heads + 2 * c.kvHeads);
    gpu_.barrier();
    stamp("attn.prep");
    uint32_t n = pos_ + 1, chunks = (n + AttnChunk - 1) / AttnChunk;
    AttnPush at{R("q"), kc, vc, R("part"), c.heads, c.kvHeads, n, opt_.capacity, chunks};
    if (c.heads / c.kvHeads != 8)
      throw sq::Error("attn_dec assumes 8 query heads per KV head");
    gpu_.dispatch(pipe_["attn_dec"], at, c.kvHeads, chunks);
    gpu_.barrier();
    stamp("attn.dec");
    MergePush mg{R("part"), R("big") + uint64_t(c.heads * 256 + c.kvHeads * 256) * 4, R("attn_o"),
                 chunks, n, 0, c.heads, AttnChunk};
    gpu_.dispatch(pipe_["attn_merge"], mg, c.heads);
    gpu_.barrier();
    stamp("attn.core");
    record_linear(p + "attention.output", R("attn_o"), R("tmp"), 0);
    gpu_.barrier();
    stamp("attn.out");
  }
  CombineNormPush cn{R("x"), R("tmp"), addr(ck_.param_tensor(L(i) + "post_attention_norm")),
                     R("xn"), H, 1, c.eps};
  gpu_.dispatch(pipe_["combine_norm"], cn, 1);
  gpu_.barrier();
  // MoE.
  Bf16Push rt{addr(p + "moe.router"), R("xn"), R("rlog"), H, c.experts + 1};
  gpu_.dispatch(pipe_["gemv_bf16"], rt, (c.experts + 1 + 3) / 4);
  gpu_.barrier();
  TopkPush tk{R("rlog"), R("sel"), R("wts"), c.experts, c.topK};
  gpu_.dispatch(pipe_["topk"], tk, 1);
  gpu_.barrier();
  stamp("router");
  const sq::Weight &gw = ck_.weight(p + "moe.experts.0.gate");
  const sq::Weight &dw = ck_.weight(p + "moe.experts.0.down");
  const sq::Weight &sg = ck_.weight(p + "moe.shared.gate");
  const sq::Weight &sd = ck_.weight(p + "moe.shared.down");
  const uint32_t F = c.expertFf, E = c.topK;
  record_quant(R("xn"), addr(gw.signs), addr(gw.inputScale), R("sel"), H, 0, 0, 0, E,
               scale_map(gw));
  record_linear_quant(sg, R("xn"), E);
  gpu_.barrier();
  stamp("moe.quant1");
  record_expert_gemv(gw, S + off_["a8"], R("gu"), 2 * F, E);
  record_linear_gemv(sg, R("gu") + uint64_t(E) * 2 * F * 4, E);
  gpu_.barrier();
  stamp("moe.gateup");
  QuantPush q2r{R("gu"), addr(dw.signs), addr(dw.inputScale), R("sel"), scale_map(dw), 0,
                scratch_.address + off_["a8"], F, 2 * F, 0, 1, A8Stride};
  gpu_.dispatch(permGateUp_ ? pipe_["quant_swiglu_p_512"] : quant_pipe(F, true), q2r, E);
  record_linear_quant(sd, R("gu") + uint64_t(E) * 2 * F * 4, E, true);
  gpu_.barrier();
  stamp("moe.quant2");
  record_expert_gemv(dw, S + off_["a8"], R("yd"), H, E);
  record_linear_gemv(sd, R("yd") + uint64_t(E) * H * 4, E);
  gpu_.barrier();
  stamp("moe.down");
  CombineMoeNormPush cb{R("x"), R("yd"), 0, R("wts"), 0, nextNormW, R("xn"), H, E, c.eps};
  gpu_.dispatch(pipe_["combine_moe_norm"], cb, 1);
  gpu_.barrier();
  stamp("combine");
}

std::vector<float> Model::probe(const std::string &name, uint32_t expert,
                                const std::vector<float> &input) {
  const sq::Weight &w = ck_.weight(name);
  const uint64_t S = scratch_.address;
  bool stacked = w.name.find(".moe.experts.") != std::string::npos;
  uint32_t rows = stacked ? uint32_t(w.n / ck_.config().experts) : uint32_t(w.n);
  uint32_t scaleRow = stacked ? expert_scale_rows(w)[expert] : 0;
  if (input.size() != w.k || (!stacked && expert))
    throw sq::Error("probe: bad expert or input size");
  std::memcpy(io_.map, input.data(), input.size() * 4);
  U32Set(expert);
  gpu_.begin();
  gpu_.copy(io_, 0, scratch_, off_["big"], w.k * 4);
  gpu_.barrier();
  record_quant(S + off_["big"], w.rotated ? addr(w.signs) : 0, addr(w.inputScale), 0,
               uint32_t(w.k), 0, scaleRow, 0, 1);
  gpu_.barrier();
  uint64_t outOff = uint64_t(w.k) * 4 + 256;
  if (w.codec == sq::Codec::I8) {
    GemvI8Push p{addr(w.core) + uint64_t(expert) * rows * w.k, S + off_["a8"],
                 addr(w.outputScale) + uint64_t(expert) * rows * 2, io_.address + outOff, 0,
                 uint32_t(w.k), rows, 0, 0};
    gpu_.dispatch(pipe_["gemv_i8"], p, (rows + 3) / 4);
  } else {
    GemvSqPush p{addr(w.core), S + off_["a8"], addr(w.outputScale), io_.address + outOff,
                 0, uint32_t(w.k), rows, A8Stride, 0};
    // slot 0 holds the record; expert selects the weight rows through sel.
    p.sel = S + off_["sel"];
    gpu_.dispatch(sq_pipe(w), p, (w.k == 512 || std::getenv("ENGINE_FORCE16")) ? rows / 8 : rows / 4, 1);
  }
  gpu_.host_barrier();
  gpu_.submit_wait();
  std::vector<float> out(rows);
  std::memcpy(out.data(), static_cast<const char *>(io_.map) + outOff, rows * 4);
  return out;
}

std::vector<float> Model::layer_once(uint32_t layer, const std::vector<float> &x,
                                     std::vector<uint32_t> *experts) {
  const uint32_t H = ck_.config().hidden;
  std::memcpy(io_.map, x.data(), H * 4);
  gpu_.begin();
  gpu_.copy(io_, 0, scratch_, off_["x"], H * 4);
  gpu_.barrier();
  record_layer(layer);
  gpu_.copy(scratch_, off_["x"], io_, 0, H * 4);
  gpu_.copy(scratch_, off_["sel"], io_, H * 4, 64);
  gpu_.copy(scratch_, off_["tmp"], io_, H * 4 + 256, H * 4);
  gpu_.host_barrier();
  gpu_.submit_wait();
  std::vector<float> out(H);
  std::memcpy(out.data(), io_.map, H * 4);
  lastMixer_.resize(H);
  std::memcpy(lastMixer_.data(), static_cast<const char *>(io_.map) + H * 4 + 256, H * 4);
  if (experts) {
    experts->resize(ck_.config().topK);
    std::memcpy(experts->data(), static_cast<const char *>(io_.map) + H * 4, experts->size() * 4);
  }
  return out;
}

uint32_t Model::kv_slice_count() const {
  const auto &c = ck_.config();
  if (isInkling_)
    return inkSlots_ * 2 * c.kvHeads;
  uint32_t attnLayers = 0;
  for (bool full : c.fullAttention)
    attnLayers += full;
  return (attnLayers + (mtpEnabled_ ? 1u : 0u)) * 2 * c.kvHeads;
}

void Model::embed_token(uint32_t token, float *dst) const {
  if (ck_.embed_exl3(token, dst))
    return;
  const auto &c = ck_.config();
  if (token >= c.vocab)
    throw sq::Error("token id out of range");
  const uint32_t H = c.hidden;
  const int8_t *row = reinterpret_cast<const int8_t *>(embed_) + uint64_t(token) * H;
  const float so = embedScaleOut_[token];
  for (uint32_t k = 0; k < H; ++k)
    dst[k] = float(row[k]) * so * embedScaleIn_[k];
}

void Model::record_mtp_kv_single(uint64_t embAddr, uint64_t hidAddr, uint32_t mtpPos) {
  const auto &c = ck_.config();
  const uint64_t S = scratch_.address;
  auto R = [&](const char *n) { return S + off_[n]; };
  const uint32_t H = c.hidden;
  MtpPrepPush mp{embAddr, hidAddr, addr(ck_.param_tensor("mtp/embedding_norm")),
                 addr(ck_.param_tensor("mtp/hidden_norm")), R("mtp_cat"), H, 0u, c.eps};
  gpu_.dispatch(pipe_["mtp_prep"], mp, 1);
  gpu_.barrier();
  record_linear("mtp.input_projection", R("mtp_cat"), R("tmp"), 0);
  gpu_.barrier();
  record_norm(R("tmp"), "mtp/layers/0/input_norm", R("xn"), H, 1, true);
  gpu_.barrier();
  record_linear("mtp.layers.0.attention.query", R("xn"), R("big"), 0);
  gpu_.barrier();
  uint64_t kvBytes = uint64_t(c.kvHeads) * opt_.capacity * kv_row_bytes();
  uint64_t kc = kv_layer_address(mtpKvLayer_), vc = kc + kvBytes;
  PrepPush pp{R("big"), addr(ck_.param_tensor("mtp/layers/0/attention/query_norm")),
              addr(ck_.param_tensor("mtp/layers/0/attention/key_norm")), R("q"), kc, vc, 0,
              c.heads, c.kvHeads, mtpPos, opt_.capacity, c.rotaryDim, 0, c.eps, c.ropeTheta};
  gpu_.dispatch(pipe_["attn_prep"], pp, c.heads + 2 * c.kvHeads);
  gpu_.barrier();
}

void Model::mtp_draft_forward(uint32_t token, uint32_t mtpPos, bool useChainHidden,
                              bool useShortlist, bool gpuArgmax) {
  if (isQwen4_) {
    qwen4_mtp_draft_forward(token, mtpPos, useChainHidden, useShortlist, gpuArgmax);
    return;
  }
  if (!mtpEnabled_)
    throw sq::Error("mtp_draft called with MTP disabled");
  if (mtpPos >= opt_.capacity)
    throw sq::Error("mtp context capacity exhausted");
  const auto &c = ck_.config();
  const uint32_t H = c.hidden, F = c.expertFf, E = c.topK;
  const uint64_t S = scratch_.address;
  auto R = [&](const char *n) { return S + off_[n]; };

  std::vector<float> emb(H);
  embed_token(token, emb.data());
  std::memcpy(io_.map, emb.data(), H * 4);

  const bool doShort = useShortlist && !mtpVocabIds_.empty();
  const uint32_t outRows = doShort ? uint32_t(mtpVocabIds_.size()) : c.vocab;
  ensure_kv(mtpPos + 1);

  gpu_.begin();
  stamps_.clear();
  stamp("start");
  gpu_.copy(io_, 0, scratch_, off_["mtp_emb"], H * 4);
  gpu_.barrier();

  MtpPrepPush mp{R("mtp_emb"), R(useChainHidden ? "mtp_chain_h" : "mtp_last_h"),
                 addr(ck_.param_tensor("mtp/embedding_norm")),
                 addr(ck_.param_tensor("mtp/hidden_norm")), R("mtp_cat"), H, 0u, c.eps};
  gpu_.dispatch(pipe_["mtp_prep"], mp, 1);
  gpu_.barrier();
  stamp("mtp.prep");
  record_linear("mtp.input_projection", R("mtp_cat"), R("x"), 0);
  gpu_.barrier();
  record_norm(R("x"), "mtp/layers/0/input_norm", R("xn"), H, 1, true);
  gpu_.barrier();
  stamp("mtp.in");

  uint64_t kvBytes = uint64_t(c.kvHeads) * opt_.capacity * kv_row_bytes();
  uint64_t kc = kv_layer_address(mtpKvLayer_), vc = kc + kvBytes;
  record_linear("mtp.layers.0.attention.query", R("xn"), R("big"), 0);
  gpu_.barrier();
  PrepPush pp{R("big"), addr(ck_.param_tensor("mtp/layers/0/attention/query_norm")),
              addr(ck_.param_tensor("mtp/layers/0/attention/key_norm")), R("q"), kc, vc, 0,
              c.heads, c.kvHeads, mtpPos, opt_.capacity, c.rotaryDim, 0, c.eps, c.ropeTheta};
  gpu_.dispatch(pipe_["attn_prep"], pp, c.heads + 2 * c.kvHeads);
  gpu_.barrier();
  stamp("mtp.attn_in");
  uint32_t n = mtpPos + 1, chunks = (n + AttnChunk - 1) / AttnChunk;
  AttnPush at{R("q"), kc, vc, R("part"), c.heads, c.kvHeads, n, opt_.capacity, chunks};
  gpu_.dispatch(pipe_["attn_dec"], at, c.kvHeads, chunks);
  gpu_.barrier();
  MergePush mg{R("part"), R("big") + uint64_t(c.heads * 256 + c.kvHeads * 256) * 4, R("attn_o"),
               chunks, n, 0, c.heads, AttnChunk};
  gpu_.dispatch(pipe_["attn_merge"], mg, c.heads);
  gpu_.barrier();
  stamp("mtp.attn_core");
  record_linear("mtp.layers.0.attention.output", R("attn_o"), R("tmp"), 0);
  gpu_.barrier();

  CombineNormPush cn{R("x"), R("tmp"), addr(ck_.param_tensor("mtp/layers/0/post_attention_norm")),
                     R("xn"), H, 1, c.eps};
  gpu_.dispatch(pipe_["combine_norm"], cn, 1);
  gpu_.barrier();
  stamp("mtp.attn_out");

  Bf16Push rt{addr("mtp.layers.0.moe.router"), R("xn"), R("rlog"), H, c.experts + 1};
  gpu_.dispatch(pipe_["gemv_bf16"], rt, (c.experts + 1 + 3) / 4);
  gpu_.barrier();
  TopkPush tk{R("rlog"), R("sel"), R("wts"), c.experts, E};
  gpu_.dispatch(pipe_["topk"], tk, 1);
  gpu_.barrier();
  stamp("mtp.router");

  const sq::Weight &gw = ck_.weight("mtp.layers.0.moe.experts.0.gate");
  const sq::Weight &dw = ck_.weight("mtp.layers.0.moe.experts.0.down");
  const sq::Weight &sg = ck_.weight("mtp.layers.0.moe.shared.gate");
  const sq::Weight &sd = ck_.weight("mtp.layers.0.moe.shared.down");
  record_quant(R("xn"), addr(gw.signs), addr(gw.inputScale), R("sel"), H, 0, 0, 0, E,
               scale_map(gw));
  record_linear_quant(sg, R("xn"), E);
  gpu_.barrier();
  stamp("mtp.moe_q1");
  record_expert_gemv(gw, S + off_["a8"], R("gu"), 2 * F, E);
  record_linear_gemv(sg, R("gu") + uint64_t(E) * 2 * F * 4, E);
  gpu_.barrier();
  stamp("mtp.moe_gu");
  QuantPush q2r{R("gu"), addr(dw.signs), addr(dw.inputScale), R("sel"), scale_map(dw), 0,
                scratch_.address + off_["a8"], F, 2 * F, 0, 1, A8Stride};
  gpu_.dispatch(permGateUp_ ? pipe_["quant_swiglu_p_512"] : quant_pipe(F, true), q2r, E);
  record_linear_quant(sd, R("gu") + uint64_t(E) * 2 * F * 4, E, true);
  gpu_.barrier();
  stamp("mtp.moe_q2");
  record_expert_gemv(dw, S + off_["a8"], R("yd"), H, E);
  record_linear_gemv(sd, R("yd") + uint64_t(E) * H * 4, E);
  gpu_.barrier();
  stamp("mtp.moe_dn");

  CombineMoeNormPush cb{R("x"), R("yd"), 0, R("wts"), 0,
                        addr(ck_.param_tensor("mtp/final_norm")), R("xn"), H, E, c.eps};
  gpu_.dispatch(pipe_["combine_moe_norm"], cb, 1);
  gpu_.barrier();
  gpu_.copy(scratch_, off_["xn"], scratch_, off_["mtp_chain_h"], H * 4);
  stamp("mtp.combine");

  const sq::Weight &hw = ck_.weight("text.output_head");
  record_quant(R("xn"), addr(hw.signs), addr(hw.inputScale), 0, H, 0, 0, 0, 1);
  gpu_.barrier();
  stamp("mtp.head_q");
  if (doShort && mtpHeadCore_.buffer) {
    GemvSqPush hd{mtpHeadCore_.address, S + off_["a8"], mtpHeadScale_.address,
                  io_.address + ioLogitsOff_, 0, H, outRows, A8Stride, 0};
    gpu_.dispatch(sq_pipe(hw), hd, outRows / 4, 1);
  } else if (doShort) {
    GemvSqPush hd{addr(hw.core), S + off_["a8"], addr(hw.outputScale), io_.address + ioLogitsOff_,
                  mtpShortlist_.address, H, outRows, A8Stride, 0};
    gpu_.dispatch(pipe_["sq6_32_idx"], hd, outRows / 4, 1);
  } else {
    GemvSqPush hd{addr(hw.core), S + off_["a8"], addr(hw.outputScale), io_.address + ioLogitsOff_,
                  0, H, outRows, A8Stride, 0};
    gpu_.dispatch(sq_pipe(hw), hd, outRows / 4, 1);
  }
  if (gpuArgmax) {
    gpu_.barrier();
    stamp("mtp.head");
    uint32_t numWg = std::min<uint32_t>(256u, (outRows + 255u) / 256u);
    uint64_t A = mtpArgmaxBuf_.address;
    gpu_.dispatch(pipe_["mtp_argmax_p1"],
                  MtpArgmaxP1Push{io_.address + ioLogitsOff_, A, A + 1024ull, A + 2048ull,
                                  outRows, numWg * 256u},
                  numWg);
    gpu_.barrier();
    gpu_.dispatch(pipe_["mtp_argmax_p2"],
                  MtpArgmaxP2Push{A, A + 1024ull, A + 2048ull, A + 3072ull, numWg}, 1u);
    gpu_.barrier();
    gpu_.copy(mtpArgmaxBuf_, 3072ull, io_, ioLogitsOff_, 8ull);
    gpu_.host_barrier();
    stamp("mtp.argmax");
  } else {
    gpu_.host_barrier();
    stamp("mtp.head");
  }
  gpu_.submit_wait();
  if (opt_.timing && !stamps_.empty()) {
    auto ts = gpu_.read_ts(uint32_t(stamps_.size()));
    timing_.clear();
    for (std::size_t k = 1; k < stamps_.size(); ++k) timing_[stamps_[k]] += (ts[k] - ts[k - 1]) / 1e6;
    timing_["total"] = ts.back() / 1e6;
  }
}

std::vector<float> Model::mtp_draft(uint32_t token, uint32_t mtpPos, bool useChainHidden,
                                    bool useShortlist) {
  mtp_draft_forward(token, mtpPos, useChainHidden, useShortlist, false);
  const auto &c = ck_.config();
  const bool doShort = useShortlist && !mtpVocabIds_.empty();
  const uint32_t outRows = doShort ? uint32_t(mtpVocabIds_.size()) : c.vocab;
  std::vector<float> logits(outRows);
  std::memcpy(logits.data(), static_cast<const char *>(io_.map) + ioLogitsOff_,
              uint64_t(outRows) * 4);
  return logits;
}

uint32_t Model::mtp_draft_greedy(uint32_t token, uint32_t mtpPos, bool useChainHidden,
                                 bool useShortlist, float *peakOut) {
  mtp_draft_forward(token, mtpPos, useChainHidden, useShortlist, true);
  struct Pair {
    uint32_t idx;
    float peak;
  } res{};
  std::memcpy(&res, static_cast<const char *>(io_.map) + ioLogitsOff_, sizeof(res));
  if (peakOut) *peakOut = res.peak;
  const bool doShort = useShortlist && !mtpVocabIds_.empty();
  return doShort ? mtpVocabIds_[res.idx] : res.idx;
}

uint64_t Model::allocate_kv_banks(uint32_t layers) {
  const auto &c = ck_.config();
  // Both virtual buffers and dense snapshot allocations must fit.
  const auto &info = gpu_.info();
  const uint64_t sliceStride = uint64_t(opt_.capacity) * kv_row_bytes();
  kvLayout_ = KvLayout::plan(layers, c.kvHeads, sliceStride,
                             std::min(info.maxBufferSize, info.maxMemoryAllocationSize));
  kvExtra_.resize(kvLayout_.count() - 1u);
  bool sparse = gpu_.info().sparseBuffer && !std::getenv("ENGINE_EAGER_KV");
  if (sparse) {
    for (uint32_t bank = 0; bank < kv_bank_count(); ++bank) {
      auto &b = kv_bank(bank);
      b = gpu_.alloc_sparse(kv_bank_slices(bank) * sliceStride, "kv cache");
      if (!b.sparseAlign || sliceStride % b.sparseAlign ||
          (uint64_t(kvSlabTokens_) * kv_row_bytes()) % b.sparseAlign) {
        sparse = false;
        break;
      }
    }
  }
  if (!sparse) {
    for (uint32_t bank = 0; bank < kv_bank_count(); ++bank) {
      auto &b = kv_bank(bank);
      gpu_.free(b);
      b = gpu_.alloc(kv_bank_slices(bank) * sliceStride, "kv cache");
    }
    kvCommitted_ = opt_.capacity;
  }
  if (opt_.verbose && kv_bank_count() > 1)
    std::fprintf(stderr, "%s: KV split into %u buffers, up to %u layers each\n",
                 isQwen4_ ? "qwen4" : "model", kv_bank_count(), kvLayout_.layersPerBank);
  return uint64_t(layers) * kvLayout_.layerBytes;
}

void Model::reset_kv_banks() {
  for (uint32_t bank = 0; bank < kv_bank_count(); ++bank) {
    auto &b = kv_bank(bank);
    if (b.sparse)
      gpu_.fill_zero_slices(b, kv_bank_slices(bank), uint64_t(opt_.capacity) * kvElemBytes_,
                            uint64_t(kvCommitted_) * kvElemBytes_);
    else
      gpu_.fill_zero(b);
  }
}

uint64_t Model::kv_layer_address(uint32_t layer) {
  if (kvExtra_.empty()) return kv_.address + uint64_t(layer) * kvLayout_.layerBytes;
  return kv_bank(kvLayout_.bank(layer)).address + kvLayout_.offset(layer);
}

uint32_t Model::kv_bank_slices(uint32_t bank) const {
  // Inkling uses its own single-buffer layout and shares snapshot code.
  return kvExtra_.empty() ? kv_slice_count() : kvLayout_.slices(bank);
}

void Model::reserve_snapshot_kv(std::vector<vk::Buffer> &banks, uint32_t positions) {
  banks.resize(kv_bank_count());
  for (uint32_t bank = 0; bank < kv_bank_count(); ++bank) {
    const uint64_t need = uint64_t(kv_bank_slices(bank)) * positions * kvElemBytes_;
    auto &b = banks[bank];
    if (b.size < need) {
      gpu_.free(b);
      b = gpu_.alloc(need, "snapshot kv");
    }
  }
}

void Model::snapshot(uint32_t slot, bool saveKv) {
  if (slot >= snapshots_.size())
    snapshots_.resize(slot + 1);
  auto &sn = snapshots_[slot];
  sn.valid = false; // Growing or filling a later bank can fail after earlier banks changed.
  if (!sn.state.buffer)
    sn.state = gpu_.alloc(state_.size, "snapshot");
  const uint64_t sliceStride = uint64_t(opt_.capacity) * kvElemBytes_;
  const uint64_t sliceBytes = uint64_t(pos_) * kvElemBytes_;
  if (saveKv && pos_ > 0) {
    reserve_snapshot_kv(sn.kv, pos_);
    if (dspark_) {
      uint64_t dNeed = dspark_->kv_snapshot_bytes(pos_);
      if (sn.dsparkKv.size < dNeed) {
        gpu_.free(sn.dsparkKv);
        sn.dsparkKv = gpu_.alloc(dNeed, "snapshot dspark kv");
      }
    }
    if (isQwen4_ && qsaLayers_ > 0) {
      uint64_t rNeed = uint64_t(qsaLayers_) * pos_ * 256u;
      uint64_t pNeed = uint64_t(qsaLayers_) * std::max<uint32_t>(1u, pos_ / 4u) * 256u;
      if (sn.qsaRawK.size < rNeed) {
        gpu_.free(sn.qsaRawK);
        sn.qsaRawK = gpu_.alloc(rNeed, "snapshot qsa raw");
      }
      if (sn.qsaPooledK.size < pNeed) {
        gpu_.free(sn.qsaPooledK);
        sn.qsaPooledK = gpu_.alloc(pNeed, "snapshot qsa pooled");
      }
    }
  }
  const uint32_t H = ck_.config().hidden;
  const uint32_t hidElems = isQwen4_ ? (ck_.config().hcCount * H) : H;
  gpu_.begin();
  gpu_.copy(state_, 0, sn.state, 0, state_.size);
  if (saveKv && pos_ > 0) {
    for (uint32_t bank = 0; bank < kv_bank_count(); ++bank) {
      const uint32_t slices = kv_bank_slices(bank);
      for (uint32_t s = 0; s < slices; ++s)
        gpu_.copy(kv_bank(bank), uint64_t(s) * sliceStride, sn.kv[bank], uint64_t(s) * sliceBytes, sliceBytes);
    }
    if (dspark_)
      dspark_->record_snapshot_kv(pos_, sn.dsparkKv);
    if (isQwen4_ && qsaLayers_ > 0) {
      const uint64_t rawStride = uint64_t(opt_.capacity) * 256u;
      const uint64_t rawBytes = uint64_t(pos_) * 256u;
      const uint64_t poolStride = uint64_t(opt_.capacity / 4u) * 256u;
      const uint64_t poolBytes = uint64_t(pos_ / 4u) * 256u;
      for (uint32_t l = 0; l < qsaLayers_; ++l) {
        gpu_.copy(qsaRawK_, uint64_t(l) * rawStride, sn.qsaRawK, uint64_t(l) * rawBytes, rawBytes);
        if (poolBytes > 0)
          gpu_.copy(qsaPooledK_, uint64_t(l) * poolStride, sn.qsaPooledK, uint64_t(l) * poolBytes, poolBytes);
      }
    }
  }
  if (mtpEnabled_ && !isInkling_ && pos_ > 0) {
    gpu_.copy(scratch_, off_["mtp_last_h"], io_, 0, uint64_t(hidElems) * 4u);
    gpu_.host_barrier();
  }
  gpu_.submit_wait();
  sn.pos = pos_;
  sn.hasKv = saveKv && pos_ > 0;
  sn.pleTokenRing[0] = pleTokenRing_[0];
  sn.pleTokenRing[1] = pleTokenRing_[1];
  sn.mropeActive = mropeActive_;
  sn.ropeDelta = ropeDelta_;
  sn.ropeCoords = mropeActive_ ? ropeCoords_ : std::vector<std::array<uint32_t, 4>>{};
  sn.logits = lastLogits_;
  if (dspark_ && pos_ > 0) {
    dspark_->save_last_taps(sn.lastHidden);
  } else if (mtpEnabled_ && pos_ > 0 && !isInkling_) {
    sn.lastHidden.resize(hidElems);
    std::memcpy(sn.lastHidden.data(), io_.map, uint64_t(hidElems) * 4u);
  } else {
    sn.lastHidden.clear();
  }
  sn.valid = true;
}

bool Model::restore(uint32_t slot) {
  if (slot >= snapshots_.size() || !snapshots_[slot].valid)
    return false;
  auto &sn = snapshots_[slot];
  const uint64_t sliceStride = uint64_t(opt_.capacity) * kvElemBytes_;
  const uint64_t sliceBytes = uint64_t(sn.pos) * kvElemBytes_;
  const uint32_t H = ck_.config().hidden;
  const uint32_t hidElems = isQwen4_ ? (ck_.config().hcCount * H) : H;
  if (sn.hasKv && sn.pos > 0)
    ensure_kv(sn.pos);
  if (!dspark_ && mtpEnabled_ && !isInkling_ && sn.lastHidden.size() == hidElems)
    std::memcpy(io_.map, sn.lastHidden.data(), uint64_t(hidElems) * 4u);
  gpu_.begin();
  gpu_.copy(sn.state, 0, state_, 0, state_.size);
  if (sn.hasKv && sn.pos > 0) {
    for (uint32_t bank = 0; bank < kv_bank_count(); ++bank) {
      const uint32_t slices = kv_bank_slices(bank);
      for (uint32_t s = 0; s < slices; ++s)
        gpu_.copy(sn.kv[bank], uint64_t(s) * sliceBytes, kv_bank(bank), uint64_t(s) * sliceStride, sliceBytes);
    }
    if (dspark_ && sn.dsparkKv.buffer)
      dspark_->record_restore_kv(sn.pos, sn.dsparkKv);
    if (isQwen4_ && qsaLayers_ > 0) {
      const uint64_t rawStride = uint64_t(opt_.capacity) * 256u;
      const uint64_t rawBytes = uint64_t(sn.pos) * 256u;
      const uint64_t poolStride = uint64_t(opt_.capacity / 4u) * 256u;
      const uint64_t poolBytes = uint64_t(sn.pos / 4u) * 256u;
      for (uint32_t l = 0; l < qsaLayers_; ++l) {
        gpu_.copy(sn.qsaRawK, uint64_t(l) * rawBytes, qsaRawK_, uint64_t(l) * rawStride, rawBytes);
        if (poolBytes > 0)
          gpu_.copy(sn.qsaPooledK, uint64_t(l) * poolBytes, qsaPooledK_, uint64_t(l) * poolStride, poolBytes);
      }
    }
  }
  if (!dspark_ && mtpEnabled_ && !isInkling_ && sn.lastHidden.size() == hidElems)
    gpu_.copy(io_, 0, scratch_, off_["mtp_last_h"], uint64_t(hidElems) * 4u);
  gpu_.submit_wait();
  if (dspark_ && !sn.lastHidden.empty())
    dspark_->load_last_taps(sn.lastHidden);
  // KV entries at positions >= sn.pos are stale but never read: attention
  // only covers [0, pos] and each step overwrites its own position.
  pos_ = sn.pos;
  pleTokenRing_[0] = sn.pleTokenRing[0];
  pleTokenRing_[1] = sn.pleTokenRing[1];
  mropeActive_ = sn.mropeActive;
  ropeDelta_ = sn.ropeDelta;
  ropeCoords_ = sn.ropeCoords;
  if (mropeActive_ && !ropeCoords_.empty() && ropePosBuf_.buffer) {
    gpu_.upload(ropePosBuf_, 0, ropeCoords_.data(), ropeCoords_.size() * 16u);
  }
  lastLogits_ = sn.logits;
  return true;
}

void Model::free_snapshot(uint32_t slot) {
  if (slot >= snapshots_.size())
    return;
  auto &sn = snapshots_[slot];
  gpu_.free(sn.state);
  for (auto &b : sn.kv) gpu_.free(b);
  sn.kv.clear();
  gpu_.free(sn.dsparkKv);
  gpu_.free(sn.qsaRawK);
  gpu_.free(sn.qsaPooledK);
  sn.logits.clear();
  sn.logits.shrink_to_fit();
  sn.lastHidden.clear();
  sn.lastHidden.shrink_to_fit();
  sn.ropeCoords.clear();
  sn.ropeCoords.shrink_to_fit();
  sn.pos = 0;
  sn.hasKv = false;
  sn.mropeActive = false;
  sn.ropeDelta = 0;
  sn.pleTokenRing[0] = -1;
  sn.pleTokenRing[1] = -1;
  sn.valid = false;
}

namespace {
struct KvSnapHeader {
  char magic[8];        // "SHFTKV01"
  uint64_t modelSize;
  uint64_t stateBytes;
  uint64_t kvBytes;
  uint32_t pos;
  uint32_t nSlices;
  uint32_t logitsCount;
  uint32_t hiddenCount; // 0 if no MTP lastHidden, else hidden_size
};
constexpr char kKvSnapMagic[8] = {'S', 'H', 'F', 'T', 'K', 'V', '0', '1'};
} // namespace

bool Model::save_snapshot(uint32_t slot, const std::filesystem::path &path) {
  if (slot >= snapshots_.size() || !snapshots_[slot].valid || snapshots_[slot].pos == 0 ||
      snapshots_[slot].mropeActive)
    return false;
  auto &sn = snapshots_[slot];
  const uint32_t nSlices = kv_slice_count();
  const uint64_t kvBytes = sn.hasKv ? uint64_t(nSlices) * sn.pos * kvElemBytes_ : 0ull;
  if (sn.hasKv && sn.kv.size() != kv_bank_count())
    return false;

  std::error_code ec;
  if (path.has_parent_path())
    std::filesystem::create_directories(path.parent_path(), ec);
  auto tmp = path;
  tmp += ".tmp";
  std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
  if (!out)
    return false;

  KvSnapHeader hdr{};
  std::memcpy(hdr.magic, kKvSnapMagic, sizeof(hdr.magic));
  hdr.modelSize = ck_.file_size();
  hdr.stateBytes = state_.size;
  hdr.kvBytes = kvBytes;
  hdr.pos = sn.pos;
  hdr.nSlices = nSlices;
  hdr.logitsCount = uint32_t(sn.logits.size());
  hdr.hiddenCount = uint32_t(sn.lastHidden.size());
  out.write(reinterpret_cast<const char *>(&hdr), sizeof(hdr));

  constexpr std::size_t kChunk = 16u << 20;
  std::vector<char> buf(kChunk);
  auto write_buf = [&](const vk::Buffer &src, uint64_t total) -> bool {
    for (uint64_t off = 0; off < total; off += kChunk) {
      std::size_t n = std::size_t(std::min<uint64_t>(kChunk, total - off));
      gpu_.download(src, off, buf.data(), n);
      out.write(buf.data(), std::streamsize(n));
      if (!out)
        return false;
    }
    return true;
  };
  // Serialize consecutive layer ranges without per-bank padding. The
  // snapshot stays compatible with a different context capacity on load.
  bool written = write_buf(sn.state, state_.size);
  for (uint32_t bank = 0; written && sn.hasKv && bank < kv_bank_count(); ++bank) {
    const uint64_t bytes = uint64_t(kv_bank_slices(bank)) * sn.pos * kvElemBytes_;
    written = sn.kv[bank].size >= bytes && write_buf(sn.kv[bank], bytes);
  }
  if (!written) {
    out.close();
    std::filesystem::remove(tmp, ec);
    return false;
  }
  if (sn.hasKv && dspark_) {
    uint64_t dsBytes = dspark_->kv_snapshot_bytes(sn.pos);
    if (sn.dsparkKv.size < dsBytes || !write_buf(sn.dsparkKv, dsBytes)) {
      out.close();
      std::filesystem::remove(tmp, ec);
      return false;
    }
  }
  if (isQwen4_ && qsaLayers_ > 0) {
    uint64_t rawBytes = uint64_t(qsaLayers_) * sn.pos * 256u;
    uint64_t poolBytes = uint64_t(qsaLayers_) * (sn.pos / 4u) * 256u;
    if (sn.hasKv &&
        (sn.qsaRawK.size < rawBytes || !write_buf(sn.qsaRawK, rawBytes) ||
         (poolBytes > 0 && (sn.qsaPooledK.size < poolBytes || !write_buf(sn.qsaPooledK, poolBytes))))) {
      out.close();
      std::filesystem::remove(tmp, ec);
      return false;
    }
    out.write(reinterpret_cast<const char *>(sn.pleTokenRing), sizeof(sn.pleTokenRing));
  }
  if (!sn.logits.empty()) {
    out.write(reinterpret_cast<const char *>(sn.logits.data()),
              std::streamsize(sn.logits.size() * sizeof(float)));
  }
  if (!sn.lastHidden.empty()) {
    out.write(reinterpret_cast<const char *>(sn.lastHidden.data()),
              std::streamsize(sn.lastHidden.size() * sizeof(float)));
  }
  out.flush();
  if (!out) {
    out.close();
    std::filesystem::remove(tmp, ec);
    return false;
  }
  out.close();
  std::filesystem::rename(tmp, path, ec);
  if (ec) {
    std::filesystem::remove(tmp, ec);
    return false;
  }
  return true;
}

bool Model::load_snapshot(uint32_t slot, const std::filesystem::path &path) {
  std::ifstream in(path, std::ios::binary);
  if (!in)
    return false;
  KvSnapHeader hdr{};
  in.read(reinterpret_cast<char *>(&hdr), sizeof(hdr));
  if (!in || std::memcmp(hdr.magic, kKvSnapMagic, sizeof(hdr.magic)) != 0)
    return false;

  const auto &c = ck_.config();
  const uint32_t nSlices = kv_slice_count();
  const uint32_t needHidden = dspark_ ? (4u * c.hidden)
                                      : ((mtpEnabled_ && !isInkling_)
                                             ? (isQwen4_ ? (c.hcCount * c.hidden) : c.hidden)
                                             : 0u);
  const bool hasKv = hdr.kvBytes != 0; // false: only the state, to restore over the KV of a longer snapshot
  const uint64_t dsBytes = (hasKv && dspark_) ? dspark_->kv_snapshot_bytes(hdr.pos) : 0ull;
  const uint64_t qsaRawBytes = (hasKv && isQwen4_ && qsaLayers_ > 0) ? (uint64_t(qsaLayers_) * hdr.pos * 256u) : 0ull;
  const uint64_t qsaPoolBytes = (hasKv && isQwen4_ && qsaLayers_ > 0) ? (uint64_t(qsaLayers_) * (hdr.pos / 4u) * 256u) : 0ull;
  const uint64_t pleRingBytes = (isQwen4_ && qsaLayers_ > 0) ? sizeof(int32_t) * 2u : 0ull;
  if (hdr.modelSize != ck_.file_size() || hdr.stateBytes != state_.size ||
      hdr.nSlices != nSlices || hdr.pos == 0 || hdr.pos >= opt_.capacity ||
      (hasKv && hdr.kvBytes != uint64_t(nSlices) * hdr.pos * kvElemBytes_) ||
      (hdr.logitsCount != 0 && hdr.logitsCount != c.vocab) ||
      hdr.hiddenCount != needHidden)
    return false;

  std::error_code ec;
  uint64_t expectedSize = sizeof(hdr) + hdr.stateBytes + hdr.kvBytes + dsBytes +
                          qsaRawBytes + qsaPoolBytes + pleRingBytes +
                          uint64_t(hdr.logitsCount) * 4 + uint64_t(hdr.hiddenCount) * 4;
  if (std::filesystem::file_size(path, ec) != expectedSize || ec)
    return false;

  if (slot >= snapshots_.size())
    snapshots_.resize(slot + 1);
  auto &sn = snapshots_[slot];
  sn.valid = false; // Growing or filling a later bank can fail after earlier banks changed.
  if (!sn.state.buffer)
    sn.state = gpu_.alloc(state_.size, "snapshot");
  if (hasKv)
    reserve_snapshot_kv(sn.kv, hdr.pos);
  if (dsBytes > 0 && sn.dsparkKv.size < dsBytes) {
    gpu_.free(sn.dsparkKv);
    sn.dsparkKv = gpu_.alloc(dsBytes, "snapshot dspark kv");
  }
  if (qsaRawBytes > 0 && sn.qsaRawK.size < qsaRawBytes) {
    gpu_.free(sn.qsaRawK);
    sn.qsaRawK = gpu_.alloc(qsaRawBytes, "snapshot qsa raw");
  }
  if (qsaPoolBytes > 0 && sn.qsaPooledK.size < qsaPoolBytes) {
    gpu_.free(sn.qsaPooledK);
    sn.qsaPooledK = gpu_.alloc(qsaPoolBytes, "snapshot qsa pooled");
  }

  constexpr std::size_t kChunk = 16u << 20;
  std::vector<char> buf(kChunk);
  auto read_buf = [&](const vk::Buffer &dst, uint64_t total) -> bool {
    for (uint64_t off = 0; off < total; off += kChunk) {
      std::size_t n = std::size_t(std::min<uint64_t>(kChunk, total - off));
      in.read(buf.data(), std::streamsize(n));
      if (!in)
        return false;
      gpu_.upload(dst, off, buf.data(), n);
    }
    return true;
  };
  if (!read_buf(sn.state, hdr.stateBytes))
    return false;
  for (uint32_t bank = 0; hasKv && bank < kv_bank_count(); ++bank)
    if (!read_buf(sn.kv[bank], uint64_t(kv_bank_slices(bank)) * hdr.pos * kvElemBytes_))
      return false;
  if (dsBytes > 0 && !read_buf(sn.dsparkKv, dsBytes))
    return false;
  if (qsaRawBytes > 0 && !read_buf(sn.qsaRawK, qsaRawBytes))
    return false;
  if (qsaPoolBytes > 0 && !read_buf(sn.qsaPooledK, qsaPoolBytes))
    return false;
  if (pleRingBytes > 0) {
    in.read(reinterpret_cast<char *>(sn.pleTokenRing), std::streamsize(pleRingBytes));
    if (!in)
      return false;
  }

  std::vector<float> logits(hdr.logitsCount);
  if (hdr.logitsCount) {
    in.read(reinterpret_cast<char *>(logits.data()), std::streamsize(hdr.logitsCount * sizeof(float)));
    if (!in)
      return false;
  }
  std::vector<float> lastHidden(hdr.hiddenCount);
  if (hdr.hiddenCount) {
    in.read(reinterpret_cast<char *>(lastHidden.data()), std::streamsize(hdr.hiddenCount * sizeof(float)));
    if (!in)
      return false;
  }
  sn.pos = hdr.pos;
  sn.hasKv = hasKv;
  sn.mropeActive = false; // the slot may have held a conversation with images
  sn.ropeDelta = 0;
  sn.ropeCoords.clear();
  sn.logits = std::move(logits);
  sn.lastHidden = std::move(lastHidden);
  sn.valid = true;
  return true;
}

void Model::U32Set(uint32_t expert) {
  // sel[0] = expert, for probes.
  gpu_.upload(scratch_, off_["sel"], &expert, 4);
}

std::vector<float> Model::step(uint32_t token, int stopAfter) {
  if (isInkling_)
    return inkling_step(token, stopAfter);
  if (isQwen4_)
    return qwen4_step(token, stopAfter);
  const auto &c = ck_.config();
  if (pos_ >= opt_.capacity)
    throw sq::Error("context capacity exhausted");
  ensure_kv(pos_ + 1);
  const uint32_t H = c.hidden;
  std::vector<float> x(H);
  embed_token(token, x.data());
  std::memcpy(io_.map, x.data(), H * 4);

  const uint64_t S = scratch_.address;
  stamps_.clear();
  gpu_.begin();
  stamp("start");
  gpu_.copy(io_, 0, scratch_, off_["x"], H * 4);
  gpu_.barrier();
  if (mtpEnabled_ && pos_ > 0 && stopAfter < 0)
    record_mtp_kv_single(S + off_["x"], S + off_["mtp_last_h"], pos_ - 1);
  uint32_t last = stopAfter >= 0 ? uint32_t(stopAfter) : c.layers - 1;
  const uint64_t traceOff = ioLogitsOff_ + uint64_t(mtpEnabled_ ? MaxVerify : 1u) * c.vocab * 4;
  for (uint32_t i = 0; i <= last; ++i) {
    uint64_t nextW = (i < last) ? addr(ck_.param_tensor(L(i + 1) + "input_norm")) : 0;
    record_layer(i, i > 0, nextW);
    if (opt_.trace)
      gpu_.copy(scratch_, off_["x"], io_, traceOff + uint64_t(i) * H * 4, H * 4);
  }
  const uint64_t logitsOff = ioLogitsOff_;
  if (stopAfter >= 0) {
    gpu_.copy(scratch_, off_["x"], io_, 0, H * 4);
  } else {
    record_head();
    if (mtpEnabled_)
      gpu_.copy(scratch_, off_["xn"], scratch_, off_["mtp_last_h"], H * 4);
    stamp("head");
  }
  gpu_.host_barrier();
  gpu_.submit_wait();
  ++pos_;

  if (opt_.timing) {
    auto ts = gpu_.read_ts(uint32_t(stamps_.size()));
    timing_.clear();
    for (std::size_t k = 1; k < stamps_.size(); ++k)
      timing_[stamps_[k]] += (ts[k] - ts[k - 1]) / 1e6;
    timing_["total"] = ts.back() / 1e6;
  }
  if (opt_.trace) {
    trace_.resize(uint64_t(last + 1) * H);
    std::memcpy(trace_.data(), static_cast<const char *>(io_.map) + traceOff, trace_.size() * 4);
  }
  if (stopAfter >= 0) {
    std::vector<float> out(H);
    std::memcpy(out.data(), io_.map, H * 4);
    return out;
  }
  std::vector<float> logits(c.vocab);
  std::memcpy(logits.data(), static_cast<const char *>(io_.map) + logitsOff, uint64_t(c.vocab) * 4);
  lastLogits_ = logits;
  return logits;
}

} // namespace eng
