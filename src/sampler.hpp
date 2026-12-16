// Token sampling on host logits: temperature, top-k, top-p, min-p, repetition
// penalty, presence penalty. temperature <= 0 is greedy (ties -> lowest id).
#pragma once
#include <array>
#include <cstdint>
#include <functional>
#include <random>
#include <span>
#include <unordered_set>
#include <utility>
#include <vector>

namespace eng {

struct SampleParams {
  float temperature = 0.0f, topP = 1.0f, minP = 0.0f, presence = 0.0f, repetition = 1.0f;
  uint32_t topK = 0;
};

struct SparseDist {
  std::vector<std::pair<uint32_t, double>> items; // (token_id, prob), normalized
};

// Which token ids may be sampled (a grammar); a null Allow* allows all. `narrow`: few tokens pass, so
// the sampler filters the whole vocabulary first; otherwise it looks among the best candidates first.
struct Allow {
  std::function<bool(uint32_t)> test;
  bool narrow = false;
  bool operator()(uint32_t tok) const { return test(tok); }
};

uint32_t sample(std::span<const float> logits, const SampleParams &p, std::mt19937_64 &rng,
                const std::unordered_set<uint32_t> &seen, const Allow *allow = nullptr);

// With `allow`, the distribution is taken over the allowed tokens only (masked first, then top-k,
// top-p and min-p over what is left); it is empty when no token of `logits` is allowed.
SparseDist sample_dist(std::span<const float> logits, std::span<const uint32_t> idMap,
                       const SampleParams &p, const std::unordered_set<uint32_t> &seen,
                       const Allow *allow = nullptr);
uint32_t draw_dist(const SparseDist &d, std::mt19937_64 &rng);
bool verify_sample(uint32_t tok, const SparseDist &q, const SparseDist &p,
                   std::mt19937_64 &rng, uint32_t &correction);

// Top-1 softmax probability of raw draft logits (lossless MTP early-exit signal).
float draft_confidence(std::span<const float> logits);
// Adaptive cumulative-confidence thresholds {stop_next, drop_d, drop_0};
// defaults {0.40, 0.15, 0.25}, override via ENGINE_SPEC_CONF ("0" disables).
std::array<float, 3> spec_conf_thresholds();

} // namespace eng
