#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace omni_runtime {
namespace inference {

class PromptLookupDrafter final {
public:
  static constexpr int32_t kMaxDraftTokens = 7;
  static constexpr int32_t kMaxVerifyTokens = kMaxDraftTokens + 1;
  static constexpr int32_t kMinMatchLength = 3;
  static constexpr int32_t kMaxMatchLength = 32;
  static constexpr int32_t kBucketWays = 4;

  explicit PromptLookupDrafter(const size_t table_capacity_slots);

  void Reset();
  bool Append(const int32_t *const tokens, const size_t token_count);
  bool AppendToken(const int32_t token);
  bool Propose(const int32_t max_draft_tokens, std::vector<int32_t> *const draft_tokens,
               int32_t *const match_length) const;

private:
  struct HashSlot final {
    uint64_t key = 0U;
    std::array<uint32_t, kBucketWays> positions = {};
    uint8_t count = 0U;
  };

  uint64_t TrigramKeyAt(const size_t end_index) const;
  HashSlot *FindSlot(const uint64_t key, const bool is_insert);
  const HashSlot *FindSlotConst(const uint64_t key) const;

  std::vector<int32_t> history_;
  std::vector<HashSlot> table_;
  size_t mask_ = 0U;
};

class SpeculativeDraftPolicy final {
public:
  static constexpr int32_t kMaxWindowTokens = PromptLookupDrafter::kMaxVerifyTokens;
  static constexpr int32_t kMatchBuckets = 4;

  SpeculativeDraftPolicy();

  void Reset();
  int32_t ChooseDraftCount(const int32_t proposed_count, const int32_t match_length) const;
  void ObserveStep(const int32_t window_tokens, const double elapsed_ms);
  void ObserveOutcome(const int32_t match_length, const int32_t drafted_count,
                      const int32_t accepted_count);

private:
  static int32_t BucketIndex(const int32_t match_length);
  double EstimateWindowMs(const int32_t window_tokens) const;
  double AcceptanceRate(const int32_t bucket) const;

  std::array<double, kMaxWindowTokens + 1> cost_ms_ = {};
  std::array<bool, kMaxWindowTokens + 1> has_cost_ = {};
  std::array<double, kMatchBuckets> accepted_ema_ = {};
  std::array<double, kMatchBuckets> drafted_ema_ = {};
};

// Cost-aware adaptive draft-length policy for neural drafters (DFlash2 / DSpine).
// Tracks unbiased per-token geometric acceptance rate q = accepted / min(k, accepted + 1)
// alongside measured step latency T(k+1) = draft_ms + verify_ms, so draft length can both
// shrink on high-entropy regimes AND recover immediately to full block_size on easy regimes.
class NeuralSpeculativePolicy final {
public:
  static constexpr int32_t kMaxWindowTokens = PromptLookupDrafter::kMaxVerifyTokens;

  NeuralSpeculativePolicy();

  void Reset();
  int32_t ChooseDraftCount(const int32_t max_draft_tokens) const;
  void ObserveDecodeStep(const double elapsed_ms);
  void ObserveSpeculativeStep(const int32_t drafted_count, const int32_t accepted_count,
                              const double total_step_ms);

private:
  double EstimateStepMs(const int32_t window_tokens) const;
  double AcceptanceProb() const;

  std::array<double, kMaxWindowTokens + 1> cost_ms_ = {};
  std::array<bool, kMaxWindowTokens + 1> has_cost_ = {};
  double accepted_ema_ = 0.0;
  double trials_ema_ = 0.0;
  int32_t step_count_ = 0;
  int32_t consecutive_zero_accepts_ = 0;
};

} // namespace inference
} // namespace omni_runtime
