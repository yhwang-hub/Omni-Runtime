#include "Omni-Runtime/inference/generation/speculative_drafter.h"

#include <algorithm>
#include <cmath>

#include "Omni-Runtime/utils/utils.h"

namespace omni_runtime {
namespace inference {

namespace {

size_t NextPowerOfTwo(const size_t value) {
  size_t power = 1024U;
  while (power < value && power < (static_cast<size_t>(1U) << 20U)) {
    power <<= 1U;
  }
  return power;
}

uint64_t MixTrigram(const int32_t a, const int32_t b, const int32_t c) {
  uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(a)) * 0x9E3779B185EBCA87ULL;
  h ^= static_cast<uint64_t>(static_cast<uint32_t>(b)) * 0xC2B2AE3D27D4EB4FULL;
  h = (h ^ (h >> 30U)) * 0xBF58476D1CE4E5B9ULL;
  h ^= static_cast<uint64_t>(static_cast<uint32_t>(c)) * 0x94D049BB133111EBULL;
  h ^= h >> 31U;
  return h == 0U ? 1U : h;
}

} // namespace

PromptLookupDrafter::PromptLookupDrafter(const size_t table_capacity_slots) {
  const size_t capacity = NextPowerOfTwo(table_capacity_slots);
  table_.resize(capacity);
  mask_ = capacity - 1U;
}

void PromptLookupDrafter::Reset() {
  history_.clear();
  std::fill(table_.begin(), table_.end(), HashSlot{});
}

uint64_t PromptLookupDrafter::TrigramKeyAt(const size_t end_index) const {
  return MixTrigram(history_[end_index - 2U], history_[end_index - 1U], history_[end_index]);
}

PromptLookupDrafter::HashSlot *PromptLookupDrafter::FindSlot(const uint64_t key,
                                                             const bool is_insert) {
  size_t index = static_cast<size_t>(key) & mask_;
  for (size_t probe = 0U; probe < 16U; ++probe) {
    HashSlot &slot = table_[index];
    if (slot.key == key) {
      return &slot;
    }
    if (slot.key == 0U) {
      if (!is_insert) {
        return nullptr;
      }
      slot.key = key;
      slot.count = 0U;
      return &slot;
    }
    index = (index + 1U) & mask_;
  }
  if (!is_insert) {
    return nullptr;
  }
  HashSlot &evicted = table_[static_cast<size_t>(key) & mask_];
  evicted.key = key;
  evicted.count = 0U;
  return &evicted;
}

const PromptLookupDrafter::HashSlot *PromptLookupDrafter::FindSlotConst(const uint64_t key) const {
  size_t index = static_cast<size_t>(key) & mask_;
  for (size_t probe = 0U; probe < 16U; ++probe) {
    const HashSlot &slot = table_[index];
    if (slot.key == key) {
      return &slot;
    }
    if (slot.key == 0U) {
      return nullptr;
    }
    index = (index + 1U) & mask_;
  }
  return nullptr;
}

bool PromptLookupDrafter::Append(const int32_t *const tokens, const size_t token_count) {
  if (token_count == 0U) {
    return true;
  }
  OMNI_RETURN_VAL_IF(tokens == nullptr, false);
  history_.reserve(history_.size() + token_count);
  for (size_t index = 0U; index < token_count; ++index) {
    OMNI_RETURN_VAL_IF(!AppendToken(tokens[index]), false);
  }
  return true;
}

bool PromptLookupDrafter::AppendToken(const int32_t token) {
  history_.push_back(token);
  const size_t total = history_.size();
  if (total < static_cast<size_t>(kMinMatchLength)) {
    return true;
  }
  const size_t end_index = total - 1U;
  HashSlot *const slot = FindSlot(TrigramKeyAt(end_index), true);
  if (slot == nullptr) {
    return true;
  }
  const int32_t shift_limit = std::min<int32_t>(slot->count, kBucketWays - 1);
  for (int32_t way = shift_limit; way > 0; --way) {
    slot->positions[static_cast<size_t>(way)] = slot->positions[static_cast<size_t>(way - 1)];
  }
  slot->positions[0] = static_cast<uint32_t>(end_index);
  if (slot->count < static_cast<uint8_t>(kBucketWays)) {
    ++slot->count;
  }
  return true;
}

bool PromptLookupDrafter::Propose(const int32_t max_draft_tokens,
                                  std::vector<int32_t> *const draft_tokens,
                                  int32_t *const match_length) const {
  OMNI_RETURN_VAL_IF(draft_tokens == nullptr || match_length == nullptr, false);
  draft_tokens->clear();
  *match_length = 0;
  const size_t total = history_.size();
  if (max_draft_tokens <= 0 || total < static_cast<size_t>(kMinMatchLength + 1)) {
    return true;
  }
  const size_t tail_end = total - 1U;
  const HashSlot *const slot = FindSlotConst(TrigramKeyAt(tail_end));
  if (slot == nullptr) {
    return true;
  }
  int32_t best_match = 0;
  size_t best_end = 0U;
  for (uint8_t way = 0U; way < slot->count; ++way) {
    const size_t candidate_end = static_cast<size_t>(slot->positions[way]);
    if (candidate_end >= tail_end || candidate_end + 1U >= total) {
      continue;
    }
    int32_t matched = 0;
    const int32_t max_back =
        std::min<int32_t>(kMaxMatchLength, static_cast<int32_t>(candidate_end + 1U));
    while (matched < max_back &&
           history_[candidate_end - static_cast<size_t>(matched)] ==
               history_[tail_end - static_cast<size_t>(matched)]) {
      ++matched;
    }
    if (matched >= kMinMatchLength && matched > best_match) {
      best_match = matched;
      best_end = candidate_end;
    }
  }
  if (best_match < kMinMatchLength) {
    return true;
  }
  const size_t copy_start = best_end + 1U;
  const int32_t available =
      std::min<int32_t>(std::min(max_draft_tokens, kMaxDraftTokens),
                        static_cast<int32_t>(total - copy_start));
  if (available <= 0) {
    return true;
  }
  draft_tokens->reserve(static_cast<size_t>(available));
  for (int32_t offset = 0; offset < available; ++offset) {
    draft_tokens->push_back(history_[copy_start + static_cast<size_t>(offset)]);
  }
  *match_length = best_match;
  return true;
}

SpeculativeDraftPolicy::SpeculativeDraftPolicy() {
  Reset();
}

void SpeculativeDraftPolicy::Reset() {
  cost_ms_.fill(0.0);
  has_cost_.fill(false);
  // Conservative priors by match length: avoid wasted verifications on noisy 3-grams,
  // while immediately exploiting 4+ gram suffix matches.
  constexpr std::array<double, kMatchBuckets> kPriorRate = {0.15, 0.50, 0.72, 0.88};
  constexpr double kPriorWeight = 4.0;
  for (int32_t bucket = 0; bucket < kMatchBuckets; ++bucket) {
    accepted_ema_[static_cast<size_t>(bucket)] = kPriorRate[static_cast<size_t>(bucket)] *
                                                 kPriorWeight;
    drafted_ema_[static_cast<size_t>(bucket)] = kPriorWeight;
  }
}

int32_t SpeculativeDraftPolicy::BucketIndex(const int32_t match_length) {
  if (match_length <= 3) {
    return 0;
  }
  if (match_length <= 5) {
    return 1;
  }
  if (match_length <= 9) {
    return 2;
  }
  return 3;
}

double SpeculativeDraftPolicy::EstimateWindowMs(const int32_t window_tokens) const {
  const int32_t clamped = std::clamp(window_tokens, 1, kMaxWindowTokens);
  if (has_cost_[static_cast<size_t>(clamped)]) {
    return cost_ms_[static_cast<size_t>(clamped)];
  }
  const double base_ms = has_cost_[1] ? cost_ms_[1] : 1.0;
  // Prior shape for memory-bound decode + verify rollback overhead on GB10.
  return base_ms * (1.0 + 0.08 * static_cast<double>(clamped - 1));
}

double SpeculativeDraftPolicy::AcceptanceRate(const int32_t bucket) const {
  const double denom = drafted_ema_[static_cast<size_t>(bucket)];
  if (denom <= 0.0) {
    return 0.0;
  }
  return std::clamp(accepted_ema_[static_cast<size_t>(bucket)] / denom, 0.0, 0.98);
}

int32_t SpeculativeDraftPolicy::ChooseDraftCount(const int32_t proposed_count,
                                                 const int32_t match_length) const {
  const int32_t limit = std::min(proposed_count, PromptLookupDrafter::kMaxDraftTokens);
  if (limit <= 0 || match_length < PromptLookupDrafter::kMinMatchLength) {
    return 0;
  }
  const int32_t bucket = BucketIndex(match_length);
  const double q = AcceptanceRate(bucket);
  const double base_rate = 1.0 / EstimateWindowMs(1);
  constexpr double kRequiredMargin = 1.05;
  double best_rate = base_rate * kRequiredMargin;
  int32_t best_k = 0;
  double expected_tokens = 1.0;
  double q_power = 1.0;
  for (int32_t k = 1; k <= limit; ++k) {
    q_power *= q;
    expected_tokens += q_power;
    const double rate = expected_tokens / EstimateWindowMs(k + 1);
    if (rate > best_rate) {
      best_rate = rate;
      best_k = k;
    }
  }
  return best_k;
}

void SpeculativeDraftPolicy::ObserveStep(const int32_t window_tokens, const double elapsed_ms) {
  if (window_tokens < 1 || window_tokens > kMaxWindowTokens || elapsed_ms <= 0.0) {
    return;
  }
  const size_t idx = static_cast<size_t>(window_tokens);
  if (!has_cost_[idx]) {
    cost_ms_[idx] = elapsed_ms;
    has_cost_[idx] = true;
    return;
  }
  cost_ms_[idx] = 0.8 * cost_ms_[idx] + 0.2 * elapsed_ms;
}

void SpeculativeDraftPolicy::ObserveOutcome(const int32_t match_length, const int32_t drafted_count,
                                            const int32_t accepted_count) {
  if (drafted_count <= 0) {
    return;
  }
  const size_t bucket = static_cast<size_t>(BucketIndex(match_length));
  constexpr double kDecay = 0.85;
  accepted_ema_[bucket] =
      accepted_ema_[bucket] * kDecay + static_cast<double>(std::max(0, accepted_count));
  drafted_ema_[bucket] = drafted_ema_[bucket] * kDecay + static_cast<double>(drafted_count);
}

NeuralSpeculativePolicy::NeuralSpeculativePolicy() {
  Reset();
}

void NeuralSpeculativePolicy::Reset() {
  cost_ms_.fill(0.0);
  has_cost_.fill(false);
  // Optimistic prior (q = 0.72) so initial steps start at full block_size before adapting.
  constexpr double kPriorWeight = 4.0;
  accepted_ema_ = 0.72 * kPriorWeight;
  trials_ema_ = kPriorWeight;
  step_count_ = 0;
  consecutive_zero_accepts_ = 0;
}

double NeuralSpeculativePolicy::AcceptanceProb() const {
  if (trials_ema_ <= 0.0) {
    return 0.72;
  }
  return std::clamp(accepted_ema_ / trials_ema_, 0.05, 0.96);
}

double NeuralSpeculativePolicy::EstimateStepMs(const int32_t window_tokens) const {
  const int32_t w = std::clamp(window_tokens, 1, kMaxWindowTokens);
  if (has_cost_[static_cast<size_t>(w)]) {
    return cost_ms_[static_cast<size_t>(w)];
  }
  // Linearly interpolate between nearest observed lower and upper window sizes when available.
  int32_t lo = -1;
  int32_t hi = -1;
  for (int32_t i = w - 1; i >= 1; --i) {
    if (has_cost_[static_cast<size_t>(i)]) {
      lo = i;
      break;
    }
  }
  for (int32_t i = w + 1; i <= kMaxWindowTokens; ++i) {
    if (has_cost_[static_cast<size_t>(i)]) {
      hi = i;
      break;
    }
  }
  if (lo > 0 && hi > 0) {
    const double t = static_cast<double>(w - lo) / static_cast<double>(hi - lo);
    return cost_ms_[static_cast<size_t>(lo)] * (1.0 - t) + cost_ms_[static_cast<size_t>(hi)] * t;
  }
  // Fallback slope prior calibrated for 256-expert MoE verify on GB10:
  // relative to M=1 decode (1.0): draft (~0.26) + per-token unique-expert bandwidth (~0.14*(w-1)).
  const auto prior_factor = [](const int32_t win) -> double {
    return win <= 1 ? 1.0 : (1.26 + 0.14 * static_cast<double>(win - 1));
  };
  const int32_t anchor = lo > 0 ? lo : hi;
  if (anchor > 0) {
    return cost_ms_[static_cast<size_t>(anchor)] * (prior_factor(w) / prior_factor(anchor));
  }
  return prior_factor(w);
}

int32_t NeuralSpeculativePolicy::ChooseDraftCount(const int32_t max_draft_tokens) const {
  const int32_t limit = std::min(max_draft_tokens, PromptLookupDrafter::kMaxDraftTokens);
  if (limit <= 0) {
    return 0;
  }
  if (step_count_ < 3) {
    return limit;
  }
  const double q = AcceptanceProb();
  // If we hit repeated zero-accepts and q is very low, return 0 to trigger a short M=1 fallback.
  if (consecutive_zero_accepts_ >= 3 && q < 0.22) {
    return 0;
  }
  // Restrict neural drafting to 3 discrete buckets {2, 4, limit} to avoid cold CUDA Graph capture
  // thrashing across intermediate widths while keeping cost estimates well-sampled.
  const std::array<int32_t, 3> candidates = {std::min(limit, 2), std::min(limit, 4), limit};
  const double base_rate = 1.0 / EstimateStepMs(1);
  double best_rate = has_cost_[1] ? base_rate : 0.0;
  int32_t best_k = has_cost_[1] ? 0 : candidates[1];
  for (const int32_t k : candidates) {
    if (k <= 0) {
      continue;
    }
    double expected_tokens = 1.0;
    double q_power = 1.0;
    for (int32_t j = 1; j <= k; ++j) {
      q_power *= q;
      expected_tokens += q_power;
    }
    const double rate = expected_tokens / EstimateStepMs(k + 1);
    if (rate > best_rate) {
      best_rate = rate;
      best_k = k;
    }
  }
  return best_k;
}

void NeuralSpeculativePolicy::ObserveDecodeStep(const double elapsed_ms) {
  if (elapsed_ms <= 0.0) {
    return;
  }
  if (!has_cost_[1]) {
    cost_ms_[1] = elapsed_ms;
    has_cost_[1] = true;
  } else {
    cost_ms_[1] = 0.8 * cost_ms_[1] + 0.2 * elapsed_ms;
  }
  // Reset streak after cooldown so we re-probe speculative drafting cleanly.
  consecutive_zero_accepts_ = 0;
}

void NeuralSpeculativePolicy::ObserveSpeculativeStep(const int32_t drafted_count,
                                                     const int32_t accepted_count,
                                                     const double total_step_ms) {
  if (drafted_count <= 0) {
    return;
  }
  const int32_t clamped_acc = std::clamp(accepted_count, 0, drafted_count);
  const int32_t window = std::clamp(drafted_count + 1, 2, kMaxWindowTokens);
  if (total_step_ms > 0.0) {
    const size_t idx = static_cast<size_t>(window);
    if (!has_cost_[idx]) {
      cost_ms_[idx] = total_step_ms;
      has_cost_[idx] = true;
    } else {
      cost_ms_[idx] = 0.8 * cost_ms_[idx] + 0.2 * total_step_ms;
    }
  }
  // Unbiased geometric trial count: if accepted < drafted, we observed `accepted` successes
  // followed by 1 rejection; if accepted == drafted, all `drafted` trials succeeded.
  const int32_t trials = std::min(drafted_count, clamped_acc + 1);
  constexpr double kDecay = 0.82;
  accepted_ema_ = accepted_ema_ * kDecay + static_cast<double>(clamped_acc);
  trials_ema_ = trials_ema_ * kDecay + static_cast<double>(trials);
  ++step_count_;
  if (clamped_acc == 0) {
    ++consecutive_zero_accepts_;
  } else {
    consecutive_zero_accepts_ = 0;
  }
}

} // namespace inference
} // namespace omni_runtime
