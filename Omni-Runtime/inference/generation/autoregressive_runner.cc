#include "Omni-Runtime/inference/generation/autoregressive_runner.h"

#include <algorithm>

#include "Omni-Runtime/inference/common/text_stream/text_stream.h"
#include "Omni-Runtime/inference/generation/speculative_drafter.h"
#include "Omni-Runtime/utils/utils.h"

namespace omni_runtime {
namespace inference {

namespace {

bool HasStopSequence(const std::string &text, const std::vector<std::string> &stop_sequences) {
  for (const std::string &stop : stop_sequences) {
    if (!stop.empty() && text.size() >= stop.size() &&
        text.compare(text.size() - stop.size(), stop.size(), stop) == 0) {
      return true;
    }
  }
  return false;
}

bool IsThinkingBudgetExceeded(const std::string &text, const int32_t generated_tokens,
                              const int32_t thinking_budget_tokens) {
  if (thinking_budget_tokens <= 0 || generated_tokens < thinking_budget_tokens) {
    return false;
  }
  const size_t open_pos = text.find("<think>");
  if (open_pos == std::string::npos) {
    return false;
  }
  return text.find("</think>", open_pos + 7U) == std::string::npos;
}

bool EmitToken(const int32_t token, const int32_t vocabulary_size,
               const int32_t end_of_sequence_id, const int32_t end_of_text_id,
               const int32_t thinking_budget_tokens, const std::vector<std::string> &stop_sequences,
               const Tokenizer &tokenizer, TextStream *const stream, GenerationResult *const result,
               bool *const should_stop, std::string *const error_message) {
  OMNI_RETURN_VAL_IF(stream == nullptr || result == nullptr || should_stop == nullptr ||
                         error_message == nullptr,
                     false);
  OMNI_RETURN_VAL_IF(token < 0 || token >= vocabulary_size,
                     (*error_message = "sampled token ID is outside the vocabulary", false));
  result->generated_token_ids.push_back(token);
  if (token == end_of_sequence_id || token == end_of_text_id) {
    *should_stop = true;
    return true;
  }
  std::string bytes;
  OMNI_RETURN_VAL_IF(!tokenizer.Decode({token}, &bytes),
                     (*error_message = tokenizer.error_message(), false));
  OMNI_RETURN_VAL_IF(!stream->Append(bytes), (*error_message = stream->error_message(), false));
  if (IsThinkingBudgetExceeded(stream->text(), static_cast<int32_t>(result->generated_token_ids.size()),
                               thinking_budget_tokens)) {
    result->is_thinking_budget_reached = true;
    *should_stop = true;
    return true;
  }
  *should_stop = stream->is_cancelled() || HasStopSequence(stream->text(), stop_sequences);
  return true;
}

} // namespace

bool AutoregressiveRunner::Run(const GenerationRequest &request, const int32_t first_token,
                               const int32_t vocabulary_size, const int32_t end_of_sequence_id,
                               const int32_t end_of_text_id, const Tokenizer &tokenizer,
                               const DecodeStep &decode_step, GenerationResult *const result,
                               std::string *const error_message) {
  OMNI_RETURN_VAL_IF_LOG(result == nullptr || error_message == nullptr, false, ERROR,
                         "Generation outputs are null");
  OMNI_RETURN_VAL_IF_LOG(!decode_step || request.max_new_tokens <= 0 || vocabulary_size <= 0,
                         (*error_message = "invalid autoregressive inputs", false), ERROR,
                         "Invalid autoregressive inputs");
  error_message->clear();
  TextStream stream(request.stream_callback);
  int32_t token = first_token;
  bool has_natural_stop = false;
  for (int32_t index = 0; index < request.max_new_tokens; ++index) {
    bool should_stop = false;
    OMNI_RETURN_VAL_IF(!EmitToken(token, vocabulary_size, end_of_sequence_id, end_of_text_id,
                                  request.thinking_budget_tokens, request.stop_sequences, tokenizer,
                                  &stream, result, &should_stop, error_message),
                       false);
    if (should_stop) {
      has_natural_stop = true;
      break;
    }
    if (index + 1 == request.max_new_tokens) {
      break;
    }
    double elapsed_ms = 0.0;
    OMNI_RETURN_VAL_IF(!decode_step(&token, &elapsed_ms),
                       (*error_message = "decode step failed", false));
    result->decode_time_ms += elapsed_ms;
    ++result->decode_token_count;
    ++result->speculative_step_count;
  }
  OMNI_RETURN_VAL_IF(!stream.Finish(), (*error_message = stream.error_message(), false));
  result->text = stream.text();
  result->is_cancelled = stream.is_cancelled();
  result->is_truncated_by_length =
      !has_natural_stop && !result->is_cancelled &&
      static_cast<int32_t>(result->generated_token_ids.size()) >= request.max_new_tokens;
  return true;
}

bool AutoregressiveRunner::RunSpeculative(
    const GenerationRequest &request, const int32_t first_token, const int32_t vocabulary_size,
    const int32_t end_of_sequence_id, const int32_t end_of_text_id, const Tokenizer &tokenizer,
    const DecodeStep &decode_step, const VerifyStep &verify_step, const CommitStep &commit_step,
    GenerationResult *const result, std::string *const error_message) {
  return RunSpeculativeWithDrafter(request, first_token, vocabulary_size, end_of_sequence_id,
                                   end_of_text_id, tokenizer, decode_step, DraftStep{}, verify_step,
                                   commit_step, result, error_message);
}

bool AutoregressiveRunner::RunSpeculativeWithDrafter(
    const GenerationRequest &request, const int32_t first_token, const int32_t vocabulary_size,
    const int32_t end_of_sequence_id, const int32_t end_of_text_id, const Tokenizer &tokenizer,
    const DecodeStep &decode_step, const DraftStep &draft_step, const VerifyStep &verify_step,
    const CommitStep &commit_step, GenerationResult *const result, std::string *const error_message) {
  OMNI_RETURN_VAL_IF_LOG(result == nullptr || error_message == nullptr, false, ERROR,
                         "Generation outputs are null");
  if (!request.is_speculative_enabled || !verify_step || !commit_step ||
      request.max_new_tokens <= 2) {
    return Run(request, first_token, vocabulary_size, end_of_sequence_id, end_of_text_id,
               tokenizer, decode_step, result, error_message);
  }
  OMNI_RETURN_VAL_IF_LOG(!decode_step || vocabulary_size <= 0,
                         (*error_message = "invalid autoregressive inputs", false), ERROR,
                         "Invalid autoregressive inputs");
  error_message->clear();
  TextStream stream(request.stream_callback);
  const size_t table_slots =
      std::max<size_t>(4096U, (result->prompt_token_ids.size() +
                               static_cast<size_t>(request.max_new_tokens)) *
                                  2U);
  PromptLookupDrafter drafter(table_slots);
  OMNI_RETURN_VAL_IF(
      !drafter.Append(result->prompt_token_ids.data(), result->prompt_token_ids.size()),
      (*error_message = "failed to index prompt tokens for speculative decoding", false));
  SpeculativeDraftPolicy policy;
  std::vector<int32_t> drafts;
  std::vector<int32_t> verify_inputs;
  std::vector<int32_t> predictions;
  int32_t current_token = first_token;
  bool has_natural_stop = false;
  double ema_neural_accepted = 3.5;
  int32_t neural_step_count = 0;
  int32_t neural_cooldown_steps = 0;
  while (static_cast<int32_t>(result->generated_token_ids.size()) < request.max_new_tokens) {
    bool should_stop = false;
    OMNI_RETURN_VAL_IF(!EmitToken(current_token, vocabulary_size, end_of_sequence_id,
                                  end_of_text_id, request.thinking_budget_tokens,
                                  request.stop_sequences, tokenizer, &stream, result, &should_stop,
                                  error_message),
                       false);
    OMNI_RETURN_VAL_IF(!drafter.AppendToken(current_token),
                       (*error_message = "failed to append token to speculative index", false));
    const int32_t produced = static_cast<int32_t>(result->generated_token_ids.size());
    if (should_stop) {
      has_natural_stop = true;
      break;
    }
    if (produced >= request.max_new_tokens) {
      break;
    }
    const int32_t remaining = request.max_new_tokens - produced;
    const int32_t max_draft = std::min(PromptLookupDrafter::kMaxDraftTokens, remaining - 1);
    int32_t match_length = 0;
    bool is_copy_draft = false;
    double draft_ms = 0.0;
    drafts.clear();
    if (max_draft > 0) {
      OMNI_RETURN_VAL_IF(!drafter.Propose(max_draft, &drafts, &match_length),
                         (*error_message = "speculative draft proposal failed", false));
      if (draft_step) {
        if (match_length >= 8 && !drafts.empty()) {
          is_copy_draft = true;
        } else if (neural_cooldown_steps > 0) {
          drafts.clear();
          --neural_cooldown_steps;
        } else {
          drafts.clear();
          int32_t target_draft = max_draft;
          if (neural_step_count >= 4) {
            if (ema_neural_accepted < 0.65) {
              target_draft = std::min(max_draft, 2);
            } else if (ema_neural_accepted < 1.35) {
              target_draft = std::min(max_draft, 3);
            } else if (ema_neural_accepted < 2.25) {
              target_draft = std::min(max_draft, 4);
            } else if (ema_neural_accepted < 3.20) {
              target_draft = std::min(max_draft, 5);
            }
          }
          OMNI_RETURN_VAL_IF(!draft_step(current_token, target_draft, &drafts, &draft_ms),
                             (*error_message = "neural draft proposal failed", false));
          result->draft_time_ms += draft_ms;
        }
      } else {
        const int32_t chosen_drafts =
            policy.ChooseDraftCount(static_cast<int32_t>(drafts.size()), match_length);
        drafts.resize(static_cast<size_t>(std::max(0, chosen_drafts)));
        is_copy_draft = !drafts.empty();
      }
    }
    if (drafts.empty()) {
      double elapsed_ms = 0.0;
      OMNI_RETURN_VAL_IF(!decode_step(&current_token, &elapsed_ms),
                         (*error_message = "decode step failed", false));
      policy.ObserveStep(1, elapsed_ms);
      result->decode_time_ms += elapsed_ms;
      ++result->decode_token_count;
      ++result->speculative_step_count;
      continue;
    }
    const int32_t draft_count = static_cast<int32_t>(drafts.size());
    verify_inputs.clear();
    verify_inputs.reserve(static_cast<size_t>(draft_count + 1));
    verify_inputs.push_back(current_token);
    verify_inputs.insert(verify_inputs.end(), drafts.begin(), drafts.end());
    predictions.clear();
    double elapsed_ms = 0.0;
    OMNI_RETURN_VAL_IF(!verify_step(verify_inputs, &predictions, &elapsed_ms),
                       (*error_message = "speculative verification step failed", false));
    OMNI_RETURN_VAL_IF(static_cast<int32_t>(predictions.size()) != draft_count + 1,
                       (*error_message = "speculative verification output size mismatch", false));
    int32_t accepted = 0;
    while (accepted < draft_count && predictions[static_cast<size_t>(accepted)] ==
                                         drafts[static_cast<size_t>(accepted)]) {
      ++accepted;
    }
    const int32_t bonus_token = predictions[static_cast<size_t>(accepted)];
    OMNI_RETURN_VAL_IF(!commit_step(accepted + 1, bonus_token),
                       (*error_message = "speculative state commit failed", false));
    if (is_copy_draft) {
      policy.ObserveStep(draft_count + 1, elapsed_ms);
      policy.ObserveOutcome(match_length, draft_count, accepted);
    } else if (draft_step) {
      ema_neural_accepted = 0.75 * ema_neural_accepted + 0.25 * static_cast<double>(accepted);
      ++neural_step_count;
      if (neural_step_count >= 6 && ema_neural_accepted < 0.65 && accepted == 0) {
        neural_cooldown_steps = 4;
      } else if (accepted >= 2) {
        neural_cooldown_steps = 0;
      }
    }
    result->decode_time_ms += draft_ms + elapsed_ms;
    result->speculative_draft_count += draft_count;
    result->speculative_accepted_count += accepted;
    ++result->speculative_step_count;
    bool has_stopped_early = false;
    for (int32_t index = 0; index < accepted; ++index) {
      const int32_t accepted_token = drafts[static_cast<size_t>(index)];
      bool stop_here = false;
      OMNI_RETURN_VAL_IF(!EmitToken(accepted_token, vocabulary_size, end_of_sequence_id,
                                    end_of_text_id, request.thinking_budget_tokens,
                                    request.stop_sequences, tokenizer, &stream, result, &stop_here,
                                    error_message),
                         false);
      OMNI_RETURN_VAL_IF(!drafter.AppendToken(accepted_token),
                         (*error_message = "failed to append accepted token", false));
      ++result->decode_token_count;
      if (stop_here) {
        has_natural_stop = true;
        has_stopped_early = true;
        break;
      }
      if (static_cast<int32_t>(result->generated_token_ids.size()) >= request.max_new_tokens) {
        has_stopped_early = true;
        break;
      }
    }
    if (has_stopped_early) {
      break;
    }
    ++result->decode_token_count;
    current_token = bonus_token;
  }
  OMNI_RETURN_VAL_IF(!stream.Finish(), (*error_message = stream.error_message(), false));
  result->text = stream.text();
  result->is_cancelled = stream.is_cancelled();
  result->is_truncated_by_length =
      !has_natural_stop && !result->is_cancelled &&
      static_cast<int32_t>(result->generated_token_ids.size()) >= request.max_new_tokens;
  return true;
}

} // namespace inference
} // namespace omni_runtime
