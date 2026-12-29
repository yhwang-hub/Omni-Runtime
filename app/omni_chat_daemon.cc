#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "Omni-Runtime/inference/common/inference_define/inference_define.h"
#include "Omni-Runtime/inference/common/logits_eval/logits_eval_runner.h"
#include "Omni-Runtime/inference/engine/inference_engine.h"
#include "Omni-Runtime/models/alpamayo/config_define.h"
#include "Omni-Runtime/models/alpamayo/executor.h"
#include "Omni-Runtime/models/pi05/config_define.h"
#include "Omni-Runtime/models/pi05/executor.h"
#include "Omni-Runtime/utils/utils.h"

namespace omni_runtime {
namespace app {
namespace {

std::string EscapeJson(const std::string &text) {
  std::string escaped;
  escaped.reserve(text.size() + 16U);
  for (const unsigned char ch : text) {
    switch (ch) {
      case '\"':
        escaped += "\\\"";
        break;
      case '\\':
        escaped += "\\\\";
        break;
      case '\b':
        escaped += "\\b";
        break;
      case '\f':
        escaped += "\\f";
        break;
      case '\n':
        escaped += "\\n";
        break;
      case '\r':
        escaped += "\\r";
        break;
      case '\t':
        escaped += "\\t";
        break;
      default:
        if (ch < 0x20U) {
          std::ostringstream hex;
          hex << "\\u" << std::hex << std::setw(4) << std::setfill('0') << static_cast<int>(ch);
          escaped += hex.str();
        } else {
          escaped.push_back(static_cast<char>(ch));
        }
        break;
    }
  }
  return escaped;
}

class MiniJsonParser final {
public:
  explicit MiniJsonParser(const std::string &source) : source_(source) {
  }

  void SkipWhitespace() {
    while (pos_ < source_.size() &&
           (source_[pos_] == ' ' || source_[pos_] == '\t' || source_[pos_] == '\r' ||
            source_[pos_] == '\n')) {
      ++pos_;
    }
  }

  bool Consume(const char expected) {
    SkipWhitespace();
    OMNI_RETURN_VAL_IF(pos_ >= source_.size() || source_[pos_] != expected, false);
    ++pos_;
    return true;
  }

  bool Peek(char *const out) {
    OMNI_RETURN_VAL_IF(out == nullptr, false);
    SkipWhitespace();
    OMNI_RETURN_VAL_IF(pos_ >= source_.size(), false);
    *out = source_[pos_];
    return true;
  }

  bool ParseString(std::string *const out) {
    OMNI_RETURN_VAL_IF(out == nullptr || !Consume('\"'), false);
    out->clear();
    while (pos_ < source_.size()) {
      const char ch = source_[pos_];
      ++pos_;
      if (ch == '\"') {
        return true;
      }
      if (ch != '\\') {
        out->push_back(ch);
        continue;
      }
      OMNI_RETURN_VAL_IF(pos_ >= source_.size(), false);
      const char esc = source_[pos_];
      ++pos_;
      switch (esc) {
        case '\"':
          out->push_back('\"');
          break;
        case '\\':
          out->push_back('\\');
          break;
        case '/':
          out->push_back('/');
          break;
        case 'b':
          out->push_back('\b');
          break;
        case 'f':
          out->push_back('\f');
          break;
        case 'n':
          out->push_back('\n');
          break;
        case 'r':
          out->push_back('\r');
          break;
        case 't':
          out->push_back('\t');
          break;
        case 'u': {
          OMNI_RETURN_VAL_IF(pos_ + 4U > source_.size(), false);
          uint32_t codepoint = 0U;
          for (size_t i = 0U; i < 4U; ++i) {
            const char hex = source_[pos_ + i];
            codepoint <<= 4U;
            if (hex >= '0' && hex <= '9') {
              codepoint |= static_cast<uint32_t>(hex - '0');
            } else if (hex >= 'a' && hex <= 'f') {
              codepoint |= static_cast<uint32_t>(hex - 'a' + 10);
            } else if (hex >= 'A' && hex <= 'F') {
              codepoint |= static_cast<uint32_t>(hex - 'A' + 10);
            } else {
              return false;
            }
          }
          pos_ += 4U;
          if (codepoint < 0x80U) {
            out->push_back(static_cast<char>(codepoint));
          } else if (codepoint < 0x800U) {
            out->push_back(static_cast<char>(0xC0U | (codepoint >> 6U)));
            out->push_back(static_cast<char>(0x80U | (codepoint & 0x3FU)));
          } else {
            out->push_back(static_cast<char>(0xE0U | (codepoint >> 12U)));
            out->push_back(static_cast<char>(0x80U | ((codepoint >> 6U) & 0x3FU)));
            out->push_back(static_cast<char>(0x80U | (codepoint & 0x3FU)));
          }
          break;
        }
        default:
          return false;
      }
    }
    return false;
  }

  bool ParseInt32(int32_t *const out) {
    OMNI_RETURN_VAL_IF(out == nullptr, false);
    SkipWhitespace();
    const size_t start = pos_;
    if (pos_ < source_.size() && source_[pos_] == '-') {
      ++pos_;
    }
    while (pos_ < source_.size() && source_[pos_] >= '0' && source_[pos_] <= '9') {
      ++pos_;
    }
    OMNI_RETURN_VAL_IF(pos_ == start, false);
    *out = std::stoi(source_.substr(start, pos_ - start));
    return true;
  }

  bool ParseInt64(int64_t *const out) {
    OMNI_RETURN_VAL_IF(out == nullptr, false);
    SkipWhitespace();
    const size_t start = pos_;
    if (pos_ < source_.size() && source_[pos_] == '-') {
      ++pos_;
    }
    while (pos_ < source_.size() && source_[pos_] >= '0' && source_[pos_] <= '9') {
      ++pos_;
    }
    OMNI_RETURN_VAL_IF(pos_ == start, false);
    *out = std::stoll(source_.substr(start, pos_ - start));
    return true;
  }

  bool ParseUInt64(uint64_t *const out) {
    OMNI_RETURN_VAL_IF(out == nullptr, false);
    SkipWhitespace();
    const size_t start = pos_;
    while (pos_ < source_.size() && source_[pos_] >= '0' && source_[pos_] <= '9') {
      ++pos_;
    }
    OMNI_RETURN_VAL_IF(pos_ == start, false);
    *out = std::stoull(source_.substr(start, pos_ - start));
    return true;
  }

  bool ParseFloat(float *const out) {
    OMNI_RETURN_VAL_IF(out == nullptr, false);
    SkipWhitespace();
    const size_t start = pos_;
    if (pos_ < source_.size() && source_[pos_] == '-') {
      ++pos_;
    }
    while (pos_ < source_.size() &&
           ((source_[pos_] >= '0' && source_[pos_] <= '9') || source_[pos_] == '.' ||
            source_[pos_] == 'e' || source_[pos_] == 'E' || source_[pos_] == '+' ||
            source_[pos_] == '-')) {
      ++pos_;
    }
    OMNI_RETURN_VAL_IF(pos_ == start, false);
    const std::string token = source_.substr(start, pos_ - start);
    char *end = nullptr;
    const double parsed = std::strtod(token.c_str(), &end);
    OMNI_RETURN_VAL_IF(end == token.c_str() || !std::isfinite(parsed), false);
    *out = static_cast<float>(parsed);
    return true;
  }

  bool ParseBool(bool *const out) {
    OMNI_RETURN_VAL_IF(out == nullptr, false);
    SkipWhitespace();
    if (source_.compare(pos_, 4U, "true") == 0) {
      pos_ += 4U;
      *out = true;
      return true;
    }
    if (source_.compare(pos_, 5U, "false") == 0) {
      pos_ += 5U;
      *out = false;
      return true;
    }
    return false;
  }

  bool SkipValue() {
    char ch = '\0';
    OMNI_RETURN_VAL_IF(!Peek(&ch), false);
    if (ch == '\"') {
      std::string ignored;
      return ParseString(&ignored);
    }
    if (ch == '{') {
      OMNI_RETURN_VAL_IF(!Consume('{'), false);
      if (Peek(&ch) && ch == '}') {
        return Consume('}');
      }
      while (true) {
        std::string key;
        OMNI_RETURN_VAL_IF(!ParseString(&key) || !Consume(':') || !SkipValue(), false);
        OMNI_RETURN_VAL_IF(!Peek(&ch), false);
        if (ch == ',') {
          OMNI_RETURN_VAL_IF(!Consume(','), false);
          continue;
        }
        return Consume('}');
      }
    }
    if (ch == '[') {
      OMNI_RETURN_VAL_IF(!Consume('['), false);
      if (Peek(&ch) && ch == ']') {
        return Consume(']');
      }
      while (true) {
        OMNI_RETURN_VAL_IF(!SkipValue() || !Peek(&ch), false);
        if (ch == ',') {
          OMNI_RETURN_VAL_IF(!Consume(','), false);
          continue;
        }
        return Consume(']');
      }
    }
    while (pos_ < source_.size() && source_[pos_] != ',' && source_[pos_] != '}' &&
           source_[pos_] != ']' && source_[pos_] != ' ' && source_[pos_] != '\n') {
      ++pos_;
    }
    return true;
  }

private:
  const std::string &source_;
  size_t pos_ = 0U;
};

struct DaemonCommand final {
  std::string type;
  std::string id;
  inference::GenerationRequest request;
  inference::LogitsCorpusEvalConfig eval_config;
  inference::alpamayo::AlpamayoTrajectoryRequest trajectory_request;
  inference::pi05::Pi05ActionRequest action_request;
  int32_t trajectory_num_samples = 1;
};

bool ParsePi05CameraObject(MiniJsonParser *const parser,
                           inference::pi05::Pi05CameraInput *const camera) {
  OMNI_RETURN_VAL_IF(parser == nullptr || camera == nullptr || !parser->Consume('{'), false);
  char ch = '\0';
  if (parser->Peek(&ch) && ch == '}') {
    return parser->Consume('}');
  }
  while (true) {
    std::string key;
    OMNI_RETURN_VAL_IF(!parser->ParseString(&key) || !parser->Consume(':'), false);
    if (key == "name") {
      OMNI_RETURN_VAL_IF(!parser->ParseString(&camera->name), false);
    } else if (key == "path" || key == "image_path") {
      OMNI_RETURN_VAL_IF(!parser->ParseString(&camera->image_path), false);
    } else if (key == "is_active") {
      OMNI_RETURN_VAL_IF(!parser->ParseBool(&camera->is_active), false);
    } else {
      OMNI_RETURN_VAL_IF(!parser->SkipValue(), false);
    }
    OMNI_RETURN_VAL_IF(!parser->Peek(&ch), false);
    if (ch == ',') {
      OMNI_RETURN_VAL_IF(!parser->Consume(','), false);
      continue;
    }
    return parser->Consume('}');
  }
}

bool ParseFloatArray(MiniJsonParser *const parser, std::vector<float> *const out) {
  OMNI_RETURN_VAL_IF(parser == nullptr || out == nullptr || !parser->Consume('['), false);
  out->clear();
  char ch = '\0';
  if (parser->Peek(&ch) && ch == ']') {
    return parser->Consume(']');
  }
  while (true) {
    float value = 0.0F;
    OMNI_RETURN_VAL_IF(!parser->ParseFloat(&value), false);
    out->push_back(value);
    OMNI_RETURN_VAL_IF(!parser->Peek(&ch), false);
    if (ch == ',') {
      OMNI_RETURN_VAL_IF(!parser->Consume(','), false);
      continue;
    }
    return parser->Consume(']');
  }
}

bool ParseCameraFrameObject(MiniJsonParser *const parser,
                            inference::alpamayo::AlpamayoCameraFrame *const frame) {
  OMNI_RETURN_VAL_IF(parser == nullptr || frame == nullptr || !parser->Consume('{'), false);
  char ch = '\0';
  if (parser->Peek(&ch) && ch == '}') {
    return parser->Consume('}');
  }
  while (true) {
    std::string key;
    OMNI_RETURN_VAL_IF(!parser->ParseString(&key) || !parser->Consume(':'), false);
    if (key == "camera_id") {
      OMNI_RETURN_VAL_IF(!parser->ParseInt32(&frame->camera_id), false);
    } else if (key == "timestamp_us") {
      OMNI_RETURN_VAL_IF(!parser->ParseInt64(&frame->timestamp_us), false);
    } else if (key == "image_path") {
      OMNI_RETURN_VAL_IF(!parser->ParseString(&frame->image_path), false);
    } else if (key == "min_pixels") {
      OMNI_RETURN_VAL_IF(!parser->ParseInt32(&frame->min_pixels), false);
    } else if (key == "max_pixels") {
      OMNI_RETURN_VAL_IF(!parser->ParseInt32(&frame->max_pixels), false);
    } else {
      OMNI_RETURN_VAL_IF(!parser->SkipValue(), false);
    }
    OMNI_RETURN_VAL_IF(!parser->Peek(&ch), false);
    if (ch == ',') {
      OMNI_RETURN_VAL_IF(!parser->Consume(','), false);
      continue;
    }
    return parser->Consume('}');
  }
}

bool ParseEgoPoseObject(MiniJsonParser *const parser,
                        inference::alpamayo::AlpamayoEgoPose *const pose) {
  OMNI_RETURN_VAL_IF(parser == nullptr || pose == nullptr || !parser->Consume('{'), false);
  char ch = '\0';
  if (parser->Peek(&ch) && ch == '}') {
    return parser->Consume('}');
  }
  while (true) {
    std::string key;
    OMNI_RETURN_VAL_IF(!parser->ParseString(&key) || !parser->Consume(':'), false);
    if (key == "xyz") {
      std::vector<float> vals;
      OMNI_RETURN_VAL_IF(!ParseFloatArray(parser, &vals) || vals.size() != 3U, false);
      pose->xyz_m = {vals[0], vals[1], vals[2]};
    } else if (key == "rot") {
      std::vector<float> vals;
      OMNI_RETURN_VAL_IF(!ParseFloatArray(parser, &vals) || vals.size() != 9U, false);
      for (size_t i = 0U; i < 9U; ++i) {
        pose->rotation[i] = vals[i];
      }
    } else {
      OMNI_RETURN_VAL_IF(!parser->SkipValue(), false);
    }
    OMNI_RETURN_VAL_IF(!parser->Peek(&ch), false);
    if (ch == ',') {
      OMNI_RETURN_VAL_IF(!parser->Consume(','), false);
      continue;
    }
    return parser->Consume('}');
  }
}

bool ParseMessageObject(MiniJsonParser *const parser, inference::ChatMessage *const message) {
  OMNI_RETURN_VAL_IF(parser == nullptr || message == nullptr || !parser->Consume('{'), false);
  char ch = '\0';
  if (parser->Peek(&ch) && ch == '}') {
    return parser->Consume('}');
  }
  while (true) {
    std::string key;
    OMNI_RETURN_VAL_IF(!parser->ParseString(&key) || !parser->Consume(':'), false);
    if (key == "role") {
      OMNI_RETURN_VAL_IF(!parser->ParseString(&message->role), false);
    } else if (key == "content") {
      OMNI_RETURN_VAL_IF(!parser->ParseString(&message->content), false);
    } else if (key == "has_image") {
      OMNI_RETURN_VAL_IF(!parser->ParseBool(&message->has_image), false);
    } else {
      OMNI_RETURN_VAL_IF(!parser->SkipValue(), false);
    }
    OMNI_RETURN_VAL_IF(!parser->Peek(&ch), false);
    if (ch == ',') {
      OMNI_RETURN_VAL_IF(!parser->Consume(','), false);
      continue;
    }
    return parser->Consume('}');
  }
}

bool ParseCommandLine(const std::string &line, DaemonCommand *const command) {
  OMNI_RETURN_VAL_IF(command == nullptr, false);
  *command = DaemonCommand{};
  command->request.max_new_tokens = 2048;
  command->request.auto_clamp_max_new_tokens = true;
  MiniJsonParser parser(line);
  OMNI_RETURN_VAL_IF(!parser.Consume('{'), false);
  char ch = '\0';
  if (parser.Peek(&ch) && ch == '}') {
    return parser.Consume('}');
  }
  while (true) {
    std::string key;
    OMNI_RETURN_VAL_IF(!parser.ParseString(&key) || !parser.Consume(':'), false);
    if (key == "type") {
      OMNI_RETURN_VAL_IF(!parser.ParseString(&command->type), false);
    } else if (key == "id") {
      OMNI_RETURN_VAL_IF(!parser.ParseString(&command->id), false);
    } else if (key == "prompt") {
      OMNI_RETURN_VAL_IF(!parser.ParseString(&command->request.prompt), false);
    } else if (key == "assistant_prefill") {
      OMNI_RETURN_VAL_IF(!parser.ParseString(&command->request.assistant_prefill), false);
    } else if (key == "image_path") {
      OMNI_RETURN_VAL_IF(!parser.ParseString(&command->request.image_path), false);
    } else if (key == "max_new_tokens") {
      OMNI_RETURN_VAL_IF(!parser.ParseInt32(&command->request.max_new_tokens), false);
    } else if (key == "thinking_budget_tokens") {
      OMNI_RETURN_VAL_IF(!parser.ParseInt32(&command->request.thinking_budget_tokens), false);
    } else if (key == "temperature") {
      OMNI_RETURN_VAL_IF(!parser.ParseFloat(&command->request.temperature), false);
    } else if (key == "top_p") {
      OMNI_RETURN_VAL_IF(!parser.ParseFloat(&command->request.top_p), false);
    } else if (key == "top_k") {
      OMNI_RETURN_VAL_IF(!parser.ParseInt32(&command->request.top_k), false);
    } else if (key == "presence_penalty") {
      OMNI_RETURN_VAL_IF(!parser.ParseFloat(&command->request.presence_penalty), false);
    } else if (key == "seed") {
      OMNI_RETURN_VAL_IF(!parser.ParseUInt64(&command->request.seed), false);
    } else if (key == "enable_thinking") {
      OMNI_RETURN_VAL_IF(!parser.ParseBool(&command->request.enable_thinking), false);
    } else if (key == "is_speculative_enabled") {
      OMNI_RETURN_VAL_IF(!parser.ParseBool(&command->request.is_speculative_enabled), false);
    } else if (key == "enable_prefix_cache") {
      OMNI_RETURN_VAL_IF(!parser.ParseBool(&command->request.enable_prefix_cache), false);
    } else if (key == "auto_clamp_max_new_tokens") {
      OMNI_RETURN_VAL_IF(!parser.ParseBool(&command->request.auto_clamp_max_new_tokens), false);
    } else if (key == "text_file") {
      OMNI_RETURN_VAL_IF(!parser.ParseString(&command->eval_config.text_file), false);
    } else if (key == "dump_logits_path") {
      OMNI_RETURN_VAL_IF(!parser.ParseString(&command->eval_config.dump_logits_path), false);
    } else if (key == "kld_ref_path") {
      OMNI_RETURN_VAL_IF(!parser.ParseString(&command->eval_config.kld_ref_path), false);
    } else if (key == "context_size_tokens") {
      OMNI_RETURN_VAL_IF(!parser.ParseInt32(&command->eval_config.context_size_tokens), false);
    } else if (key == "stride_tokens") {
      OMNI_RETURN_VAL_IF(!parser.ParseInt32(&command->eval_config.stride_tokens), false);
    } else if (key == "max_windows") {
      OMNI_RETURN_VAL_IF(!parser.ParseInt32(&command->eval_config.max_windows), false);
    } else if (key == "bucket_size_tokens") {
      OMNI_RETURN_VAL_IF(!parser.ParseInt32(&command->eval_config.bucket_size_tokens), false);
    } else if (key == "is_full_first_window") {
      OMNI_RETURN_VAL_IF(!parser.ParseBool(&command->eval_config.is_full_first_window), false);
    } else if (key == "messages") {
      OMNI_RETURN_VAL_IF(!parser.Consume('['), false);
      if (!parser.Peek(&ch)) {
        return false;
      }
      if (ch == ']') {
        OMNI_RETURN_VAL_IF(!parser.Consume(']'), false);
      } else {
        while (true) {
          inference::ChatMessage message;
          OMNI_RETURN_VAL_IF(!ParseMessageObject(&parser, &message), false);
          command->request.messages.push_back(std::move(message));
          OMNI_RETURN_VAL_IF(!parser.Peek(&ch), false);
          if (ch == ',') {
            OMNI_RETURN_VAL_IF(!parser.Consume(','), false);
            continue;
          }
          OMNI_RETURN_VAL_IF(!parser.Consume(']'), false);
          break;
        }
      }
    } else if (key == "navigation_text") {
      OMNI_RETURN_VAL_IF(!parser.ParseString(&command->trajectory_request.navigation_text), false);
    } else if (key == "system_prompt") {
      OMNI_RETURN_VAL_IF(!parser.ParseString(&command->trajectory_request.system_prompt), false);
    } else if (key == "max_cot_tokens") {
      OMNI_RETURN_VAL_IF(!parser.ParseInt32(&command->trajectory_request.max_cot_tokens), false);
    } else if (key == "diffusion_steps") {
      OMNI_RETURN_VAL_IF(!parser.ParseInt32(&command->trajectory_request.diffusion_steps), false);
    } else if (key == "diffusion_temperature") {
      OMNI_RETURN_VAL_IF(!parser.ParseFloat(&command->trajectory_request.diffusion_temperature),
                         false);
    } else if (key == "is_deterministic_noise") {
      OMNI_RETURN_VAL_IF(!parser.ParseBool(&command->trajectory_request.is_deterministic_noise),
                         false);
    } else if (key == "num_samples") {
      OMNI_RETURN_VAL_IF(!parser.ParseInt32(&command->trajectory_num_samples), false);
    } else if (key == "camera_frames") {
      OMNI_RETURN_VAL_IF(!parser.Consume('['), false);
      if (!parser.Peek(&ch)) {
        return false;
      }
      if (ch == ']') {
        OMNI_RETURN_VAL_IF(!parser.Consume(']'), false);
      } else {
        while (true) {
          inference::alpamayo::AlpamayoCameraFrame frame;
          OMNI_RETURN_VAL_IF(!ParseCameraFrameObject(&parser, &frame), false);
          command->trajectory_request.camera_frames.push_back(std::move(frame));
          OMNI_RETURN_VAL_IF(!parser.Peek(&ch), false);
          if (ch == ',') {
            OMNI_RETURN_VAL_IF(!parser.Consume(','), false);
            continue;
          }
          OMNI_RETURN_VAL_IF(!parser.Consume(']'), false);
          break;
        }
      }
    } else if (key == "ego_history_poses") {
      OMNI_RETURN_VAL_IF(!parser.Consume('['), false);
      if (!parser.Peek(&ch)) {
        return false;
      }
      if (ch == ']') {
        OMNI_RETURN_VAL_IF(!parser.Consume(']'), false);
      } else {
        while (true) {
          inference::alpamayo::AlpamayoEgoPose pose;
          OMNI_RETURN_VAL_IF(!ParseEgoPoseObject(&parser, &pose), false);
          command->trajectory_request.ego_history_poses.push_back(std::move(pose));
          OMNI_RETURN_VAL_IF(!parser.Peek(&ch), false);
          if (ch == ',') {
            OMNI_RETURN_VAL_IF(!parser.Consume(','), false);
            continue;
          }
          OMNI_RETURN_VAL_IF(!parser.Consume(']'), false);
          break;
        }
      }
    } else if (key == "cameras") {
      OMNI_RETURN_VAL_IF(!parser.Consume('['), false);
      if (!parser.Peek(&ch)) {
        return false;
      }
      if (ch == ']') {
        OMNI_RETURN_VAL_IF(!parser.Consume(']'), false);
      } else {
        while (true) {
          inference::pi05::Pi05CameraInput camera;
          OMNI_RETURN_VAL_IF(!ParsePi05CameraObject(&parser, &camera), false);
          command->action_request.cameras.push_back(std::move(camera));
          OMNI_RETURN_VAL_IF(!parser.Peek(&ch), false);
          if (ch == ',') {
            OMNI_RETURN_VAL_IF(!parser.Consume(','), false);
            continue;
          }
          OMNI_RETURN_VAL_IF(!parser.Consume(']'), false);
          break;
        }
      }
    } else if (key == "state") {
      OMNI_RETURN_VAL_IF(!ParseFloatArray(&parser, &command->action_request.state), false);
    } else if (key == "num_inference_steps") {
      OMNI_RETURN_VAL_IF(!parser.ParseInt32(&command->action_request.num_inference_steps), false);
    } else if (key == "stop_sequences") {
      OMNI_RETURN_VAL_IF(!parser.Consume('['), false);
      if (!parser.Peek(&ch)) {
        return false;
      }
      if (ch == ']') {
        OMNI_RETURN_VAL_IF(!parser.Consume(']'), false);
      } else {
        while (true) {
          std::string stop;
          OMNI_RETURN_VAL_IF(!parser.ParseString(&stop), false);
          command->request.stop_sequences.push_back(std::move(stop));
          OMNI_RETURN_VAL_IF(!parser.Peek(&ch), false);
          if (ch == ',') {
            OMNI_RETURN_VAL_IF(!parser.Consume(','), false);
            continue;
          }
          OMNI_RETURN_VAL_IF(!parser.Consume(']'), false);
          break;
        }
      }
    } else {
      OMNI_RETURN_VAL_IF(!parser.SkipValue(), false);
    }
    OMNI_RETURN_VAL_IF(!parser.Peek(&ch), false);
    if (ch == ',') {
      OMNI_RETURN_VAL_IF(!parser.Consume(','), false);
      continue;
    }
    return parser.Consume('}');
  }
}

class ChatDaemon final {
public:
  bool Init(const std::string &config_path) {
    OMNI_RETURN_VAL_IF(!engine_.Init(config_path), false);
    return true;
  }

  const std::string &error_message() const {
    return engine_.error_message();
  }

  void Run() {
    EmitLine("{\"type\":\"ready\",\"model\":\"" +
             EscapeJson(engine_.model()->descriptor().architecture) + "\",\"backend\":\"" +
             EscapeJson(engine_.compute_backend()) + "\",\"supports_images\":" +
             (engine_.model()->descriptor().supports_images ? "true" : "false") +
             ",\"supports_actions\":" +
             (engine_.model()->descriptor().supports_actions ? "true" : "false") + "}");
    std::thread reader([this]() { ReadLoop(); });
    while (true) {
      DaemonCommand command;
      {
        std::unique_lock<std::mutex> lock(queue_mutex_);
        queue_cv_.wait(lock, [this]() { return is_eof_ || !queue_.empty(); });
        if (queue_.empty()) {
          break;
        }
        command = std::move(queue_.front());
        queue_.pop_front();
        active_id_ = command.id;
        is_cancel_requested_.store(false, std::memory_order_release);
      }
      if (command.type == "eval_logits") {
        ProcessEvalLogits(&command);
      } else if (command.type == "predict_trajectory") {
        ProcessPredictTrajectory(&command);
      } else if (command.type == "predict_action") {
        ProcessPredictAction(&command);
      } else {
        ProcessGenerate(&command);
      }
      {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        active_id_.clear();
      }
    }
    reader.join();
  }

private:
  void EmitLine(const std::string &json_line) {
    std::lock_guard<std::mutex> lock(output_mutex_);
    std::cout << json_line << '\n' << std::flush;
  }

  void ReadLoop() {
    std::string line;
    while (std::getline(std::cin, line)) {
      if (line.empty()) {
        continue;
      }
      DaemonCommand command;
      if (!ParseCommandLine(line, &command)) {
        EmitLine("{\"type\":\"error\",\"id\":\"\",\"message\":\"invalid json command\"}");
        continue;
      }
      if (command.type == "cancel") {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        if (command.id.empty() || command.id == active_id_) {
          is_cancel_requested_.store(true, std::memory_order_release);
        }
        continue;
      }
      if (command.type == "quit") {
        break;
      }
      if (command.type == "generate" || command.type == "eval_logits" ||
          command.type == "predict_trajectory" || command.type == "predict_action") {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        queue_.push_back(std::move(command));
        queue_cv_.notify_one();
      }
    }
    {
      std::lock_guard<std::mutex> lock(queue_mutex_);
      is_eof_ = true;
      is_cancel_requested_.store(true, std::memory_order_release);
    }
    queue_cv_.notify_one();
  }

  void ProcessPredictTrajectory(DaemonCommand *const command) {
    if (command == nullptr) {
      return;
    }
    const std::string request_id = command->id;
    auto *const alpamayo_exec =
        dynamic_cast<inference::alpamayo::AlpamayoExecutor *>(engine_.executor());
    if (alpamayo_exec == nullptr) {
      EmitLine("{\"type\":\"error\",\"id\":\"" + EscapeJson(request_id) +
               "\",\"message\":\"active model does not support Alpamayo trajectory prediction\"}");
      return;
    }
    auto &req = command->trajectory_request;
    req.temperature = command->request.temperature;
    req.top_p = command->request.top_p;
    req.top_k = command->request.top_k;
    req.seed = command->request.seed;
    req.stream_callback = [this](const std::string &) {
      return !is_cancel_requested_.load(std::memory_order_acquire);
    };
    const int32_t num_samples = std::max(1, std::min(16, command->trajectory_num_samples));
    std::vector<inference::alpamayo::AlpamayoTrajectoryResult> candidates;
    if (!alpamayo_exec->PredictTrajectoryMultiSample(req, num_samples, &candidates)) {
      EmitLine("{\"type\":\"error\",\"id\":\"" + EscapeJson(request_id) + "\",\"message\":\"" +
               EscapeJson(alpamayo_exec->error_message()) + "\"}");
      return;
    }
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(5) << "{\"type\":\"trajectory_done\",\"id\":\""
        << EscapeJson(request_id) << "\",\"backend\":\""
        << EscapeJson(candidates.empty() ? "" : candidates.front().backend_name)
        << "\",\"gpu_memory_bytes\":"
        << (candidates.empty() ? 0U : candidates.front().gpu_memory_bytes)
        << ",\"candidates\":[";
    for (size_t c = 0U; c < candidates.size(); ++c) {
      const auto &item = candidates[c];
      if (c > 0U) {
        oss << ",";
      }
      oss << "{\"reasoning_text\":\"" << EscapeJson(item.reasoning_text)
          << "\",\"initial_speed_mps\":" << item.initial_speed_mps
          << ",\"initial_course_rad\":" << item.initial_course_rad
          << ",\"vision_tokens\":" << item.vision_token_count
          << ",\"prefill_tokens\":" << item.prefill_token_count
          << ",\"cot_tokens\":" << item.cot_token_count
          << ",\"vision_time_ms\":" << std::setprecision(2) << item.vision_time_ms
          << ",\"prefill_time_ms\":" << item.prefill_time_ms
          << ",\"cot_decode_time_ms\":" << item.cot_decode_time_ms
          << ",\"expert_diffusion_time_ms\":" << item.expert_diffusion_time_ms
          << ",\"total_time_ms\":" << item.total_time_ms << std::setprecision(5)
          << ",\"waypoints\":[";
      for (size_t w = 0U; w < item.predicted_waypoints.size(); ++w) {
        const auto &wp = item.predicted_waypoints[w];
        if (w > 0U) {
          oss << ",";
        }
        oss << "[" << wp.xyz_m[0] << "," << wp.xyz_m[1] << "," << wp.xyz_m[2] << "]";
      }
      oss << "],\"sampled_actions\":[";
      for (size_t a = 0U; a < item.sampled_actions.size(); ++a) {
        if (a > 0U) {
          oss << ",";
        }
        oss << item.sampled_actions[a];
      }
      oss << "]}";
    }
    oss << "]}";
    EmitLine(oss.str());
  }

  void ProcessPredictAction(DaemonCommand *const command) {
    if (command == nullptr) {
      return;
    }
    const std::string request_id = command->id;
    auto *const pi05_exec = dynamic_cast<inference::pi05::Pi05Executor *>(engine_.executor());
    if (pi05_exec == nullptr) {
      EmitLine("{\"type\":\"error\",\"id\":\"" + EscapeJson(request_id) +
               "\",\"message\":\"active model is not a Pi0.5 VLA model\"}");
      return;
    }
    inference::pi05::Pi05ActionRequest req = std::move(command->action_request);
    if (req.prompt.empty()) {
      req.prompt = command->request.prompt;
    }
    req.seed = command->request.seed;
    if (req.num_inference_steps <= 0 && command->trajectory_request.diffusion_steps > 0) {
      req.num_inference_steps = command->trajectory_request.diffusion_steps;
    }
    inference::pi05::Pi05ActionResult res;
    if (!pi05_exec->PredictAction(req, &res)) {
      EmitLine("{\"type\":\"error\",\"id\":\"" + EscapeJson(request_id) + "\",\"message\":\"" +
               EscapeJson(pi05_exec->error_message()) + "\"}");
      return;
    }
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(5) << "{\"type\":\"action_done\",\"id\":\""
        << EscapeJson(request_id) << "\",\"action_horizon\":" << res.action_horizon
        << ",\"action_dim\":" << res.action_dim
        << ",\"action_effective_dim\":" << res.action_effective_dim
        << ",\"active_camera_count\":" << res.active_camera_count
        << ",\"prefix_token_count\":" << res.prefix_token_count << std::setprecision(3)
        << ",\"vision_time_ms\":" << res.vision_time_ms
        << ",\"prefill_time_ms\":" << res.prefill_time_ms
        << ",\"expert_time_ms\":" << res.expert_time_ms
        << ",\"total_time_ms\":" << res.total_time_ms << std::setprecision(5) << ",\"actions\":[";
    for (int32_t t = 0; t < res.action_horizon; ++t) {
      if (t > 0) {
        oss << ",";
      }
      oss << "[";
      const size_t row_base =
          static_cast<size_t>(t) * static_cast<size_t>(res.action_effective_dim);
      for (int32_t d = 0; d < res.action_effective_dim; ++d) {
        if (d > 0) {
          oss << ",";
        }
        oss << res.actions[row_base + static_cast<size_t>(d)];
      }
      oss << "]";
    }
    oss << "]}";
    EmitLine(oss.str());
  }

  void ProcessEvalLogits(DaemonCommand *const command) {
    if (command == nullptr) {
      return;
    }
    const std::string request_id = command->id;
    const auto progress_cb = [this, &request_id](const inference::LogitsWindowProgress &prog) {
      std::ostringstream oss;
      oss << std::fixed << std::setprecision(5) << "{\"type\":\"eval_progress\",\"id\":\""
          << EscapeJson(request_id) << "\",\"window_index\":" << prog.window_index
          << ",\"total_windows\":" << prog.total_windows
          << ",\"scored_tokens\":" << prog.scored_token_count
          << ",\"window_ppl\":" << prog.window_perplexity
          << ",\"running_ppl\":" << prog.running_perplexity
          << ",\"window_top1\":" << prog.window_top1_accuracy
          << ",\"eval_time_ms\":" << std::setprecision(2) << prog.eval_time_ms
          << ",\"has_kld\":" << (prog.has_kld ? "true" : "false")
          << ",\"running_kld_nats\":" << std::setprecision(5) << prog.running_kld_nats
          << ",\"running_top1_agreement\":" << prog.running_top1_agreement << "}";
      EmitLine(oss.str());
    };
    const auto is_cancelled = [this]() {
      return is_cancel_requested_.load(std::memory_order_acquire);
    };
    inference::LogitsCorpusEvalSummary summary;
    std::string error_message;
    if (!inference::LogitsEvalRunner::Run(&engine_, command->eval_config, progress_cb, is_cancelled,
                                          &summary, &error_message)) {
      EmitLine("{\"type\":\"error\",\"id\":\"" + EscapeJson(request_id) + "\",\"message\":\"" +
               EscapeJson(error_message) + "\"}");
      return;
    }
    std::ostringstream done;
    done << std::fixed << std::setprecision(6) << "{\"type\":\"eval_done\",\"id\":\""
         << EscapeJson(request_id) << "\",\"vocabulary_size\":" << summary.vocabulary_size
         << ",\"windows\":" << summary.window_count
         << ",\"context_size_tokens\":" << summary.context_size_tokens
         << ",\"stride_tokens\":" << summary.stride_tokens
         << ",\"scored_tokens\":" << summary.scored_token_count
         << ",\"top1_hits\":" << summary.top1_hit_count << ",\"mean_nll\":" << summary.mean_nll
         << ",\"nll_se\":" << summary.nll_se << ",\"perplexity\":" << summary.perplexity
         << ",\"perplexity_se\":" << summary.perplexity_se
         << ",\"top1_accuracy\":" << summary.top1_accuracy
         << ",\"eval_time_ms\":" << summary.eval_time_ms
         << ",\"scored_tok_per_sec\":" << summary.scored_tok_per_sec
         << ",\"has_kld\":" << (summary.has_kld ? "true" : "false")
         << ",\"kld_rows\":" << summary.kld_row_count
         << ",\"top1_matches\":" << summary.top1_match_count
         << ",\"top5_matches\":" << summary.top5_match_count
         << ",\"ref_perplexity\":" << summary.ref_perplexity
         << ",\"delta_ppl_pct\":" << summary.delta_ppl_pct
         << ",\"mean_kld_nats\":" << summary.mean_kld_nats
         << ",\"kld_p50_nats\":" << summary.kld_p50_nats
         << ",\"kld_p95_nats\":" << summary.kld_p95_nats
         << ",\"kld_p99_nats\":" << summary.kld_p99_nats
         << ",\"top1_agreement\":" << summary.top1_agreement
         << ",\"top5_agreement\":" << summary.top5_agreement
         << ",\"max_abs_logit_diff\":" << summary.max_abs_logit_diff
         << ",\"is_cancelled\":" << (summary.is_cancelled ? "true" : "false")
         << ",\"position_buckets\":[";
    for (size_t i = 0U; i < summary.position_buckets.size(); ++i) {
      const auto &b = summary.position_buckets[i];
      if (i > 0U) {
        done << ",";
      }
      done << "{\"start\":" << b.start_position << ",\"end\":" << b.end_position
           << ",\"scored_tokens\":" << b.scored_token_count << ",\"perplexity\":" << b.perplexity()
           << ",\"top1_accuracy\":" << b.top1_accuracy() << "}";
    }
    done << "]}";
    EmitLine(done.str());
  }

  void ProcessGenerate(DaemonCommand *const command) {
    if (command == nullptr) {
      return;
    }
    const std::string request_id = command->id;
    command->request.stream_callback = [this, &request_id](const std::string &chunk) {
      if (is_cancel_requested_.load(std::memory_order_acquire)) {
        return false;
      }
      EmitLine("{\"type\":\"token\",\"id\":\"" + EscapeJson(request_id) + "\",\"text\":\"" +
               EscapeJson(chunk) + "\"}");
      return !is_cancel_requested_.load(std::memory_order_acquire);
    };
    inference::GenerationResult result;
    if (!engine_.Generate(command->request, &result)) {
      EmitLine("{\"type\":\"error\",\"id\":\"" + EscapeJson(request_id) + "\",\"message\":\"" +
               EscapeJson(engine_.error_message()) + "\"}");
      return;
    }
    std::ostringstream done;
    done << std::fixed << std::setprecision(2) << "{\"type\":\"done\",\"id\":\""
         << EscapeJson(request_id) << "\",\"prefill_tokens\":" << result.prefill_token_count
         << ",\"cached_prefix_tokens\":" << result.cached_prefix_token_count
         << ",\"decode_tokens\":" << result.decode_token_count
         << ",\"vision_tokens\":" << result.vision_token_count
         << ",\"vision_time_ms\":" << result.vision_time_ms
         << ",\"prefill_time_ms\":" << result.prefill_time_ms
         << ",\"decode_time_ms\":" << result.decode_time_ms
         << ",\"draft_time_ms\":" << result.draft_time_ms
         << ",\"prefill_tps\":" << result.prefill_tokens_per_second()
         << ",\"decode_tps\":" << result.decode_tokens_per_second()
         << ",\"spec_accept_rate\":" << result.speculative_accept_rate()
         << ",\"avg_tok_per_step\":" << result.average_tokens_per_step()
         << ",\"gpu_memory_bytes\":" << result.gpu_memory_bytes
         << ",\"is_vision_cache_hit\":" << (result.is_vision_cache_hit ? "true" : "false")
         << ",\"is_truncated\":" << (result.is_truncated_by_length ? "true" : "false")
         << ",\"is_thinking_budget_reached\":"
         << (result.is_thinking_budget_reached ? "true" : "false")
         << ",\"is_cancelled\":" << (result.is_cancelled ? "true" : "false") << "}";
    EmitLine(done.str());
  }

  inference::InferenceEngine engine_;
  std::mutex queue_mutex_;
  std::mutex output_mutex_;
  std::condition_variable queue_cv_;
  std::deque<DaemonCommand> queue_;
  std::string active_id_;
  std::atomic<bool> is_cancel_requested_{false};
  bool is_eof_ = false;
};

} // namespace
} // namespace app
} // namespace omni_runtime

int main(int argc, char *argv[]) {
  std::string config_path;
  std::string max_context_tokens;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--config" && i + 1 < argc) {
      config_path = argv[i + 1];
      ++i;
    } else if (arg == "--max-context-tokens" && i + 1 < argc) {
      max_context_tokens = argv[i + 1];
      ++i;
    }
  }
  if (config_path.empty()) {
    std::cerr << "Usage: omni_chat_daemon --config <path/to/model.conf> [--max-context-tokens <N>]\n";
    return 1;
  }
  if (!max_context_tokens.empty()) {
    setenv("OMNI_MAX_CONTEXT_TOKENS", max_context_tokens.c_str(), 1);
  }
  omni_runtime::app::ChatDaemon daemon;
  if (!daemon.Init(config_path)) {
    std::cerr << "Failed to initialize Omni-Runtime daemon: " << daemon.error_message() << "\n";
    return 1;
  }
  daemon.Run();
  return 0;
}
