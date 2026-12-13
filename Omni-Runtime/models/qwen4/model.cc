#include "Omni-Runtime/models/qwen4/model.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#include "Omni-Runtime/inference/model_loader/weight_loader.h"
#include "Omni-Runtime/inference/tokenizer/gguf_tokenizer_loader.h"
#include "Omni-Runtime/models/qwen4/executor.h"
#include "Omni-Runtime/models/qwen4/weight_schema.h"
#include "Omni-Runtime/utils/utils.h"

namespace omni_runtime {
namespace inference {
namespace qwen4 {

namespace {

bool IsQ8PackableDenseWeight(const std::string &name) {
  if (name == "output.weight") {
    return true;
  }
  static constexpr const char *kSuffixes[] = {
      ".attn_qkv.weight",       ".attn_gate.weight",      ".ssm_out.weight",
      ".attn_q.weight",         ".attn_output.weight",    ".ffn_gate_shexp.weight",
      ".ffn_up_shexp.weight",   ".ffn_down_shexp.weight",
  };
  for (const char *const suffix : kSuffixes) {
    const size_t suffix_len = std::strlen(suffix);
    if (name.size() >= suffix_len &&
        name.compare(name.size() - suffix_len, suffix_len, suffix) == 0) {
      return true;
    }
  }
  return false;
}

} // namespace

bool PackBf16ToQ8_0(const uint8_t *const raw_bf16, const size_t inner, const size_t rows,
                    std::vector<uint8_t> *const q8_bytes) {
  OMNI_RETURN_VAL_IF(raw_bf16 == nullptr || q8_bytes == nullptr || inner == 0U ||
                         inner % 32U != 0U || rows == 0U,
                     false);
  const size_t blocks_per_row = inner / 32U;
  q8_bytes->resize(rows * blocks_per_row * 34U);
  const auto *const bf16_ptr = reinterpret_cast<const uint16_t *>(raw_bf16);
  const unsigned int worker_count =
      rows >= 256U ? std::max(1U, std::min(16U, std::thread::hardware_concurrency())) : 1U;
  const auto pack_range = [bf16_ptr, q8_bytes, inner, blocks_per_row](const size_t row_begin,
                                                                      const size_t row_end) {
    for (size_t r = row_begin; r < row_end; ++r) {
      const uint16_t *const src_row = bf16_ptr + r * inner;
      uint8_t *const dst_row = q8_bytes->data() + r * blocks_per_row * 34U;
      for (size_t b = 0U; b < blocks_per_row; ++b) {
        float vals[32];
        float max_abs = 0.0F;
        for (size_t j = 0U; j < 32U; ++j) {
          const uint32_t bits = static_cast<uint32_t>(src_row[b * 32U + j]) << 16U;
          float v = 0.0F;
          std::memcpy(&v, &bits, sizeof(v));
          vals[j] = v;
          max_abs = std::max(max_abs, std::fabs(v));
        }
        const float scale = max_abs / 127.0F;
        const float inv_scale = scale > 0.0F ? (127.0F / max_abs) : 0.0F;
        const _Float16 half_scale = static_cast<_Float16>(scale);
        uint8_t *const blk = dst_row + b * 34U;
        std::memcpy(blk, &half_scale, sizeof(half_scale));
        auto *const qs = reinterpret_cast<int8_t *>(blk + 2U);
        for (size_t j = 0U; j < 32U; ++j) {
          const int32_t q = static_cast<int32_t>(std::lrintf(vals[j] * inv_scale));
          qs[j] = static_cast<int8_t>(std::max(-127, std::min(127, q)));
        }
      }
    }
  };
  if (worker_count == 1U) {
    pack_range(0U, rows);
    return true;
  }
  std::vector<std::thread> workers;
  workers.reserve(worker_count);
  const size_t rows_per_worker = (rows + worker_count - 1U) / worker_count;
  for (unsigned int worker = 0U; worker < worker_count; ++worker) {
    const size_t row_begin = static_cast<size_t>(worker) * rows_per_worker;
    const size_t row_end = std::min(rows, row_begin + rows_per_worker);
    if (row_begin >= row_end) {
      continue;
    }
    workers.emplace_back(pack_range, row_begin, row_end);
  }
  for (std::thread &worker : workers) {
    worker.join();
  }
  return true;
}

bool Qwen4Model::Load(const std::string &config_path) {
  ClearError();
  is_loaded_ = false;
  weights_.clear();
  dflash2_model_ = DFlash2Model{};
  backend_.reset();
  gpu_memory_bytes_ = 0U;
  model_config_ = Qwen4Config{};
  OMNI_RETURN_VAL_IF(!config_.Load(config_path), SetError(config_.error_message()));
  OMNI_RETURN_VAL_IF(
      (config_.model_name() != "qwen4_35b_a3b_nvfp4" &&
       config_.model_name() != "qwen4-35b-A3B-nvfp4" &&
       config_.model_name() != "qwen4_35b_a3b_fp8" &&
       config_.model_name() != "qwen4-35b-A3B-fp8" && config_.model_name() != "qwen4") ||
          config_.compute_type() != ModelWeightType::kBFloat16 ||
          config_.max_context_tokens() <= 0 || config_.max_context_tokens() > 1048576,
      SetError("qwen4 requires BF16 compute_dtype and a valid context size"));
  std::string graph_path;
  std::string model_path;
  std::string vision_path;
  OMNI_RETURN_VAL_IF(!config_.ResolveRelativePath(config_.graph_path(), &graph_path) ||
                         !config_.ResolveRelativePath(config_.model_path(), &model_path) ||
                         !config_.ResolveRelativePath(config_.mmproj_path(), &vision_path),
                     SetError("cannot resolve qwen4 model, mmproj or operator graph path"));
  OMNI_RETURN_VAL_IF(!graph_config_.Load(graph_path), SetError(graph_config_.error_message()));
  std::string backend_name = graph_config_.backend();
  const char *const override_backend = std::getenv("OMNI_BACKEND");
  if (override_backend != nullptr && override_backend[0] != '\0' &&
      std::string(override_backend) != "auto") {
    backend_name = override_backend;
  }
  OMNI_RETURN_VAL_IF(backend_name != "cuda" && backend_name != "opencl",
                     SetError("unsupported compute backend: " + backend_name));
  config_.set_compute_backend(backend_name);
  backend_ = backend::CreateComputeBackend(backend_name);
  OMNI_RETURN_VAL_IF(backend_ == nullptr || !backend_->InitializeCompute(),
                     SetError("compute backend is unavailable: " + backend_name));
  util::GGUFSerializer model;
  util::GGUFSerializer vision;
  OMNI_RETURN_VAL_IF(!model.Parse(model_path), SetError(model.error_message()));
  OMNI_RETURN_VAL_IF(!vision.Parse(vision_path), SetError(vision.error_message()));
  TokenizerModel tokenizer;
  GGUFTokenizerLoader tokenizer_loader;
  OMNI_RETURN_VAL_IF(!tokenizer_loader.Load(model, &tokenizer),
                     SetError(tokenizer_loader.error_message()));
  Qwen4WeightSchema schema;
  OMNI_RETURN_VAL_IF(!schema.Build(model, vision, tokenizer), SetError(schema.error_message()));
  model_config_ = schema.model_config();
  weights_ = schema.weights();
  OMNI_RETURN_VAL_IF(!processor_.Init(tokenizer), SetError(processor_.error_message()));
  OMNI_RETURN_VAL_IF(!UploadWeights(model, false) || !UploadWeights(vision, true), false);
  if (!config_.draft_model_path().empty() && backend_->kind() == backend::BackendKind::kCuda) {
    std::string draft_path;
    OMNI_RETURN_VAL_IF(!config_.ResolveRelativePath(config_.draft_model_path(), &draft_path),
                       SetError("cannot resolve draft_model_path: " + config_.draft_model_path()));
    OMNI_RETURN_VAL_IF(
        !dflash2_model_.Load(draft_path, model_config_.hidden_size, model_config_.vocabulary_size,
                             backend_, &gpu_memory_bytes_),
        SetError("failed to load DFlash2 draft model: " + dflash2_model_.error_message()));
  }
  is_loaded_ = true;
  return true;
}

bool Qwen4Model::CreateExecutor(std::unique_ptr<ModelExecutor> *const executor) const {
  OMNI_RETURN_VAL_IF_LOG(executor == nullptr || !is_loaded_, false, ERROR,
                         "Qwen4 model is not loaded or executor output is null");
  *executor = std::make_unique<Qwen4Executor>(*this);
  return true;
}

bool Qwen4Model::UploadWeights(const util::GGUFSerializer &serializer, const bool is_vision) {
  WeightLoader loader;
  for (const auto &tensor : serializer.model().tensors) {
    const auto found = weights_.find(tensor.name);
    OMNI_RETURN_VAL_IF(found == weights_.end(),
                       SetError("unregistered GGUF tensor: " + tensor.name));
    if (is_vision) {
      // Vision encoder F32 weights are converted to BF16 to match compute_dtype.
      memory::TensorPtr converted;
      OMNI_RETURN_VAL_IF(!loader.LoadTensor(serializer, tensor.name, ModelWeightType::kBFloat16,
                                            backend_, &converted),
                         SetError(loader.error_message()));
      found->second.storage = converted->buffer();
      found->second.type = util::GGUFTensorType::BFLOAT16;
    } else if (IsQ8PackableDenseWeight(tensor.name) &&
               found->second.type == util::GGUFTensorType::BFLOAT16 &&
               found->second.dimensions.size() == 2U && found->second.dimensions[0] % 256U == 0U &&
               backend_->kind() == backend::BackendKind::kCuda) {
      // Pack large BF16 dense projections (lm_head + GDN/QSA/SharedExpert) into lossless-grade
      // Q8_0 (34B / 32 elements) to nearly halve decode and speculative-verify weight bandwidth.
      const size_t inner = static_cast<size_t>(found->second.dimensions[0]);
      const size_t rows = static_cast<size_t>(found->second.dimensions[1]);
      std::vector<uint8_t> raw_bf16;
      OMNI_RETURN_VAL_IF(
          !serializer.ReadTensorBytes(tensor.name, 0U, tensor.storage_size_bytes, &raw_bf16),
          SetError("cannot read BF16 weight for Q8_0 packing: " + tensor.name));
      std::vector<uint8_t> q8_bytes;
      OMNI_RETURN_VAL_IF(!PackBf16ToQ8_0(raw_bf16.data(), inner, rows, &q8_bytes),
                         SetError("cannot pack BF16 weight to Q8_0: " + tensor.name));
      auto buffer = memory::Buffer::CreateDeviceBufferFromVector(backend_, q8_bytes);
      OMNI_RETURN_VAL_IF(buffer == nullptr, SetError("cannot upload Q8_0 weight: " + tensor.name));
      found->second.storage = std::move(buffer);
      found->second.type = util::GGUFTensorType::Q8_0;
    } else {
      OMNI_RETURN_VAL_IF(
          !loader.LoadEncoded(serializer, tensor.name, backend_, &found->second.storage),
          SetError(loader.error_message()));
    }
    gpu_memory_bytes_ += found->second.storage->size_bytes();
  }
  return true;
}

const ModelDescriptor &Qwen4Model::descriptor() const {
  static const ModelDescriptor descriptor{"qwen4", ModelTask::kTextGeneration, true};
  return descriptor;
}

const std::string &Qwen4Model::compute_backend() const {
  return config_.compute_backend();
}

} // namespace qwen4
} // namespace inference
} // namespace omni_runtime
