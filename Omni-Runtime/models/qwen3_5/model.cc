#include "Omni-Runtime/models/qwen3_5/model.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#include "Omni-Runtime/inference/tokenizer/gguf_tokenizer_loader.h"
#include "Omni-Runtime/inference/model_loader/weight_loader.h"
#include "Omni-Runtime/models/qwen3_5/executor.h"
#include "Omni-Runtime/models/qwen3_5/weight_schema.h"
#include "Omni-Runtime/utils/utils.h"

namespace omni_runtime {
namespace inference {
namespace qwen3_5 {
namespace {

bool PackFloatOrBf16ToSoaQ8_0(const util::GGUFSerializer &serializer, const std::string &name,
                              const util::GGUFTensorType src_type, const size_t inner,
                              const size_t rows, std::vector<uint8_t> *const soa_q8_bytes) {
  OMNI_RETURN_VAL_IF(soa_q8_bytes == nullptr || inner == 0U || inner % 32U != 0U || rows == 0U,
                     false);
  if (src_type != util::GGUFTensorType::FLOAT32 && src_type != util::GGUFTensorType::BFLOAT16) {
    return false;
  }
  const size_t elem_bytes = src_type == util::GGUFTensorType::FLOAT32 ? sizeof(float)
                                                                      : sizeof(uint16_t);
  std::vector<uint8_t> raw_bytes;
  OMNI_RETURN_VAL_IF(!serializer.ReadTensorBytes(name, 0U, rows * inner * elem_bytes, &raw_bytes),
                     false);
  const size_t blocks_per_row = inner / 32U;
  const size_t row_bytes = blocks_per_row * 34U;
  soa_q8_bytes->resize(rows * row_bytes);
  const unsigned int worker_count =
      rows >= 256U ? std::max(1U, std::min(16U, std::thread::hardware_concurrency())) : 1U;
  const auto pack_range = [&](const size_t row_begin, const size_t row_end) {
    for (size_t r = row_begin; r < row_end; ++r) {
      uint8_t *const dst_row = soa_q8_bytes->data() + r * row_bytes;
      auto *const dst_qs = reinterpret_cast<int8_t *>(dst_row);
      uint8_t *const dst_scales = dst_row + inner;
      for (size_t b = 0U; b < blocks_per_row; ++b) {
        float vals[32];
        float max_abs = 0.0F;
        if (src_type == util::GGUFTensorType::FLOAT32) {
          const auto *const src_f32 =
              reinterpret_cast<const float *>(raw_bytes.data()) + r * inner + b * 32U;
          for (size_t j = 0U; j < 32U; ++j) {
            vals[j] = src_f32[j];
            max_abs = std::max(max_abs, std::fabs(vals[j]));
          }
        } else {
          const auto *const src_bf16 =
              reinterpret_cast<const uint16_t *>(raw_bytes.data()) + r * inner + b * 32U;
          for (size_t j = 0U; j < 32U; ++j) {
            const uint32_t bits = static_cast<uint32_t>(src_bf16[j]) << 16U;
            float v = 0.0F;
            std::memcpy(&v, &bits, sizeof(v));
            vals[j] = v;
            max_abs = std::max(max_abs, std::fabs(v));
          }
        }
        const float scale = max_abs / 127.0F;
        const float inv_scale = scale > 0.0F ? (127.0F / max_abs) : 0.0F;
        const _Float16 half_scale = static_cast<_Float16>(scale);
        std::memcpy(dst_scales + b * 2U, &half_scale, sizeof(half_scale));
        int8_t *const qs_blk = dst_qs + b * 32U;
        for (size_t j = 0U; j < 32U; ++j) {
          const int32_t q = static_cast<int32_t>(std::lrintf(vals[j] * inv_scale));
          qs_blk[j] = static_cast<int8_t>(std::max(-127, std::min(127, q)));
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
  for (unsigned int w = 0U; w < worker_count; ++w) {
    const size_t begin = static_cast<size_t>(w) * rows_per_worker;
    const size_t end = std::min(rows, begin + rows_per_worker);
    if (begin < end) {
      workers.emplace_back(pack_range, begin, end);
    }
  }
  for (auto &worker : workers) {
    worker.join();
  }
  return true;
}

} // namespace

bool Qwen35Model::Load(const std::string &config_path) {
  ClearError();
  is_loaded_ = false;
  is_output_weight_soa_ = false;
  weights_.clear();
  dspine_model_ = DSpineModel{};
  backend_.reset();
  gpu_memory_bytes_ = 0U;
  model_config_ = Qwen35Config{};
  OMNI_RETURN_VAL_IF(!config_.Load(config_path), SetError(config_.error_message()));
  OMNI_RETURN_VAL_IF(
      (config_.model_name() != "qwen3_8_nvfp4" && config_.model_name() != "qwen3_8_fp8" &&
       config_.model_name() != "qwen3_5" && config_.model_name() != "qwen35") ||
          (config_.compute_type() != ModelWeightType::kFloat32 &&
           config_.compute_type() != ModelWeightType::kBFloat16) ||
          config_.max_context_tokens() <= 0 || config_.max_context_tokens() > 1048576,
      SetError("qwen35 requires FP32 or BF16 activations and a valid context size"));
  std::string graph_path;
  std::string model_path;
  std::string vision_path;
  OMNI_RETURN_VAL_IF(!config_.ResolveRelativePath(config_.graph_path(), &graph_path) ||
                         !config_.ResolveRelativePath(config_.model_path(), &model_path) ||
                         !config_.ResolveRelativePath(config_.mmproj_path(), &vision_path),
                     SetError("cannot resolve model, mmproj or operator graph path"));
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
  Qwen35WeightSchema schema;
  OMNI_RETURN_VAL_IF(!schema.Build(model, vision, tokenizer), SetError(schema.error_message()));
  model_config_ = schema.model_config();
  weights_ = schema.weights();
  OMNI_RETURN_VAL_IF(!processor_.Init(tokenizer), SetError(processor_.error_message()));
  OMNI_RETURN_VAL_IF(!UploadWeights(model) || !UploadWeights(vision), false);
  if (!config_.draft_model_path().empty() && backend_->kind() == backend::BackendKind::kCuda) {
    std::string draft_path;
    OMNI_RETURN_VAL_IF(!config_.ResolveRelativePath(config_.draft_model_path(), &draft_path),
                       SetError("cannot resolve draft_model_path: " + config_.draft_model_path()));
    OMNI_RETURN_VAL_IF(!weights_.contains("output.weight"),
                       SetError("target model missing output.weight for DSpine"));
    OMNI_RETURN_VAL_IF(
        !dspine_model_.Load(draft_path, model_config_.hidden_size, model_config_.vocabulary_size,
                            model_config_.layer_count, weights_.at("output.weight"),
                            is_output_weight_soa_, backend_, &gpu_memory_bytes_),
        SetError("failed to load DSpine draft model: " + dspine_model_.error_message()));
  }
  is_loaded_ = true;
  return true;
}

bool Qwen35Model::CreateExecutor(std::unique_ptr<ModelExecutor> *const executor) const {
  OMNI_RETURN_VAL_IF_LOG(executor == nullptr || !is_loaded_, false, ERROR,
                         "Qwen3.5 model is not loaded or executor output is null");
  *executor = std::make_unique<Qwen35Executor>(*this);
  return true;
}

bool Qwen35Model::UploadWeights(const util::GGUFSerializer &serializer) {
  WeightLoader loader;
  for (const auto &tensor : serializer.model().tensors) {
    if (tensor.name.ends_with(".input_scale") || tensor.name.ends_with(".scale")) {
      continue;
    }
    const auto found = weights_.find(tensor.name);
    OMNI_RETURN_VAL_IF(found == weights_.end(),
                       SetError("unregistered GGUF tensor: " + tensor.name));
    const bool is_float_weight =
        tensor.name.ends_with(".weight_scale_inv") || tensor.name.ends_with("ssm_conv1d.weight") ||
        tensor.name.ends_with("ssm_a") || tensor.name.ends_with("ssm_a_log") ||
        tensor.name.ends_with("ssm_dt.bias") ||
        (tensor.name.ends_with("norm.weight") && !tensor.name.ends_with("ssm_norm.weight"));
    const bool is_quantized_weight =
        found->second.type == util::GGUFTensorType::FP8_E4M3 ||
        found->second.type == util::GGUFTensorType::Q8_0 ||
        found->second.type == util::GGUFTensorType::NVFP4;
    const bool is_soa_candidate =
        backend_->kind() == backend::BackendKind::kCuda &&
        tensor.name != "token_embd.weight" &&
        (found->second.type == util::GGUFTensorType::Q8_0 ||
         found->second.type == util::GGUFTensorType::NVFP4) &&
        found->second.dimensions.size() == 2U && found->second.dimensions[0] % 512U == 0U;
    const bool is_online_q8_head =
        backend_->kind() == backend::BackendKind::kCuda &&
        config_.compute_type() == ModelWeightType::kBFloat16 &&
        tensor.name == "output.weight" &&
        (found->second.type == util::GGUFTensorType::FLOAT32 ||
         found->second.type == util::GGUFTensorType::BFLOAT16) &&
        found->second.dimensions.size() == 2U && found->second.dimensions[0] % 512U == 0U;
    if (is_online_q8_head) {
      const size_t inner = static_cast<size_t>(found->second.dimensions[0]);
      const size_t rows = static_cast<size_t>(found->second.dimensions[1]);
      std::vector<uint8_t> soa_q8_bytes;
      OMNI_RETURN_VAL_IF(
          !PackFloatOrBf16ToSoaQ8_0(serializer, tensor.name, found->second.type, inner, rows,
                                    &soa_q8_bytes),
          SetError("failed to pack output.weight to SoA Q8_0"));
      auto buffer = memory::Buffer::CreateDeviceBufferFromVector(backend_, soa_q8_bytes);
      OMNI_RETURN_VAL_IF(buffer == nullptr, SetError("failed to upload SoA Q8_0 output.weight"));
      found->second.storage = std::move(buffer);
      found->second.type = util::GGUFTensorType::Q8_0;
      found->second.scale = 1.0F;
      is_output_weight_soa_ = true;
    } else if (config_.compute_type() == ModelWeightType::kBFloat16 && !is_quantized_weight &&
               !is_float_weight) {
      memory::TensorPtr converted;
      OMNI_RETURN_VAL_IF(!loader.LoadTensor(serializer, tensor.name, ModelWeightType::kBFloat16,
                                            backend_, &converted),
                         SetError(loader.error_message()));
      found->second.storage = converted->buffer();
      found->second.type = util::GGUFTensorType::BFLOAT16;
    } else if (is_soa_candidate) {
      OMNI_RETURN_VAL_IF(
          !loader.LoadEncodedSoa(serializer, tensor.name, backend_, &found->second.storage),
          SetError(loader.error_message()));
      if (tensor.name == "output.weight") {
        is_output_weight_soa_ = true;
      }
    } else {
      OMNI_RETURN_VAL_IF(
          !loader.LoadEncoded(serializer, tensor.name, backend_, &found->second.storage),
          SetError(loader.error_message()));
    }
    gpu_memory_bytes_ += found->second.storage->size_bytes();
  }
  return true;
}

const ModelDescriptor &Qwen35Model::descriptor() const {
  static const ModelDescriptor descriptor{"qwen35", ModelTask::kTextGeneration, true};
  return descriptor;
}

const std::string &Qwen35Model::compute_backend() const {
  return config_.compute_backend();
}

} // namespace qwen3_5
} // namespace inference
} // namespace omni_runtime
