#include "Omni-Runtime/models/pi05/model.h"

#include <cmath>
#include <cstring>
#include <thread>
#include <utility>

#include "Omni-Runtime/gguf_serializer/gguf_serializer.h"
#include "Omni-Runtime/inference/model_loader/weight_loader.h"
#include "Omni-Runtime/inference/tokenizer/gguf_tokenizer_loader.h"
#include "Omni-Runtime/inference/tokenizer/tokenizer_factory.h"
#include "Omni-Runtime/models/pi05/executor.h"
#include "Omni-Runtime/models/pi05/weight_schema.h"
#include "Omni-Runtime/utils/utils.h"

namespace omni_runtime {
namespace inference {
namespace pi05 {
namespace {

uint16_t FloatToBFloat16(const float value) {
  uint32_t bits = 0U;
  std::memcpy(&bits, &value, sizeof(uint32_t));
  const uint32_t rounding = 0x7FFFU + ((bits >> 16U) & 1U);
  return static_cast<uint16_t>((bits + rounding) >> 16U);
}

float BFloat16ToFloat(const uint16_t bf16) {
  const uint32_t bits = static_cast<uint32_t>(bf16) << 16U;
  float value = 0.0F;
  std::memcpy(&value, &bits, sizeof(float));
  return value;
}

uint16_t FloatToFloat16(const float value) {
  uint32_t bits = 0U;
  std::memcpy(&bits, &value, sizeof(uint32_t));
  const uint32_t sign = (bits >> 16U) & 0x8000U;
  const int32_t exp = static_cast<int32_t>((bits >> 23U) & 0xFFU) - 127 + 15;
  uint32_t mant = bits & 0x7FFFFFU;
  if (exp <= 0) {
    return static_cast<uint16_t>(sign);
  }
  if (exp >= 31) {
    return static_cast<uint16_t>(sign | 0x7C00U);
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10U) | (mant >> 13U));
}

void LinearF32(const std::vector<float> &input, const std::vector<float> &weight,
               const std::vector<float> &bias, const int32_t in_dim, const int32_t out_dim,
               std::vector<float> *const output) {
  output->resize(static_cast<size_t>(out_dim));
  for (int32_t o = 0; o < out_dim; ++o) {
    const float *const row = weight.data() + static_cast<size_t>(o) * static_cast<size_t>(in_dim);
    double acc = static_cast<double>(bias[static_cast<size_t>(o)]);
    for (int32_t i = 0; i < in_dim; ++i) {
      acc += static_cast<double>(row[i]) * static_cast<double>(input[static_cast<size_t>(i)]);
    }
    (*output)[static_cast<size_t>(o)] = static_cast<float>(acc);
  }
}

void SiluInPlace(std::vector<float> *const values) {
  for (float &v : *values) {
    v = v / (1.0F + std::exp(-v));
  }
}

bool ReadFloat32Tensor(const util::GGUFSerializer &serializer, const std::string &name,
                       std::vector<float> *const output) {
  OMNI_RETURN_VAL_IF(output == nullptr, false);
  const util::GGUFTensorInfo *const info = serializer.FindTensor(name);
  OMNI_RETURN_VAL_IF(info == nullptr, false);
  std::vector<uint8_t> raw;
  OMNI_RETURN_VAL_IF(
      !serializer.ReadTensorBytes(name, 0U, static_cast<size_t>(info->storage_size_bytes), &raw),
      false);
  if (info->type_id == static_cast<uint32_t>(util::GGUFTensorType::FLOAT32)) {
    output->resize(raw.size() / sizeof(float));
    std::memcpy(output->data(), raw.data(), raw.size());
    return true;
  }
  if (info->type_id == static_cast<uint32_t>(util::GGUFTensorType::BFLOAT16)) {
    const size_t count = raw.size() / sizeof(uint16_t);
    output->resize(count);
    const auto *const src = reinterpret_cast<const uint16_t *>(raw.data());
    for (size_t i = 0U; i < count; ++i) {
      (*output)[i] = BFloat16ToFloat(src[i]);
    }
    return true;
  }
  return false;
}

} // namespace

Pi05Model::Pi05Model() = default;

bool Pi05Model::Load(const std::string &config_path) {
  ClearError();
  is_loaded_ = false;
  weights_.clear();
  default_adarms_table_.buffer.reset();
  default_adarms_table_.num_steps = 0;

  InferenceConfig config;
  OMNI_RETURN_VAL_IF(!config.Load(config_path),
                     SetError("Failed to load Pi0.5 config: " + config.error_message()));
  OMNI_RETURN_VAL_IF(config.graph_path().empty(), SetError("Pi0.5 config is missing graph_path"));
  std::string graph_path;
  OMNI_RETURN_VAL_IF(!config.ResolveRelativePath(config.graph_path(), &graph_path),
                     SetError("Failed to resolve Pi0.5 graph_path: " + config.graph_path()));
  OMNI_RETURN_VAL_IF(!graph_config_.Load(graph_path),
                     SetError("Failed to load Pi0.5 YAML graph: " + graph_config_.error_message()));
  config.set_compute_backend(graph_config_.backend());

  std::string model_path;
  OMNI_RETURN_VAL_IF(!config.ResolveRelativePath(config.model_path(), &model_path),
                     SetError("Failed to resolve Pi0.5 model_path: " + config.model_path()));
  util::GGUFSerializer serializer;
  OMNI_RETURN_VAL_IF(!serializer.Parse(model_path),
                     SetError("Failed to parse Pi0.5 GGUF: " + serializer.error_message()));

  std::string schema_error;
  OMNI_RETURN_VAL_IF(!Pi05WeightSchema::ReadConfig(serializer, &model_config_, &schema_error),
                     SetError(schema_error));

  std::vector<Pi05WeightSchema::TensorSpec> specs;
  OMNI_RETURN_VAL_IF(!Pi05WeightSchema::BuildTensorSpecs(model_config_, &specs, &schema_error) ||
                         !Pi05WeightSchema::ValidateTensors(serializer, specs, &schema_error),
                     SetError(schema_error));

  GGUFTokenizerLoader tokenizer_loader;
  TokenizerModel tokenizer_model;
  OMNI_RETURN_VAL_IF(
      !tokenizer_loader.Load(serializer, &tokenizer_model),
      SetError("Failed to load Pi0.5 GGUF tokenizer: " + tokenizer_loader.error_message()));
  bos_token_id_ = tokenizer_model.bos_token_id >= 0 ? tokenizer_model.bos_token_id : 2;
  add_bos_token_ = tokenizer_model.add_bos_token;
  tokenizer_ = TokenizerFactory::Create(tokenizer_model.type);
  OMNI_RETURN_VAL_IF(tokenizer_ == nullptr || !tokenizer_->Init(tokenizer_model),
                     SetError("Failed to initialize Pi0.5 tokenizer: " +
                              (tokenizer_ != nullptr ? tokenizer_->error_message() : "null")));

  const std::string backend_name =
      graph_config_.backend().empty() ? "cuda" : graph_config_.backend();
  backend_ = backend::CreateComputeBackend(backend_name);
  OMNI_RETURN_VAL_IF(backend_ == nullptr || !backend_->IsAvailable(),
                     SetError("Failed to initialize Pi0.5 compute backend: " + backend_name));
  compute_backend_ = backend::BackendName(backend_->kind());

  runtime_config_ = config;
  WeightLoader loader;
  for (const Pi05WeightSchema::TensorSpec &spec : specs) {
    if (spec.name == "vlm.token_embd.weight") {
      OMNI_RETURN_VAL_IF(!LoadScaledTokenEmbedding(serializer), false);
      continue;
    }
    const ModelWeightType target_type =
        spec.is_float32_on_device ? ModelWeightType::kFloat32 : runtime_config_.compute_type();
    memory::TensorPtr tensor;
    OMNI_RETURN_VAL_IF(!loader.LoadTensor(serializer, spec.name, target_type, backend_, &tensor),
                       SetError("Failed to load Pi0.5 weight " + spec.name + ": " +
                                loader.error_message()));
    weights_.emplace(spec.name, std::move(tensor));
  }

  if (model_config_.use_adarms) {
    OMNI_RETURN_VAL_IF(!LoadAdaRmsHostWeights(serializer), false);
    std::string table_error;
    OMNI_RETURN_VAL_IF(!BuildAdaRmsDeviceTable(model_config_.num_inference_steps,
                                               &default_adarms_table_, &table_error),
                       SetError(table_error));
  }

  descriptor_.architecture = "pi05";
  descriptor_.task = ModelTask::kActionPrediction;
  descriptor_.supports_images = true;
  descriptor_.supports_actions = true;
  is_loaded_ = true;
  return true;
}

bool Pi05Model::CreateExecutor(std::unique_ptr<ModelExecutor> *const executor) const {
  OMNI_RETURN_VAL_IF(executor == nullptr, false);
  OMNI_RETURN_VAL_IF(!is_loaded_, false);
  *executor = std::make_unique<Pi05Executor>(*this);
  return *executor != nullptr;
}

const ModelDescriptor &Pi05Model::descriptor() const {
  return descriptor_;
}

const std::string &Pi05Model::compute_backend() const {
  return compute_backend_;
}

bool Pi05Model::LoadScaledTokenEmbedding(const util::GGUFSerializer &serializer) {
  const std::string name = "vlm.token_embd.weight";
  const util::GGUFTensorInfo *const info = serializer.FindTensor(name);
  OMNI_RETURN_VAL_IF(info == nullptr, SetError("Missing vlm.token_embd.weight"));
  std::vector<uint8_t> raw;
  OMNI_RETURN_VAL_IF(
      !serializer.ReadTensorBytes(name, 0U, static_cast<size_t>(info->storage_size_bytes), &raw),
      SetError("Failed to read vlm.token_embd.weight"));

  // PaliGemma scales text token embeddings by sqrt(hidden_size) while keeping vision tokens unscaled.
  const float scale = std::sqrt(static_cast<float>(model_config_.vlm.hidden_size));
  const size_t total = static_cast<size_t>(model_config_.vocabulary_size) *
                       static_cast<size_t>(model_config_.vlm.hidden_size);
  const backend::ScalarType dtype = compute_scalar_type();
  const size_t elem_bytes = dtype == backend::ScalarType::kFloat32 ? sizeof(float) : sizeof(uint16_t);
  std::vector<uint8_t> scaled_bytes(total * elem_bytes);

  const unsigned int num_threads = std::max(1U, std::min(16U, std::thread::hardware_concurrency()));
  std::vector<std::thread> workers;
  workers.reserve(num_threads);
  const size_t chunk = (total + num_threads - 1U) / num_threads;
  for (unsigned int t = 0U; t < num_threads; ++t) {
    const size_t begin = static_cast<size_t>(t) * chunk;
    const size_t end = std::min(total, begin + chunk);
    if (begin >= end) {
      break;
    }
    workers.emplace_back([begin, end, scale, dtype, info, &raw, &scaled_bytes]() {
      for (size_t i = begin; i < end; ++i) {
        float val = 0.0F;
        if (info->type_id == static_cast<uint32_t>(util::GGUFTensorType::BFLOAT16)) {
          val = BFloat16ToFloat(reinterpret_cast<const uint16_t *>(raw.data())[i]);
        } else {
          val = reinterpret_cast<const float *>(raw.data())[i];
        }
        val *= scale;
        if (dtype == backend::ScalarType::kBFloat16) {
          reinterpret_cast<uint16_t *>(scaled_bytes.data())[i] = FloatToBFloat16(val);
        } else if (dtype == backend::ScalarType::kFloat16) {
          reinterpret_cast<uint16_t *>(scaled_bytes.data())[i] = FloatToFloat16(val);
        } else {
          reinterpret_cast<float *>(scaled_bytes.data())[i] = val;
        }
      }
    });
  }
  for (std::thread &worker : workers) {
    worker.join();
  }

  const memory::DataType mem_dtype =
      dtype == backend::ScalarType::kBFloat16
          ? memory::DataType::kBFloat16
          : (dtype == backend::ScalarType::kFloat16 ? memory::DataType::kFloat16
                                                    : memory::DataType::kFloat32);
  auto tensor = memory::Tensor::Create(
      backend_,
      {static_cast<size_t>(model_config_.vocabulary_size),
       static_cast<size_t>(model_config_.vlm.hidden_size)},
      mem_dtype, backend::MemoryKind::kDevice);
  OMNI_RETURN_VAL_IF(tensor == nullptr || !tensor->buffer()->CopyFromHost(scaled_bytes.data(),
                                                                          scaled_bytes.size()),
                     SetError("Failed to upload scaled vlm.token_embd.weight"));
  weights_.emplace(name, std::move(tensor));
  return true;
}

bool Pi05Model::LoadAdaRmsHostWeights(const util::GGUFSerializer &serializer) {
  OMNI_RETURN_VAL_IF(
      !ReadFloat32Tensor(serializer, "expert.time_mlp_in.weight",
                         &adarms_host_weights_.time_mlp_in_weight) ||
          !ReadFloat32Tensor(serializer, "expert.time_mlp_in.bias",
                             &adarms_host_weights_.time_mlp_in_bias) ||
          !ReadFloat32Tensor(serializer, "expert.time_mlp_out.weight",
                             &adarms_host_weights_.time_mlp_out_weight) ||
          !ReadFloat32Tensor(serializer, "expert.time_mlp_out.bias",
                             &adarms_host_weights_.time_mlp_out_bias) ||
          !ReadFloat32Tensor(serializer, "expert.output_adarms.weight",
                             &adarms_host_weights_.output_weight) ||
          !ReadFloat32Tensor(serializer, "expert.output_adarms.bias",
                             &adarms_host_weights_.output_bias),
      SetError("Missing Pi0.5 expert time_mlp or output_adarms tensors"));

  const int32_t layers = model_config_.expert.layer_count;
  adarms_host_weights_.attn_weights.resize(static_cast<size_t>(layers));
  adarms_host_weights_.attn_biases.resize(static_cast<size_t>(layers));
  adarms_host_weights_.ffn_weights.resize(static_cast<size_t>(layers));
  adarms_host_weights_.ffn_biases.resize(static_cast<size_t>(layers));
  for (int32_t l = 0; l < layers; ++l) {
    const std::string p = "expert.blk." + std::to_string(l) + ".";
    OMNI_RETURN_VAL_IF(
        !ReadFloat32Tensor(serializer, p + "attn_adarms.weight",
                           &adarms_host_weights_.attn_weights[static_cast<size_t>(l)]) ||
            !ReadFloat32Tensor(serializer, p + "attn_adarms.bias",
                               &adarms_host_weights_.attn_biases[static_cast<size_t>(l)]) ||
            !ReadFloat32Tensor(serializer, p + "ffn_adarms.weight",
                               &adarms_host_weights_.ffn_weights[static_cast<size_t>(l)]) ||
            !ReadFloat32Tensor(serializer, p + "ffn_adarms.bias",
                               &adarms_host_weights_.ffn_biases[static_cast<size_t>(l)]),
        SetError("Missing Pi0.5 expert adaRMS tensor at layer " + std::to_string(l)));
  }
  return true;
}

bool Pi05Model::BuildAdaRmsDeviceTable(const int32_t num_steps, AdaRmsDeviceTable *const table,
                                       std::string *const error_message) const {
  OMNI_RETURN_VAL_IF(table == nullptr, false);
  OMNI_RETURN_VAL_IF(num_steps <= 0 || num_steps > 100, false);

  const int32_t hidden = model_config_.expert.hidden_size;
  const int32_t half_dim = hidden / 2;
  const int32_t layers = model_config_.expert.layer_count;
  const int32_t blocks_per_step = 2 * layers + 1;
  const int32_t mod_dim = 3 * hidden;
  const size_t total_elements = static_cast<size_t>(num_steps) *
                                static_cast<size_t>(blocks_per_step) * static_cast<size_t>(mod_dim);

  std::vector<float> host_f32(total_elements);
  constexpr double kTwoPi = 6.283185307179586476925286766559;
  const double min_p = static_cast<double>(model_config_.min_period_s);
  const double max_p = static_cast<double>(model_config_.max_period_s);
  const double ratio = max_p / min_p;
  const double dt = -1.0 / static_cast<double>(num_steps);

  for (int32_t step = 0; step < num_steps; ++step) {
    const double t = 1.0 + static_cast<double>(step) * dt;
    std::vector<float> sin_emb(static_cast<size_t>(hidden));
    for (int32_t j = 0; j < half_dim; ++j) {
      const double frac =
          half_dim > 1 ? static_cast<double>(j) / static_cast<double>(half_dim - 1) : 0.0;
      const double period = min_p * std::pow(ratio, frac);
      const double angle = (kTwoPi / period) * t;
      sin_emb[static_cast<size_t>(j)] = static_cast<float>(std::sin(angle));
      sin_emb[static_cast<size_t>(half_dim + j)] = static_cast<float>(std::cos(angle));
    }
    std::vector<float> cond;
    std::vector<float> cond_out;
    LinearF32(sin_emb, adarms_host_weights_.time_mlp_in_weight,
              adarms_host_weights_.time_mlp_in_bias, hidden, hidden, &cond);
    SiluInPlace(&cond);
    LinearF32(cond, adarms_host_weights_.time_mlp_out_weight,
              adarms_host_weights_.time_mlp_out_bias, hidden, hidden, &cond_out);
    SiluInPlace(&cond_out);

    const size_t step_base =
        static_cast<size_t>(step) * static_cast<size_t>(blocks_per_step) * static_cast<size_t>(mod_dim);
    std::vector<float> mod;
    for (int32_t l = 0; l < layers; ++l) {
      LinearF32(cond_out, adarms_host_weights_.attn_weights[static_cast<size_t>(l)],
                adarms_host_weights_.attn_biases[static_cast<size_t>(l)], hidden, mod_dim, &mod);
      std::memcpy(host_f32.data() + step_base +
                      static_cast<size_t>(2 * l) * static_cast<size_t>(mod_dim),
                  mod.data(), static_cast<size_t>(mod_dim) * sizeof(float));

      LinearF32(cond_out, adarms_host_weights_.ffn_weights[static_cast<size_t>(l)],
                adarms_host_weights_.ffn_biases[static_cast<size_t>(l)], hidden, mod_dim, &mod);
      std::memcpy(host_f32.data() + step_base +
                      static_cast<size_t>(2 * l + 1) * static_cast<size_t>(mod_dim),
                  mod.data(), static_cast<size_t>(mod_dim) * sizeof(float));
    }
    LinearF32(cond_out, adarms_host_weights_.output_weight, adarms_host_weights_.output_bias,
              hidden, mod_dim, &mod);
    std::memcpy(host_f32.data() + step_base +
                    static_cast<size_t>(2 * layers) * static_cast<size_t>(mod_dim),
                mod.data(), static_cast<size_t>(mod_dim) * sizeof(float));
  }

  const backend::ScalarType dtype = compute_scalar_type();
  const size_t elem_bytes = dtype == backend::ScalarType::kFloat32 ? sizeof(float) : sizeof(uint16_t);
  std::vector<uint8_t> packed(total_elements * elem_bytes);
  if (dtype == backend::ScalarType::kBFloat16) {
    auto *const dst = reinterpret_cast<uint16_t *>(packed.data());
    for (size_t i = 0U; i < total_elements; ++i) {
      dst[i] = FloatToBFloat16(host_f32[i]);
    }
  } else if (dtype == backend::ScalarType::kFloat16) {
    auto *const dst = reinterpret_cast<uint16_t *>(packed.data());
    for (size_t i = 0U; i < total_elements; ++i) {
      dst[i] = FloatToFloat16(host_f32[i]);
    }
  } else {
    std::memcpy(packed.data(), host_f32.data(), packed.size());
  }

  auto dev_buf = memory::Buffer::CreateDeviceBuffer<uint8_t>(backend_, packed.size());
  if (dev_buf == nullptr || !dev_buf->CopyFromHost(packed.data(), packed.size())) {
    if (error_message != nullptr) {
      *error_message = "Failed to upload precomputed Pi0.5 adaRMS device table";
    }
    return false;
  }
  table->num_steps = num_steps;
  table->buffer = std::move(dev_buf);
  return true;
}

const InferenceConfig &Pi05Model::runtime_config() const {
  return runtime_config_;
}

const Pi05ModelConfig &Pi05Model::model_config() const {
  return model_config_;
}

const OperatorGraphConfig &Pi05Model::graph_config() const {
  return graph_config_;
}

const std::shared_ptr<backend::Backend> &Pi05Model::backend() const {
  return backend_;
}

const std::unordered_map<std::string, memory::TensorPtr> &Pi05Model::weights() const {
  return weights_;
}

const Tokenizer *Pi05Model::tokenizer() const {
  return tokenizer_.get();
}

int32_t Pi05Model::bos_token_id() const {
  return bos_token_id_;
}

bool Pi05Model::add_bos_token() const {
  return add_bos_token_;
}

backend::ScalarType Pi05Model::compute_scalar_type() const {
  if (runtime_config_.compute_type() == ModelWeightType::kFloat32) {
    return backend::ScalarType::kFloat32;
  }
  if (runtime_config_.compute_type() == ModelWeightType::kFloat16) {
    return backend::ScalarType::kFloat16;
  }
  return backend::ScalarType::kBFloat16;
}

const Pi05Model::AdaRmsDeviceTable &Pi05Model::default_adarms_table() const {
  return default_adarms_table_;
}

} // namespace pi05
} // namespace inference
} // namespace omni_runtime
