#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "Omni-Runtime/backend/backend.h"
#include "Omni-Runtime/gguf_serializer/gguf_serializer.h"
#include "Omni-Runtime/inference/common/inference_config/inference_config.h"
#include "Omni-Runtime/inference/inference_graph/operator_graph.h"
#include "Omni-Runtime/inference/tokenizer/tokenizer.h"
#include "Omni-Runtime/memory/buffer.h"
#include "Omni-Runtime/memory/tensor.h"
#include "Omni-Runtime/models/model.h"
#include "Omni-Runtime/models/pi05/config_define.h"

namespace omni_runtime {
namespace inference {
namespace pi05 {

class Pi05Model final : public Model {
public:
  struct AdaRmsHostWeights final {
    std::vector<float> time_mlp_in_weight;
    std::vector<float> time_mlp_in_bias;
    std::vector<float> time_mlp_out_weight;
    std::vector<float> time_mlp_out_bias;
    std::vector<std::vector<float>> attn_weights;
    std::vector<std::vector<float>> attn_biases;
    std::vector<std::vector<float>> ffn_weights;
    std::vector<std::vector<float>> ffn_biases;
    std::vector<float> output_weight;
    std::vector<float> output_bias;
  };

  // Precomputed per-step adaRMS modulation tensors stored in a single contiguous device buffer:
  // layout [num_steps, (2 * layers + 1), 3, expert_hidden] in compute_dtype.
  struct AdaRmsDeviceTable final {
    int32_t num_steps = 0;
    memory::BufferPtr buffer;
  };

  Pi05Model();
  ~Pi05Model() override = default;

  bool Load(const std::string &config_path) override;
  bool CreateExecutor(std::unique_ptr<ModelExecutor> *const executor) const override;
  const ModelDescriptor &descriptor() const override;
  const std::string &compute_backend() const override;

  bool BuildAdaRmsDeviceTable(const int32_t num_steps, AdaRmsDeviceTable *const table,
                              std::string *const error_message) const;

  const InferenceConfig &runtime_config() const;
  const Pi05ModelConfig &model_config() const;
  const OperatorGraphConfig &graph_config() const;
  const std::shared_ptr<backend::Backend> &backend() const;
  const std::unordered_map<std::string, memory::TensorPtr> &weights() const;
  const Tokenizer *tokenizer() const;
  int32_t bos_token_id() const;
  bool add_bos_token() const;
  backend::ScalarType compute_scalar_type() const;
  const AdaRmsDeviceTable &default_adarms_table() const;

private:
  bool LoadScaledTokenEmbedding(const util::GGUFSerializer &serializer);
  bool LoadAdaRmsHostWeights(const util::GGUFSerializer &serializer);

  ModelDescriptor descriptor_;
  std::string compute_backend_;
  InferenceConfig runtime_config_;
  Pi05ModelConfig model_config_;
  OperatorGraphConfig graph_config_;
  std::shared_ptr<backend::Backend> backend_;
  std::unordered_map<std::string, memory::TensorPtr> weights_;
  std::unique_ptr<Tokenizer> tokenizer_;
  int32_t bos_token_id_ = 2;
  bool add_bos_token_ = true;
  AdaRmsHostWeights adarms_host_weights_;
  AdaRmsDeviceTable default_adarms_table_;
  bool is_loaded_ = false;
};

} // namespace pi05
} // namespace inference
} // namespace omni_runtime
