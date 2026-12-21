#include "Omni-Runtime/models/alpamayo/model.h"

#include <memory>
#include <string>

#include "Omni-Runtime/gguf_serializer/gguf_serializer.h"
#include "Omni-Runtime/inference/model_loader/weight_loader.h"
#include "Omni-Runtime/models/alpamayo/executor.h"
#include "Omni-Runtime/models/alpamayo/weight_schema.h"
#include "Omni-Runtime/utils/utils.h"

namespace omni_runtime {
namespace inference {
namespace alpamayo {
namespace {

bool IsSupportedAlpamayoModelName(const std::string &name) {
  return name == "alpamayo" || name == "alpamayo2_edge" || name == "alpamayo2-edge" ||
         name == "alpamayo2_super" || name == "alpamayo2-super" || name == "alpamayo1_5" ||
         name == "alpamayo-1.5-10b";
}

} // namespace

bool AlpamayoModel::Load(const std::string &config_path) {
  ClearError();
  data_ = AlpamayoModelData{};
  action_space_.reset();
  auto &config = data_.config;
  OMNI_RETURN_VAL_IF(!config.Load(config_path), SetError(config.error_message()));
  OMNI_RETURN_VAL_IF(!IsSupportedAlpamayoModelName(config.model_name()),
                     SetError("unsupported Alpamayo model_name: " + config.model_name()));
  OMNI_RETURN_VAL_IF(config.graph_path().empty(), SetError("Alpamayo graph_path is missing"));
  std::string graph_path;
  OMNI_RETURN_VAL_IF(!config.ResolveRelativePath(config.graph_path(), &graph_path),
                     SetError("failed to resolve Alpamayo graph_path: " + config.graph_path()));
  OMNI_RETURN_VAL_IF(!graph_config_.Load(graph_path), SetError(graph_config_.error_message()));
  config.set_compute_backend(graph_config_.backend());

  std::string model_path;
  OMNI_RETURN_VAL_IF(!config.ResolveRelativePath(config.model_path(), &model_path),
                     SetError("failed to resolve Alpamayo model_path: " + config.model_path()));
  util::GGUFSerializer serializer;
  OMNI_RETURN_VAL_IF(!serializer.Parse(model_path), SetError(serializer.error_message()));

  AlpamayoWeightSchema schema;
  OMNI_RETURN_VAL_IF(!schema.Build(serializer), SetError(schema.error_message()));
  OMNI_RETURN_VAL_IF(!processor_.Init(serializer, schema.model_config()),
                     SetError(processor_.error_message()));
  OMNI_RETURN_VAL_IF(config.model_backend() != ModelBackend::kGpu,
                     SetError("Alpamayo supports only the GPU backend"));

  data_.backend = backend::CreateComputeBackend(config.compute_backend());
  OMNI_RETURN_VAL_IF(data_.backend == nullptr || !data_.backend->IsAvailable(),
                     SetError("failed to initialize Alpamayo compute backend"));

  WeightLoader loader;
  for (const auto &weight : schema.weights()) {
    if (data_.weights.contains(weight.name)) {
      continue;
    }
    memory::TensorPtr tensor;
    OMNI_RETURN_VAL_IF(
        !loader.LoadTensor(serializer, weight.name, config.compute_type(), data_.backend, &tensor),
        SetError(loader.error_message()));
    data_.gpu_memory_bytes += tensor->size_bytes();
    data_.weights.emplace(weight.name, std::move(tensor));
  }

  data_.model_config = schema.model_config();
  output_weight_name_ = schema.output_weight_name();
  action_space_ = std::make_unique<UnicycleActionSpace>(data_.model_config.action_space);
  dflash2_model_.reset();
  if (!config.draft_model_path().empty() &&
      config.compute_type() == ModelWeightType::kBFloat16) {
    std::string draft_path;
    OMNI_RETURN_VAL_IF(!config.ResolveRelativePath(config.draft_model_path(), &draft_path),
                       SetError("failed to resolve Alpamayo draft_model_path: " +
                                config.draft_model_path()));
    auto draft = std::make_unique<AlpamayoDFlash2Model>();
    OMNI_RETURN_VAL_IF(!draft->Load(draft_path, data_.model_config.text.hidden_size,
                                    data_.model_config.text.vocabulary_size, data_.backend,
                                    &data_.gpu_memory_bytes),
                       SetError(draft->error_message()));
    dflash2_model_ = std::move(draft);
  }
  OMNI_RETURN_VAL_IF(!data_.backend->InitializeCompute(),
                     SetError("failed to initialize Alpamayo compute kernels"));
  data_.has_weights_loaded = true;
  return true;
}

bool AlpamayoModel::CreateExecutor(std::unique_ptr<ModelExecutor> *const executor) const {
  OMNI_RETURN_VAL_IF_LOG(executor == nullptr || !data_.has_weights_loaded, false, ERROR,
                         "Alpamayo model is not loaded or executor output is null");
  *executor = std::make_unique<AlpamayoExecutor>(*this);
  return true;
}

const ModelDescriptor &AlpamayoModel::descriptor() const {
  static const ModelDescriptor descriptor{"alpamayo", ModelTask::kTextGeneration, true, true};
  return descriptor;
}

const std::string &AlpamayoModel::compute_backend() const {
  return data_.config.compute_backend();
}

const AlpamayoConfig &AlpamayoModel::model_config() const {
  return data_.model_config;
}

const AlpamayoModelData &AlpamayoModel::data() const {
  return data_;
}

const OperatorGraphConfig &AlpamayoModel::graph_config() const {
  return graph_config_;
}

const AlpamayoProcessor &AlpamayoModel::processor() const {
  return processor_;
}

const UnicycleActionSpace &AlpamayoModel::action_space() const {
  return *action_space_;
}

const std::string &AlpamayoModel::output_weight_name() const {
  return output_weight_name_;
}

const AlpamayoDFlash2Model *AlpamayoModel::dflash2_model() const {
  return dflash2_model_.get();
}

} // namespace alpamayo
} // namespace inference
} // namespace omni_runtime
