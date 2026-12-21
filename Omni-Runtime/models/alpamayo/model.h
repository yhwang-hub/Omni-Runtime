#pragma once

#include <memory>
#include <string>

#include "Omni-Runtime/inference/inference_graph/operator_graph.h"
#include "Omni-Runtime/models/alpamayo/action_space.h"
#include "Omni-Runtime/models/alpamayo/config_define.h"
#include "Omni-Runtime/models/alpamayo/dflash2_drafter.h"
#include "Omni-Runtime/models/alpamayo/processor.h"
#include "Omni-Runtime/models/model.h"

namespace omni_runtime {
namespace inference {
namespace alpamayo {

class AlpamayoModel final : public Model {
public:
  bool Load(const std::string &config_path) override;
  bool CreateExecutor(std::unique_ptr<ModelExecutor> *const executor) const override;
  const ModelDescriptor &descriptor() const override;
  const std::string &compute_backend() const override;

  const AlpamayoConfig &model_config() const;
  const AlpamayoModelData &data() const;
  const OperatorGraphConfig &graph_config() const;
  const AlpamayoProcessor &processor() const;
  const UnicycleActionSpace &action_space() const;
  const std::string &output_weight_name() const;
  const AlpamayoDFlash2Model *dflash2_model() const;

private:
  OperatorGraphConfig graph_config_;
  AlpamayoProcessor processor_;
  std::unique_ptr<UnicycleActionSpace> action_space_;
  std::unique_ptr<AlpamayoDFlash2Model> dflash2_model_;
  std::string output_weight_name_;
  AlpamayoModelData data_;
};

} // namespace alpamayo
} // namespace inference
} // namespace omni_runtime
