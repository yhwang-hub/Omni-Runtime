#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "Omni-Runtime/models/alpamayo/config_define.h"

namespace omni_runtime {
namespace inference {
namespace alpamayo {

// Discretizes historical ego-motion deltas into discrete vocabulary token indices
// (Alpamayo DeltaTrajectoryTokenizer with pad_origin_at_beginning = false).
class DeltaTrajectoryTokenizer final {
public:
  explicit DeltaTrajectoryTokenizer(const int32_t num_bins);

  bool EncodeHistory(const std::vector<AlpamayoEgoPose> &history_poses,
                     const int32_t token_id_offset, std::vector<int32_t> *const token_ids) const;

private:
  int32_t num_bins_ = 1000;
};

// Unicycle kinematic action space supporting both yaw-heading and course-heading
// (Alpamayo2-Edge UnicycleAccelCurvatureCourseActionSpace) integration.
class UnicycleActionSpace final {
public:
  struct InitialState final {
    float speed_mps = 0.0F;
    float course_rad = 0.0F;
  };

  explicit UnicycleActionSpace(const AlpamayoActionSpaceConfig &config);

  bool EstimateInitialState(const std::vector<AlpamayoEgoPose> &history_poses,
                            InitialState *const initial_state) const;

  bool ActionToTrajectory(const std::vector<float> &normalized_actions,
                          const std::vector<AlpamayoEgoPose> &history_poses,
                          std::vector<AlpamayoEgoPose> *const future_poses,
                          InitialState *const estimated_state) const;

  const AlpamayoActionSpaceConfig &config() const;
  const std::string &error_message() const;

private:
  static bool SolveLinearSystem(const int32_t dimension, const std::vector<double> &matrix,
                                const std::vector<double> &rhs,
                                std::vector<double> *const solution);
  static float RotationToYawRad(const std::array<float, 9> &rotation);
  static float ComputeCourseOffsetRad(const float dx_m, const float dy_m, const float yaw_rad,
                                      const float chord_dt_seconds);

  AlpamayoActionSpaceConfig config_;
  mutable std::string error_message_;
};

} // namespace alpamayo
} // namespace inference
} // namespace omni_runtime
