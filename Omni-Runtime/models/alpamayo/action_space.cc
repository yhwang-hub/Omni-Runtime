#include "Omni-Runtime/models/alpamayo/action_space.h"

#include <algorithm>
#include <cmath>
#include <cstddef>

#include "Omni-Runtime/utils/utils.h"

namespace omni_runtime {
namespace inference {
namespace alpamayo {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr float kCourseFadeStartMps = 0.5F;
constexpr float kCourseFadeEndMps = 1.0F;
constexpr float kMaxCourseOffsetRad = 0.05F;
constexpr float kHistoryXyzMin[3] = {-4.0F, -4.0F, -10.0F};
constexpr float kHistoryXyzMax[3] = {4.0F, 4.0F, 10.0F};

double WrapAngleRad(const double angle_rad) {
  return std::atan2(std::sin(angle_rad), std::cos(angle_rad));
}

} // namespace

DeltaTrajectoryTokenizer::DeltaTrajectoryTokenizer(const int32_t num_bins) : num_bins_(num_bins) {
}

bool DeltaTrajectoryTokenizer::EncodeHistory(const std::vector<AlpamayoEgoPose> &history_poses,
                                             const int32_t token_id_offset,
                                             std::vector<int32_t> *const token_ids) const {
  OMNI_RETURN_VAL_IF(token_ids == nullptr || history_poses.size() < 2U || num_bins_ < 2, false);
  const size_t delta_count = history_poses.size() - 1U;
  token_ids->clear();
  token_ids->reserve(delta_count * 3U);
  const float scale = static_cast<float>(num_bins_ - 1);
  for (size_t i = 0U; i < delta_count; ++i) {
    for (int32_t axis = 0; axis < 3; ++axis) {
      const float delta_m = history_poses[i + 1U].xyz_m[axis] - history_poses[i].xyz_m[axis];
      const float normalized =
          (delta_m - kHistoryXyzMin[axis]) / (kHistoryXyzMax[axis] - kHistoryXyzMin[axis]);
      const int32_t bin =
          std::clamp(static_cast<int32_t>(std::lround(normalized * scale)), 0, num_bins_ - 1);
      token_ids->push_back(token_id_offset + bin);
    }
  }
  return true;
}

UnicycleActionSpace::UnicycleActionSpace(const AlpamayoActionSpaceConfig &config)
    : config_(config) {
}

const AlpamayoActionSpaceConfig &UnicycleActionSpace::config() const {
  return config_;
}

const std::string &UnicycleActionSpace::error_message() const {
  return error_message_;
}

float UnicycleActionSpace::RotationToYawRad(const std::array<float, 9> &rotation) {
  return std::atan2(rotation[3], rotation[0]);
}

float UnicycleActionSpace::ComputeCourseOffsetRad(const float dx_m, const float dy_m,
                                                  const float yaw_rad,
                                                  const float chord_dt_seconds) {
  const float cos_yaw = std::cos(yaw_rad);
  const float sin_yaw = std::sin(yaw_rad);
  const float along = cos_yaw * dx_m + sin_yaw * dy_m;
  const float across = cos_yaw * dy_m - sin_yaw * dx_m;
  const float sign_along = along > 0.0F ? 1.0F : (along < 0.0F ? -1.0F : 0.0F);
  float offset_rad = std::atan2(across * sign_along, std::fabs(along));
  if (std::fabs(offset_rad) > kMaxCourseOffsetRad) {
    offset_rad = 0.0F;
  }
  const float speed_mps = std::hypot(dx_m, dy_m) / chord_dt_seconds;
  const float fade = std::clamp(
      (speed_mps - kCourseFadeStartMps) / (kCourseFadeEndMps - kCourseFadeStartMps), 0.0F, 1.0F);
  return offset_rad * fade;
}

bool UnicycleActionSpace::SolveLinearSystem(const int32_t dimension,
                                            const std::vector<double> &matrix,
                                            const std::vector<double> &rhs,
                                            std::vector<double> *const solution) {
  OMNI_RETURN_VAL_IF(solution == nullptr || dimension <= 0 ||
                         matrix.size() != static_cast<size_t>(dimension) * dimension ||
                         rhs.size() != static_cast<size_t>(dimension),
                     false);
  std::vector<double> a = matrix;
  std::vector<double> b = rhs;
  for (int32_t col = 0; col < dimension; ++col) {
    int32_t pivot = col;
    double best_abs = std::fabs(a[static_cast<size_t>(col) * dimension + col]);
    for (int32_t row = col + 1; row < dimension; ++row) {
      const double candidate = std::fabs(a[static_cast<size_t>(row) * dimension + col]);
      if (candidate > best_abs) {
        best_abs = candidate;
        pivot = row;
      }
    }
    OMNI_RETURN_VAL_IF(best_abs < 1.0e-15, false);
    if (pivot != col) {
      for (int32_t k = col; k < dimension; ++k) {
        std::swap(a[static_cast<size_t>(col) * dimension + k],
                  a[static_cast<size_t>(pivot) * dimension + k]);
      }
      std::swap(b[static_cast<size_t>(col)], b[static_cast<size_t>(pivot)]);
    }
    const double diag = a[static_cast<size_t>(col) * dimension + col];
    for (int32_t row = col + 1; row < dimension; ++row) {
      const double factor = a[static_cast<size_t>(row) * dimension + col] / diag;
      if (factor == 0.0) {
        continue;
      }
      for (int32_t k = col + 1; k < dimension; ++k) {
        a[static_cast<size_t>(row) * dimension + k] -=
            factor * a[static_cast<size_t>(col) * dimension + k];
      }
      b[static_cast<size_t>(row)] -= factor * b[static_cast<size_t>(col)];
    }
  }
  solution->assign(static_cast<size_t>(dimension), 0.0);
  for (int32_t row = dimension - 1; row >= 0; --row) {
    double sum = b[static_cast<size_t>(row)];
    for (int32_t col = row + 1; col < dimension; ++col) {
      sum -= a[static_cast<size_t>(row) * dimension + col] * (*solution)[static_cast<size_t>(col)];
    }
    (*solution)[static_cast<size_t>(row)] = sum / a[static_cast<size_t>(row) * dimension + row];
  }
  return true;
}

bool UnicycleActionSpace::EstimateInitialState(const std::vector<AlpamayoEgoPose> &history_poses,
                                               InitialState *const initial_state) const {
  error_message_.clear();
  OMNI_RETURN_VAL_IF(initial_state == nullptr || history_poses.size() < 2U, false);
  const int32_t num_poses = static_cast<int32_t>(history_poses.size());
  const int32_t num_steps = num_poses - 1;
  const double dt = static_cast<double>(config_.dt_seconds);
  const double half_dt = 0.5 * dt;

  // Unwrap body yaw across history poses.
  std::vector<double> yaw(static_cast<size_t>(num_poses), 0.0);
  yaw[0] = static_cast<double>(RotationToYawRad(history_poses[0].rotation));
  for (int32_t i = 1; i < num_poses; ++i) {
    const double raw = static_cast<double>(RotationToYawRad(history_poses[i].rotation));
    yaw[i] = yaw[i - 1] + WrapAngleRad(raw - yaw[i - 1]);
  }

  // Build normal equations for dxy_theta_to_v_without_v0:
  // min_v sum_k || 0.5*dt*(v_k*u_k + v_{k+1}*u_{k+1}) - dxy_k ||^2 + lam/dt^4 * ||D2 v||^2 + ridge*||v||^2
  std::vector<double> normal(static_cast<size_t>(num_poses) * num_poses, 0.0);
  std::vector<double> rhs(static_cast<size_t>(num_poses), 0.0);
  for (int32_t k = 0; k < num_steps; ++k) {
    const double dx = static_cast<double>(history_poses[k + 1].xyz_m[0] - history_poses[k].xyz_m[0]);
    const double dy = static_cast<double>(history_poses[k + 1].xyz_m[1] - history_poses[k].xyz_m[1]);
    const double c0 = half_dt * std::cos(yaw[k]);
    const double s0 = half_dt * std::sin(yaw[k]);
    const double c1 = half_dt * std::cos(yaw[k + 1]);
    const double s1 = half_dt * std::sin(yaw[k + 1]);
    normal[static_cast<size_t>(k) * num_poses + k] += c0 * c0 + s0 * s0;
    normal[static_cast<size_t>(k) * num_poses + (k + 1)] += c0 * c1 + s0 * s1;
    normal[static_cast<size_t>(k + 1) * num_poses + k] += c1 * c0 + s1 * s0;
    normal[static_cast<size_t>(k + 1) * num_poses + (k + 1)] += c1 * c1 + s1 * s1;
    rhs[static_cast<size_t>(k)] += c0 * dx + s0 * dy;
    rhs[static_cast<size_t>(k + 1)] += c1 * dx + s1 * dy;
  }

  // Second-order Tikhonov smoothness: (v_{i} - 2*v_{i+1} + v_{i+2})^2 * v_lambda / dt^4.
  const double smooth_weight =
      static_cast<double>(config_.v_lambda) / (dt * dt * dt * dt);
  constexpr double kStencil[3] = {-1.0, 2.0, -1.0};
  for (int32_t row = 0; row < num_poses - 2; ++row) {
    for (int32_t a = 0; a < 3; ++a) {
      for (int32_t b = 0; b < 3; ++b) {
        normal[static_cast<size_t>(row + a) * num_poses + (row + b)] +=
            smooth_weight * kStencil[a] * kStencil[b];
      }
    }
  }
  for (int32_t i = 0; i < num_poses; ++i) {
    normal[static_cast<size_t>(i) * num_poses + i] += static_cast<double>(config_.v_ridge);
  }

  std::vector<double> speeds;
  OMNI_RETURN_VAL_IF(!SolveLinearSystem(num_poses, normal, rhs, &speeds), false);
  initial_state->speed_mps = static_cast<float>(speeds.back());

  if (config_.use_course_heading) {
    const float last_dx =
        history_poses[num_poses - 1].xyz_m[0] - history_poses[num_poses - 2].xyz_m[0];
    const float last_dy =
        history_poses[num_poses - 1].xyz_m[1] - history_poses[num_poses - 2].xyz_m[1];
    const float mid_yaw = static_cast<float>(0.5 * (yaw[num_poses - 2] + yaw[num_poses - 1]));
    initial_state->course_rad =
        ComputeCourseOffsetRad(last_dx, last_dy, mid_yaw, config_.dt_seconds);
  } else {
    initial_state->course_rad = 0.0F;
  }
  return true;
}

bool UnicycleActionSpace::ActionToTrajectory(const std::vector<float> &normalized_actions,
                                             const std::vector<AlpamayoEgoPose> &history_poses,
                                             std::vector<AlpamayoEgoPose> *const future_poses,
                                             InitialState *const estimated_state) const {
  error_message_.clear();
  const int32_t n = config_.num_waypoints;
  OMNI_RETURN_VAL_IF(future_poses == nullptr || history_poses.size() < 2U ||
                         normalized_actions.size() != static_cast<size_t>(n) * 2U,
                     false);
  InitialState t0;
  OMNI_RETURN_VAL_IF(!EstimateInitialState(history_poses, &t0), false);
  if (estimated_state != nullptr) {
    *estimated_state = t0;
  }

  const double dt = static_cast<double>(config_.dt_seconds);
  const double half_dt = 0.5 * dt;
  const double half_dt2 = 0.5 * dt * dt;

  std::vector<double> velocity(static_cast<size_t>(n + 1), 0.0);
  std::vector<double> theta(static_cast<size_t>(n + 1), 0.0);
  velocity[0] = static_cast<double>(t0.speed_mps);
  theta[0] = static_cast<double>(t0.course_rad);

  for (int32_t i = 0; i < n; ++i) {
    const double accel = static_cast<double>(normalized_actions[static_cast<size_t>(i) * 2U]) *
                             config_.accel_std_mps2 +
                         config_.accel_mean_mps2;
    const double kappa =
        static_cast<double>(normalized_actions[static_cast<size_t>(i) * 2U + 1U]) *
            config_.curvature_std_inv_m +
        config_.curvature_mean_inv_m;
    velocity[i + 1] = velocity[i] + accel * dt;
    theta[i + 1] = theta[i] + kappa * velocity[i] * dt + kappa * accel * half_dt2;
  }

  // Output heading matches torch.gradient(theta, spacing=dt) for course-heading sideslip model.
  std::vector<double> output_heading(static_cast<size_t>(n + 1), 0.0);
  if (config_.use_course_heading) {
    std::vector<double> dtheta_dt(static_cast<size_t>(n + 1), 0.0);
    dtheta_dt[0] = (theta[1] - theta[0]) / dt;
    for (int32_t i = 1; i < n; ++i) {
      dtheta_dt[i] = (theta[i + 1] - theta[i - 1]) / (2.0 * dt);
    }
    dtheta_dt[n] = (theta[n] - theta[n - 1]) / dt;
    const double a_lat_0 = velocity[0] * dtheta_dt[0];
    for (int32_t i = 0; i <= n; ++i) {
      const double a_lat = velocity[i] * dtheta_dt[i];
      const double slip_change = static_cast<double>(config_.slip_gradient_rad_per_mps2) *
                                 (a_lat - a_lat_0);
      output_heading[i] = theta[i] - static_cast<double>(t0.course_rad) + slip_change;
    }
  } else {
    output_heading = theta;
  }

  const float z_height_m = history_poses.back().xyz_m[2];
  future_poses->resize(static_cast<size_t>(n));
  double x_m = 0.0;
  double y_m = 0.0;
  for (int32_t i = 0; i < n; ++i) {
    x_m += half_dt * (velocity[i] * std::cos(theta[i]) + velocity[i + 1] * std::cos(theta[i + 1]));
    y_m += half_dt * (velocity[i] * std::sin(theta[i]) + velocity[i + 1] * std::sin(theta[i + 1]));
    const float cos_yaw = static_cast<float>(std::cos(output_heading[i + 1]));
    const float sin_yaw = static_cast<float>(std::sin(output_heading[i + 1]));
    auto &pose = (*future_poses)[static_cast<size_t>(i)];
    pose.xyz_m = {static_cast<float>(x_m), static_cast<float>(y_m), z_height_m};
    pose.rotation = {
        cos_yaw, -sin_yaw, 0.0F, sin_yaw, cos_yaw, 0.0F, 0.0F, 0.0F, 1.0F,
    };
  }
  return true;
}

} // namespace alpamayo
} // namespace inference
} // namespace omni_runtime
