// What a robot can measure, made from the simulated one: an IMU at the base origin, joint encoders and joint torques.
// The error sizes are assumed. They come from no data sheet and no measurement.
#pragma once

#include <Eigen/Dense>
#include <cstdint>
#include <random>

#include "legged_control_loop/plant.hpp"
#include "legged_control_loop/types.hpp"

namespace legged {

struct SensorData {
  std::uint64_t tick = 0;
  double time = 0.0;
  Eigen::Vector3d gyro = Eigen::Vector3d::Zero();   // body frame [rad/s]
  Eigen::Vector3d accel = Eigen::Vector3d::Zero();  // specific force, mean over the last step, body frame [m/s^2]
  JointVec q = JointVec::Zero(), qd = JointVec::Zero(), tau = JointVec::Zero();
};

// White noise: standard deviation of one sample. Bias: constant in an episode, uniform in +- the value on each axis.
struct SensorErrors {
  double accel_noise = 0.2, accel_bias = 0.2;    // [m/s^2]
  double gyro_noise = 0.01, gyro_bias = 0.005;   // [rad/s]
  double q_noise = 0.001, qd_noise = 0.05, tau_noise = 1.0;  // [rad], [rad/s], [N m]
  SensorErrors scaled(double k) const;
};

class SensorModel {
 public:
  explicit SensorModel(const SensorErrors& e = {}) : e_(e) {}
  void reset(std::uint64_t seed);  // new biases
  SensorData read(const Plant& plant);

 private:
  template <typename V>
  V noise(double sigma);

  SensorErrors e_;
  std::mt19937_64 rng_;
  std::normal_distribution<double> normal_;
  Eigen::Vector3d accel_bias_ = Eigen::Vector3d::Zero(), gyro_bias_ = Eigen::Vector3d::Zero();
};

}  // namespace legged
