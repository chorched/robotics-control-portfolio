#include "legged_control_loop/sensors.hpp"

namespace legged {
namespace {
constexpr double kAccelRange = 16 * 9.81;                // [m/s^2]
constexpr double kGyroRange = 2000 * 3.14159265358979 / 180;  // [rad/s]
}  // namespace

SensorErrors SensorErrors::scaled(double k) const {
  return {k * accel_noise, k * accel_bias, k * gyro_noise, k * gyro_bias, k * q_noise, k * qd_noise, k * tau_noise};
}

void SensorModel::reset(std::uint64_t seed) {
  rng_.seed(seed);
  normal_.reset();
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  for (int i = 0; i < 3; ++i) accel_bias_[i] = e_.accel_bias * u(rng_);
  for (int i = 0; i < 3; ++i) gyro_bias_[i] = e_.gyro_bias * u(rng_);
}

template <typename V>
V SensorModel::noise(double sigma) {
  V v;
  for (double& x : v) x = sigma * normal_(rng_);
  return v;
}

SensorData SensorModel::read(const Plant& plant) {
  const RobotState s = plant.state();
  SensorData d;
  d.tick = s.tick;
  d.time = s.time;
  d.gyro = (s.angular_velocity + gyro_bias_ + noise<Eigen::Vector3d>(e_.gyro_noise)).cwiseMax(-kGyroRange).cwiseMin(kGyroRange);
  d.accel = (plant.specific_force() + accel_bias_ + noise<Eigen::Vector3d>(e_.accel_noise)).cwiseMax(-kAccelRange).cwiseMin(kAccelRange);
  d.q = s.q + noise<JointVec>(e_.q_noise);
  d.qd = s.qd + noise<JointVec>(e_.qd_noise);
  d.tau = plant.applied_torque() + noise<JointVec>(e_.tau_noise);
  return d;
}

}  // namespace legged
