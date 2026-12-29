// Base state from the IMU and the legs: an error-state Kalman filter with the foot positions in the state, after
// Bloesch et al., "State Estimation for Legged Robots", RSS 2012.
//
//   state      base position p, velocity v, orientation R, foot centres c (4), accelerometer bias, gyro bias
//   predict    with the IMU; a loaded foot rolls over its sphere and does not slide, any other foot may be anywhere
//   correct    leg kinematics, c - p = R r(q), for every foot; the floor is flat: a loaded foot has its centre at one radius
//
// A foot is loaded when the ground force that balances the joint torques is large enough; the gait schedule is not used.
// Horizontal position and heading have no absolute reference, so their errors grow slowly.
#pragma once

#include <Eigen/Dense>
#include <array>
#include <cstdint>

#include "legged_control_loop/robot_model.hpp"
#include "legged_control_loop/sensors.hpp"
#include "legged_control_loop/types.hpp"

namespace legged {

struct EstimatorParams {
  // Standard deviation of one sample, larger than the sensor noise because the model is not exact.
  double accel = 0.6, gyro = 0.02;           // [m/s^2], [rad/s]
  double accel_walk = 0.02, gyro_walk = 0.001;  // drift of the biases [m/s^2/sqrt(s)], [rad/s/sqrt(s)]
  double slip = 0.015, free = 1.0;           // random walk of a loaded and of any other foot [m/sqrt(s)]
  double foot = 0.005, floor = 0.005;        // leg kinematics, floor height [m]
  double load = 60.0;                        // vertical force of a loaded foot [N]
  double load_cutoff = 50.0;                 // low-pass of that force [Hz]
  double gate = 16.0;                        // squared Mahalanobis distance above which a loaded foot counts as sliding
  double v0 = 0.1, tilt0 = 0.02, z0 = 0.03;  // uncertainty at the start [m/s], [rad], [m]
  double accel_bias0 = 0.2, gyro_bias0 = 0.005;
};

class StateEstimator {
 public:
  // The model must outlive the estimator.
  explicit StateEstimator(const mjModel_* m, const EstimatorParams& p = {}) : p_(p), legs_(m) {}

  // Assumes a level base at rest, with the lowest foot on the floor. Defines the origin and the heading zero.
  RobotState reset(const SensorData& d);
  // Every control period. After a missed cycle the newest sample stands for the whole gap. Does not allocate.
  RobotState update(const SensorData& d, double dt);

  const std::array<bool, kLegs>& loaded() const { return loaded_; }
  std::uint64_t rejected() const { return rejected_; }
  const std::array<bool, kLegs>& released() const { return released_; }  // rejected in the last update

 private:
  static constexpr int P = 0, V = 3, T = 6, C = 9, BA = 21, BG = 24, N = 27;
  using Cov = Eigen::Matrix<double, N, N>;
  template <int M>
  void correct(const Eigen::Matrix<double, M, N>& H, const Eigen::Matrix<double, M, 1>& y, const Eigen::Matrix<double, M, M>& S);
  void legs(const SensorData& d, double dt);
  RobotState state(const SensorData& d) const;

  EstimatorParams p_;
  RobotModel legs_;  // the robot with its base at the origin
  std::uint64_t tick_ = 0;
  Eigen::Vector3d x_ = Eigen::Vector3d::Zero(), v_ = Eigen::Vector3d::Zero(), ba_ = Eigen::Vector3d::Zero(), bg_ = Eigen::Vector3d::Zero();
  Eigen::Matrix3d R_ = Eigen::Matrix3d::Identity();
  Feet c_ = Feet::Zero();
  Cov S_ = Cov::Zero();
  Feet rel_ = Feet::Zero(), roll_ = Feet::Zero();  // foot relative to the base, velocity of a rolling foot centre, world axes
  DofVec speed_ = DofVec::Zero();                    // low-passed speeds
  JointVec unexplained_ = JointVec::Zero(), ground_ = JointVec::Zero();  // joint torques due to the ground [N m]
  std::array<bool, kLegs> loaded_{}, released_{};
  std::uint64_t rejected_ = 0;
};

}  // namespace legged
