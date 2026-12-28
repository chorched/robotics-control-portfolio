// Plain data exchanged between the plant, the controllers and ROS. No ROS and no simulator types here.
#pragma once

#include <Eigen/Dense>
#include <cstdint>

namespace legged {

inline constexpr int kLegs = 4;
inline constexpr int kJoints = 12;
using JointVec = Eigen::Matrix<double, kJoints, 1>;

// Joint order everywhere: LF, RF, LH, RH, each with HAA, HFE, KFE.
struct RobotState {
  std::uint64_t tick = 0;  // physics step this state belongs to
  double time = 0.0;       // [s] since the episode started
  Eigen::Vector3d position = Eigen::Vector3d::Zero();         // base origin, world frame [m]
  Eigen::Quaterniond orientation = Eigen::Quaterniond::Identity();  // body to world
  Eigen::Vector3d linear_velocity = Eigen::Vector3d::Zero();   // base origin, world frame [m/s]
  Eigen::Vector3d angular_velocity = Eigen::Vector3d::Zero();  // body frame [rad/s]
  JointVec q = JointVec::Zero();
  JointVec qd = JointVec::Zero();
};

struct VelocityCommand {
  double vx = 0.0, vy = 0.0, yaw_rate = 0.0;  // body frame
};

}  // namespace legged
