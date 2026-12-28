// Kinematics and dynamics terms of the robot, computed from a RobotState. Uses the MuJoCo model but no simulation:
// nothing here sees contacts or the state of the simulated robot. One object per thread.
#pragma once

#include <Eigen/Dense>
#include <array>

#include "legged_control_loop/plant.hpp"

namespace legged {

inline constexpr int kDofs = 6 + kJoints;
inline constexpr double kFootRadius = 0.03;  // [m]
using Feet = Eigen::Matrix<double, 3, kLegs>;  // one column per foot, world frame
using DofVec = Eigen::Matrix<double, kDofs, 1>;
using FootJacobian = Eigen::Matrix<double, 3, kDofs, Eigen::RowMajor>;

class RobotModel {
 public:
  explicit RobotModel(const mjModel_* m);  // the model must outlive this object

  void update(const RobotState& s);

  double mass() const { return mass_; }
  Eigen::Matrix3d rotation() const { return rotation_; }  // body to world
  const DofVec& velocity() const { return qd_; }
  Eigen::Vector3d com() const;           // world [m]
  Eigen::Vector3d com_velocity() const;  // world [m/s]
  Feet feet() const;                     // foot centres
  // Joint-space inertia, and Coriolis, centrifugal and gravity terms: M qdd + h = tau + Jc' f.
  Eigen::Matrix<double, kDofs, kDofs, Eigen::RowMajor> inertia() const;
  DofVec bias() const;
  // Jacobian, and its time derivative, of a world point fixed to the shank of a leg.
  FootJacobian jacobian(int leg, const Eigen::Vector3d& point) const;
  FootJacobian jacobian_dot(int leg, const Eigen::Vector3d& point) const;

 private:
  const mjModel_* m_;
  DataPtr d_;
  int base_;
  std::array<int, kLegs> shank_{}, foot_geom_{};
  double mass_ = 0.0;
  Eigen::Matrix3d rotation_ = Eigen::Matrix3d::Identity();
  DofVec qd_ = DofVec::Zero();
};

}  // namespace legged
