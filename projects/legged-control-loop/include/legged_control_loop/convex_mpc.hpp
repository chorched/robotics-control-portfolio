// Convex MPC on a single rigid body, with the structure of Di Carlo et al. 2018. The variables are the forces of the
// stance feet. State x = [roll pitch yaw, p_com, omega, v_com], world frame. For small roll and pitch
//   rpy' = Rz(yaw)' omega,  p' = v,  omega' = I^-1 sum(r_i x f_i),  v' = sum(f_i) / m - g e_z,
// where r_i = foot - com is taken from the planned motion, so that the prediction is linear in the forces.
#pragma once

#include <Eigen/Dense>
#include <array>
#include <map>
#include <memory>
#include <optional>

#include "legged_control_loop/qp.hpp"
#include "legged_control_loop/robot_model.hpp"

namespace legged {

using Contacts = std::array<bool, kLegs>;
using BodyState = Eigen::Matrix<double, 12, 1>;

struct MpcParams {
  static constexpr int N = 10;  // steps in the horizon
  double dt = 0.05;             // [s]
  BodyState Q = (BodyState() << 100, 100, 50, 0, 0, 300, 1, 1, 1, 20, 20, 5).finished();
  double R = 2e-5;
  double mu = 0.42;                      // inner pyramid of the friction cone: 0.6 / sqrt(2)
  double fz_min = 10.0, fz_max = 700.0;  // [N] per stance foot
};

struct MpcProblem {
  BodyState x0;
  std::array<BodyState, MpcParams::N> reference;  // after steps 1..N
  std::array<Feet, MpcParams::N> feet;            // foot minus planned com
  std::array<Contacts, MpcParams::N> contact;
};

class ConvexMpc {
 public:
  ConvexMpc(double mass, const Eigen::Matrix3d& body_inertia, const MpcParams& p = {});
  const MpcParams& params() const { return p_; }
  // Forces of the first step, world frame, zero for swing feet. Empty if the solver failed.
  std::optional<Feet> solve(const MpcProblem& problem);
  // Centre of mass after each step of the horizon under the forces of the last successful solve(), world frame. For display.
  Eigen::Matrix<double, 3, MpcParams::N> predicted_com() const;

 private:
  double mass_;
  Eigen::Matrix3d inertia_;
  MpcParams p_;
  Eigen::MatrixXd S_, SW_;
  Eigen::Matrix<double, 12 * MpcParams::N, 1> free_;  // states without any force
  const DenseQp* solved_ = nullptr;
  std::map<int, std::unique_ptr<DenseQp>> qp_;  // by number of foot forces
};

Eigen::Matrix3d yaw_rotation(double yaw);
Eigen::Matrix3d skew(const Eigen::Vector3d& r);
// |fx|, |fy| <= mu fz for one foot, as rows * f <= 0.
Eigen::Matrix<double, 4, 3> friction_rows(double mu);

}  // namespace legged
