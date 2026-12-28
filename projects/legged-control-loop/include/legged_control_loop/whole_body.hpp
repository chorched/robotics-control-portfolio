// Whole-body controller: one weighted QP on the full floating-base dynamics M qdd + h = S' tau + Jc' f.
//
// Variables: qdd (18) and the forces f of the stance feet. The joint torque follows from the last 12 rows.
// Hard constraints: the 6 rows without an actuator, the friction pyramid, pushing feet only, the motor limits.
// Weighted tasks: base acceleration, swing-foot acceleration, stance feet that do not slip, forces near the MPC's.
#pragma once

#include <Eigen/Dense>
#include <array>
#include <memory>

#include "legged_control_loop/convex_mpc.hpp"
#include "legged_control_loop/qp.hpp"
#include "legged_control_loop/robot_model.hpp"

namespace legged {

struct WholeBodyParams {
  Eigen::Vector3d w_lin = Eigen::Vector3d::Constant(100.0), w_ang = Eigen::Vector3d::Constant(100.0);
  double w_stance = 1000.0, w_swing = 10.0, w_force = 1e-3, w_qdd = 1e-3;
  double kd_stance = 20.0;
  double mu = 0.42, fz_max = 700.0;
};

struct WholeBodyTasks {
  Contacts contact{};
  Feet force = Feet::Zero();                           // reference, world [N]
  Eigen::Vector3d linear = Eigen::Vector3d::Zero();    // base acceleration, world [m/s^2]
  Eigen::Vector3d angular = Eigen::Vector3d::Zero();   // base angular acceleration, body [rad/s^2]
  Feet swing = Feet::Zero();                           // foot acceleration, world [m/s^2]
  JointVec tau_min = JointVec::Zero(), tau_max = JointVec::Zero();
};

class WholeBodyController {
 public:
  explicit WholeBodyController(const WholeBodyParams& p = {});
  // Writes the torque and returns true, or returns false and leaves it alone if the solver failed.
  bool solve(const RobotModel& robot, const WholeBodyTasks& tasks, JointVec& tau);

 private:
  WholeBodyParams p_;
  std::array<std::unique_ptr<DenseQp>, kLegs + 1> qp_;  // by number of stance feet
};

}  // namespace legged
