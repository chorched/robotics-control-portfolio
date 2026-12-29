// Trot: fixed-phase gait, Raibert footholds, convex MPC in the planning thread, whole-body QP in the control thread.
#pragma once

#include <Eigen/Dense>
#include <atomic>
#include <cstdint>
#include <memory>
#include <string>

#include "legged_control_loop/controller.hpp"
#include "legged_control_loop/convex_mpc.hpp"
#include "legged_control_loop/robot_model.hpp"
#include "legged_control_loop/whole_body.hpp"

namespace legged {

struct GaitParams {
  double period = 0.5;                              // one stride [s]
  double duty = 0.55;                               // part of the stride a foot is on the floor
  std::array<double, kLegs> offset = {0.0, 0.5, 0.5, 0.0};  // LF, RF, LH, RH: diagonal pairs
  double stand = 0.3;                               // on four feet before the first swing [s]
};

// Phase of a leg in [0, 1); the foot is on the floor while phase < duty.
double gait_phase(const GaitParams& g, int leg, double t);
Contacts gait_contacts(const GaitParams& g, double t);

struct TrotParams {
  GaitParams gait;
  double ramp = 0.5;      // the command ramps up over this time after the stand [s]
  double z_ref = 0.58;    // height of the base [m]
  double swing_height = 0.07;
  double k_raibert = 0.15;  // foothold shift per velocity error [s]
  double reach = 0.30;      // largest foothold shift [m]
  double plan_period = 0.02;
  Eigen::Vector3d kp_lin{0, 0, 100}, kd_lin{5, 5, 20}, kp_ang{200, 200, 100}, kd_ang{25, 25, 20};
  double kp_swing = 300.0, kd_swing = 35.0;
  MotorLimits motor;
  MpcParams mpc;
  WholeBodyParams whole_body;
};

struct FootTrajectory {
  Eigen::Vector3d p, v, a;
};
// Swing foot from p0 to p1 in `duration` at normalised time s: a quintic in x and y, one up and one down in z.
FootTrajectory swing_trajectory(const Eigen::Vector3d& p0, const Eigen::Vector3d& p1, double s, double duration, double height);

class TrotController : public Controller {
 public:
  // `dt` is the control period, `model` must outlive the controller.
  TrotController(const mjModel_* model, double dt, const TrotParams& p = {});

  double plan_period() const override { return p_.plan_period; }
  void reset(const RobotState& s) override;
  void plan(const RobotState& s, const VelocityCommand& cmd) override;
  JointVec torque(const RobotState& s, const VelocityCommand& cmd) override;
  // Also at the tick where the set of stance feet changes.
  bool plan_due(std::uint64_t tick, double dt) const override;

  std::uint64_t solver_failures() const { return failures_.load(std::memory_order_relaxed); }
  Eigen::Matrix<double, 3, MpcParams::N> predicted_com() const { return mpc_->predicted_com(); }  // planning thread
  const Feet& planned_force() { return force_.read(); }  // control thread

 private:
  // Yaw reference: the yaw rate summed over the control ticks. Each thread keeps its own.
  struct YawReference {
    double yaw = 0.0;
    std::uint64_t next_tick = 0;
  };
  Eigen::Vector3d ramped(const VelocityCommand& cmd, double t) const;  // vx, vy, yaw rate
  void advance(YawReference& y, std::uint64_t tick, const VelocityCommand& cmd) const;
  Eigen::Vector3d foothold(int leg, const Eigen::Vector3d& base, const Eigen::Vector3d& v, double time_left, const Eigen::Vector3d& v_cmd,
                           const Eigen::Matrix3d& Rz) const;

  TrotParams p_;
  double dt_;
  // Set by reset(), read by both threads.
  Eigen::Matrix3d inertia_ = Eigen::Matrix3d::Identity();
  Eigen::Vector3d com_offset_ = Eigen::Vector3d::Zero();  // com minus base origin, body axes
  Feet hip_ = Feet::Zero();                               // nominal horizontal foot positions, body axes
  LatestValue<Feet> force_{Feet::Zero()};
  std::atomic<std::uint64_t> failures_{0};
  // Planning thread.
  RobotModel plan_model_;
  std::unique_ptr<ConvexMpc> mpc_;
  YawReference plan_yaw_;
  Feet last_force_ = Feet::Zero();
  // Control thread.
  RobotModel control_model_;
  WholeBodyController whole_body_;
  YawReference control_yaw_;
  Contacts was_{};
  Feet lift_ = Feet::Zero();
  JointVec tau_ = JointVec::Zero();
};

// "mpc" gives the trot controller, anything else is read as the YAML file of a policy. The plant must outlive the result.
std::unique_ptr<Controller> make_controller(const std::string& name, const Plant& plant);

}  // namespace legged
