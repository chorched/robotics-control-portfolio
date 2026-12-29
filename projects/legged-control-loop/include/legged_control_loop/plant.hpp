// The simulated robot: ANYmal C in MuJoCo, driven by joint torques through a DC-motor torque-speed limit.
#pragma once

#include <Eigen/Dense>
#include <array>
#include <memory>
#include <string>

#include "legged_control_loop/policy.hpp"
#include "legged_control_loop/types.hpp"

struct mjModel_;
struct mjData_;

namespace legged {

struct ModelDeleter {
  void operator()(mjModel_* m) const;
  void operator()(mjData_* d) const;
};
using ModelPtr = std::unique_ptr<mjModel_, ModelDeleter>;
using DataPtr = std::unique_ptr<mjData_, ModelDeleter>;

struct PlantParams {
  double dt = 0.002;        // [s]
  double friction = 0.6;    // foot on floor
  double strip_from = 0.0, strip_to = 0.0;  // a strip of floor across the path with another friction, world x [m]; none if empty
  double strip_friction = 0.6;
  double armature = 0.05;   // [kg m^2], the value the policy was trained with
  MotorLimits motor;
};

// Loads the model with torque-driven joints and without joint friction. Throws std::runtime_error on failure.
ModelPtr load_model(const std::string& xml_path, const PlantParams& p);

// What the floor really does to one foot. For keeping the score only.
struct FootContact {
  double x = 0.0;      // of the foot, world [m]
  double load = 0.0;   // normal force [N]
  double slide = 0.0;  // horizontal speed of the contact point [m/s]
};

class Plant {
 public:
  Plant(const std::string& xml_path, const PlantParams& p = {});

  // Start in the default stance, 0.6 m above the floor, with small offsets of the joints and of the horizontal velocity.
  void reset(const JointVec& dq = JointVec::Zero(), const Eigen::Vector2d& dv = Eigen::Vector2d::Zero());
  // One physics step. The torque actually applied, after the motor limit, is returned.
  JointVec step(const JointVec& tau);
  // Sudden change of the horizontal base velocity, world frame [m/s].
  void push(const Eigen::Vector2d& dv);
  // The same change spread evenly over `duration`, as an external force on every body. An accelerometer survives this one.
  void push(const Eigen::Vector2d& dv, double duration);

  RobotState state() const;
  // What an ideal accelerometer at the base origin reads, averaged over the last step, body frame.
  const Eigen::Vector3d& specific_force() const { return specific_force_; }
  const JointVec& applied_torque() const { return applied_; }
  // During the last step. Only kept up to date when there is a strip.
  const std::array<FootContact, kLegs>& contacts() const { return contacts_; }
  const PlantParams& params() const { return params_; }
  bool fallen() const;  // base below 0.25 m or tilted more than 60 degrees
  double dt() const { return params_.dt; }
  const mjModel_* model() const { return m_.get(); }
  const mjData_* data() const { return d_.get(); }

 private:
  void feet_on_strip();

  PlantParams params_;
  ModelPtr m_;
  DataPtr d_;
  std::uint64_t tick_ = 0;
  JointVec applied_ = JointVec::Zero();
  Eigen::Vector3d specific_force_ = Eigen::Vector3d::Zero();
  Eigen::Vector2d push_accel_ = Eigen::Vector2d::Zero();
  long push_steps_ = 0;  // still to go
  std::array<int, kLegs> foot_{};  // geoms
  std::array<FootContact, kLegs> contacts_{};
};

JointVec default_stance();

}  // namespace legged
