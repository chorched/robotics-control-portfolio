// What the loop asks of a controller. A controller has a slow part (a network or an MPC) and a fast part (PD or a
// whole-body controller). The two run in different threads, so a controller hands its plan over with LatestValue.
#pragma once

#include <cstdint>
#include <utility>

#include "legged_control_loop/latest_value.hpp"
#include "legged_control_loop/policy.hpp"
#include "legged_control_loop/types.hpp"

namespace legged {

class Controller {
 public:
  virtual ~Controller() = default;
  virtual double plan_period() const = 0;  // [s]
  // Before the threads start.
  virtual void reset(const RobotState& s) = 0;
  // Planning thread, every plan_period().
  virtual void plan(const RobotState& s, const VelocityCommand& cmd) = 0;
  // Control thread, every control period. Must not allocate, lock or wait.
  virtual JointVec torque(const RobotState& s, const VelocityCommand& cmd) = 0;
  // True if a loop that waits for the controller should plan at this control tick. The threaded loop does not ask.
  virtual bool plan_due(std::uint64_t tick, double dt) const;
};

// A policy network with joint PD.
class PolicyController : public Controller {
 public:
  explicit PolicyController(Policy policy) : policy_(std::move(policy)) {}
  double plan_period() const override { return policy_.spec().period; }
  void reset(const RobotState& s) override;
  void plan(const RobotState& s, const VelocityCommand& cmd) override;
  JointVec torque(const RobotState& s, const VelocityCommand& cmd) override;

 private:
  Policy policy_;
  LatestValue<JointTarget> target_;
};

}  // namespace legged
