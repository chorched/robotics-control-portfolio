#include "legged_control_loop/controller.hpp"

#include <cmath>

namespace legged {

bool Controller::plan_due(std::uint64_t tick, double dt) const {
  return tick % static_cast<std::uint64_t>(std::lround(plan_period() / dt)) == 0;
}

void PolicyController::reset(const RobotState&) {
  policy_.reset();
  target_.write({policy_.spec().default_q, policy_.spec().kp, policy_.spec().kd});
}

void PolicyController::plan(const RobotState& s, const VelocityCommand& cmd) { target_.write(policy_.act(s, cmd)); }

JointVec PolicyController::torque(const RobotState& s, const VelocityCommand&) { return pd_torque(target_.read(), s.q, s.qd); }

}  // namespace legged
