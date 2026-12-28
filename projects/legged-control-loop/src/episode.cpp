#include "legged_control_loop/episode.hpp"

#include <cmath>
#include <fstream>
#include <stdexcept>

namespace legged {

Scorer::Scorer(const VelocityCommand& cmd, double dt)
    : cmd_(cmd), sample_(static_cast<std::uint64_t>(std::lround(0.02 / dt))), first_(static_cast<std::uint64_t>(std::lround(2.0 / dt))) {}

void Scorer::add(const RobotState& s, const JointVec& tau) {
  ++n_;
  tau2_ += tau.squaredNorm();
  if (s.tick % sample_ == 0 && s.tick > first_) {
    const Eigen::Vector3d v = s.orientation.normalized().conjugate() * s.linear_velocity;
    err_ += std::hypot(v.x() - cmd_.vx, v.y() - cmd_.vy);
    ++n_err_;
  }
}

Score Scorer::score(bool fell, double t_fall) const {
  return {fell, t_fall, n_err_ ? err_ / static_cast<double>(n_err_) : 0.0, n_ ? std::sqrt(tau2_ / static_cast<double>(n_) / kJoints) : 0.0};
}

std::vector<Episode> read_episodes(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + path);
  std::vector<Episode> out;
  std::array<double, 16> r{};
  while (f.read(reinterpret_cast<char*>(r.data()), sizeof(r))) {
    out.push_back({Eigen::Map<const JointVec>(r.data()), Eigen::Vector2d(r[12], r[13]), r[14], r[15]});
  }
  return out;
}

Score run_lockstep(Plant& plant, Controller& ctrl, const Episode& ep, const VelocityCommand& cmd, double push, double seconds,
                   PlanTiming timing) {
  plant.reset(ep.dq, ep.dv);
  ctrl.reset(plant.state());
  Scorer scorer(cmd, plant.dt());
  const auto steps = std::lround(seconds / plant.dt()), k_push = std::lround(ep.t_push / plant.dt());
  for (long k = 0; k < steps; ++k) {
    if (push != 0.0 && k == k_push) plant.push({0.0, push * ep.side});
    const RobotState s = plant.state();
    const bool due = timing == PlanTiming::kWhenDue ? ctrl.plan_due(s.tick, plant.dt()) : ctrl.Controller::plan_due(s.tick, plant.dt());
    if (due) ctrl.plan(s, cmd);
    const JointVec tau = plant.step(ctrl.torque(s, cmd));
    const RobotState after = plant.state();
    scorer.add(after, tau);
    if (plant.fallen()) return scorer.score(true, after.time);
  }
  return scorer.score(false, 0.0);
}

}  // namespace legged
