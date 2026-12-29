#include "legged_control_loop/episode.hpp"

#include <algorithm>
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

RobotState Estimation::reset(const Plant& plant, std::uint64_t seed) {
  sensors_.reset(seed);
  sum_ = {};
  last_ = 0.0;
  n_ = 0;
  return estimator_.reset(sensors_.read(plant));
}

RobotState Estimation::update(const Plant& plant) {
  const RobotState e = estimator_.update(sensors_.read(plant), dt_), s = plant.state();
  const Eigen::Matrix3d Re = e.orientation.toRotationMatrix(), Rs = s.orientation.normalized().toRotationMatrix();
  const double v = (Re.transpose() * e.linear_velocity - Rs.transpose() * s.linear_velocity).head<2>().norm();
  last_ = v;
  sum_.velocity += v * v;
  sum_.velocity_max = std::max(sum_.velocity_max, v);
  sum_.height += std::pow(e.position.z() - s.position.z(), 2);
  sum_.tilt += (Re.row(2) - Rs.row(2)).squaredNorm();
  const Eigen::Matrix3d D = Re * Rs.transpose();
  sum_.heading += std::remainder(std::atan2(D(1, 0), D(0, 0)) - sum_.heading, 2 * M_PI);  // does not wrap
  sum_.position = (e.position - s.position).head<2>().norm();
  sum_.rejected = estimator_.rejected();
  ++n_;
  return e;
}

Estimation::Errors Estimation::errors() const {
  Errors e = sum_;
  const double n = std::max<double>(1.0, static_cast<double>(n_));
  e.velocity = std::sqrt(e.velocity / n);
  e.height = std::sqrt(e.height / n);
  e.tilt = std::sqrt(e.tilt / n);
  return e;
}

void SlipLog::add(const Plant& plant, const Estimation* est) {
  const PlantParams& p = plant.params();
  bool past = true;
  for (int leg = 0; leg < kLegs; ++leg) {
    const FootContact& c = plant.contacts()[leg];
    const bool on = c.x >= p.strip_from && c.x <= p.strip_to, load = c.load > kLoad, slides = load && c.slide > kSlide;
    past = past && c.x > p.strip_to;
    loaded += on && load;
    sliding += on && slides;
    if (!est) continue;
    const bool released = est->estimator().released()[leg];
    sliding_rejected += on && slides && released;
    sliding_unloaded += on && slides && !est->estimator().loaded()[leg];
    rejected += released;
    rejected_sliding += released && slides;
  }
  if (loaded == 0 || past) return;
  ++cycles;
  if (!est) return;
  const double e = est->velocity_error();
  error2 += e * e;
  error_max = std::max(error_max, e);
}

Score run_lockstep(Plant& plant, Controller& ctrl, const Episode& ep, const VelocityCommand& cmd, double push, double seconds,
                   PlanTiming timing, double push_duration, Estimation* estimation, std::uint64_t seed, SlipLog* slip) {
  plant.reset(ep.dq, ep.dv);
  RobotState s = estimation ? estimation->reset(plant, seed) : plant.state();
  ctrl.reset(s);
  Scorer scorer(cmd, plant.dt());
  const auto steps = std::lround(seconds / plant.dt()), k_push = std::lround(ep.t_push / plant.dt());
  for (long k = 0; k < steps; ++k) {
    if (push != 0.0 && k == k_push) {
      if (push_duration > 0.0) {
        plant.push({0.0, push * ep.side}, push_duration);
      } else {
        plant.push({0.0, push * ep.side});
        if (!estimation) s = plant.state();
      }
    }
    const bool due = timing == PlanTiming::kWhenDue ? ctrl.plan_due(s.tick, plant.dt()) : ctrl.Controller::plan_due(s.tick, plant.dt());
    // On the wall clock the estimate reaches the plan thread only after the control cycle that made it.
    const bool plan_last = estimation && timing == PlanTiming::kFixedRate && k > 0;
    if (due && !plan_last) ctrl.plan(s, cmd);
    const JointVec wanted = ctrl.torque(s, cmd);
    if (due && plan_last) ctrl.plan(s, cmd);
    const JointVec tau = plant.step(wanted);
    const RobotState after = plant.state();
    scorer.add(after, tau);
    const bool fell = plant.fallen();
    if (!fell || slip) s = estimation ? estimation->update(plant) : after;
    if (slip) slip->add(plant, estimation);
    if (fell) return scorer.score(true, after.time);
  }
  return scorer.score(false, 0.0);
}

}  // namespace legged
