// Test episodes: 10 s of walking with one lateral push, scored the same way for every controller.
#pragma once

#include <string>
#include <vector>

#include "legged_control_loop/controller.hpp"
#include "legged_control_loop/plant.hpp"
#include "legged_control_loop/state_estimator.hpp"

namespace legged {

struct Episode {
  JointVec dq = JointVec::Zero();
  Eigen::Vector2d dv = Eigen::Vector2d::Zero();
  double side = 1.0;    // direction of the push along world y
  double t_push = 5.0;  // [s]
};

struct Score {
  bool fell = false;
  double t_fall = 0.0;
  double v_err = 0.0;  // mean of |v_xy - command| in the body frame, from 2 s to the end [m/s]
  double tau_rms = 0.0;
};

// Collects the score from the states of one episode, given in order.
class Scorer {
 public:
  Scorer(const VelocityCommand& cmd, double dt);
  void add(const RobotState& after_step, const JointVec& tau);
  Score score(bool fell, double t_fall) const;

 private:
  VelocityCommand cmd_;
  std::uint64_t sample_, first_;
  double err_ = 0.0, tau2_ = 0.0;
  std::uint64_t n_err_ = 0, n_ = 0;
};

// Rows of 16 little-endian float64: dq (12), dv (2), side, t_push. Written by tools/export_episodes.py.
std::vector<Episode> read_episodes(const std::string& path);

// When the simulator waits for the controller, plan whenever the controller asks (Controller::plan_due), or only once
// per plan period, like the plan thread of RealtimeLoop. The two differ for a controller that asks for extra plans.
enum class PlanTiming { kWhenDue, kFixedRate };

// Gives the controller the estimated state instead of the simulated one, and compares the two.
class Estimation {
 public:
  Estimation(const Plant& plant, const SensorErrors& e = {}, const EstimatorParams& p = {})
      : sensors_(e), estimator_(plant.model(), p), dt_(plant.dt()) {}
  RobotState reset(const Plant& plant, std::uint64_t seed);
  RobotState update(const Plant& plant);  // after every step

  struct Errors {
    double velocity = 0.0, velocity_max = 0.0;  // horizontal, body frame, rms and largest [m/s]
    double height = 0.0;                        // rms [m]
    double tilt = 0.0;                          // rms [rad]
    double heading = 0.0, position = 0.0;       // at the end [rad], [m]
    std::uint64_t rejected = 0;
  };
  Errors errors() const;

 private:
  SensorModel sensors_;
  StateEstimator estimator_;
  double dt_;
  Errors sum_;
  std::uint64_t n_ = 0;
};

// The simulator waits for the controller, so its computing time does not matter.
Score run_lockstep(Plant& plant, Controller& ctrl, const Episode& ep, const VelocityCommand& cmd, double push, double seconds = 10.0,
                   PlanTiming timing = PlanTiming::kWhenDue, double push_duration = 0.0, Estimation* estimation = nullptr, std::uint64_t seed = 0);

}  // namespace legged
