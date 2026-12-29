// With RunOptions::estimate the physics thread hands over sensor samples instead of the state. The control thread
// estimates the state from every sample and passes it on to the plan thread, which therefore starts after the control
// thread; its plan is used one control period later.
//
// Runs a controller against the simulated robot on the wall clock: the simulator does not wait for the controller.
//
// Three threads, each with its own fixed rate. They exchange only the newest value and never wait for each other:
//
//   physics  every dt           newest torque -> one simulation step -> state
//   control  every dt           newest state, newest plan -> torque
//   plan     every plan period  newest state -> plan (network or MPC)
//
// Within one period the threads start one after the other (see RunOptions). When no step uses an old torque and no
// control cycle an old plan (RunResult), the controller has seen exactly the states it sees in run_lockstep() with
// PlanTiming::kFixedRate, and the result is the same number for number. Whatever differs is an effect of timing. With PlanTiming::kWhenDue this holds only for a
// controller that asks for no extra plans: the policy does not, the trot asks for one at every change of the stance feet.
#pragma once

#include <atomic>
#include <cstdint>
#include <initializer_list>
#include <string>

#include "legged_control_loop/controller.hpp"
#include "legged_control_loop/episode.hpp"
#include "legged_control_loop/latest_value.hpp"
#include "legged_control_loop/periodic_loop.hpp"
#include "legged_control_loop/plant.hpp"
#include "legged_control_loop/sensors.hpp"
#include "legged_control_loop/state_estimator.hpp"

namespace legged {

struct RunOptions {
  double seconds = 10.0;
  VelocityCommand command;  // until set_command() is called; the score refers to this one
  Episode episode;
  double push = 0.0;  // [m/s]
  double push_duration = 0.0;  // [s], 0: at once
  bool estimate = false;       // the controller gets the estimated state
  std::uint64_t sensor_seed = 0;
  // Start of the plan and control cycles after the start of the physics step that produces their state.
  std::int64_t plan_offset_ns = 300'000;
  std::int64_t control_offset_ns = 1'000'000;
  std::int64_t plan_offset_estimate_ns = 1'500'000;  // instead of plan_offset_ns when estimating
  int physics_cpu = -1, control_cpu = -1, plan_cpu = -1;  // -1: not pinned
};

struct RunResult {
  Score score;
  double simulated = 0.0;  // [s]
  double distance = 0.0;   // straight line, horizontal [m]
  // Physics steps that had to use a torque computed from an older state than the newest one.
  std::uint64_t steps = 0, stale_steps = 0, max_staleness = 0;
  // Control cycles that had to use another plan than the one from the first state of the current plan period: the plan
  // was not ready yet, or the plan thread had started before that state was there. Neither is a missed cycle.
  // When estimating: the plan from the first state of the period that holds the previous control tick.
  std::uint64_t stale_plans = 0;
  // Estimate minus truth after the last step, only when estimating: heading [rad, in +-pi], horizontal position [m].
  double heading_drift = 0.0, position_drift = 0.0;
  TimingReport physics, control, plan;
};

struct Telemetry {
  RobotState state;
  JointVec torque = JointVec::Zero();
};

class RealtimeLoop {
 public:
  // The plant and the controller must outlive the loop, and nobody else may use them during run().
  RealtimeLoop(Plant& plant, Controller& ctrl, const RunOptions& opt);

  // Blocks until the time is up, the robot has fallen or request_stop() was called. Call once.
  RunResult run();
  void request_stop() { stop_.store(true); }

  // While run() is active. Each of the two may be used by one thread.
  void set_command(const VelocityCommand& cmd);
  const Telemetry& telemetry() { return telemetry_.read(); }

  const PeriodicLoop& physics_loop() const { return physics_loop_; }
  const PeriodicLoop& control_loop() const { return control_loop_; }
  const PeriodicLoop& plan_loop() const { return plan_loop_; }

 private:
  struct TorqueCommand {
    JointVec tau = JointVec::Zero();
    std::uint64_t tick = 0;  // tick of the state it was computed from
  };

  Plant& plant_;
  Controller& ctrl_;
  RunOptions opt_;
  std::int64_t dt_ns_, plan_ns_;
  PeriodicLoop physics_loop_, control_loop_, plan_loop_;
  std::atomic<bool> stop_{false};
  // One writer and one reader each.
  LatestValue<RobotState> state_for_control_, state_for_plan_;
  LatestValue<SensorData> sensors_for_control_;
  SensorModel sensors_;       // physics thread
  StateEstimator estimator_;  // control thread
  LatestValue<TorqueCommand> torque_;
  LatestValue<VelocityCommand> command_for_control_, command_for_plan_;
  LatestValue<Telemetry> telemetry_;
};

// Keeps every thread the process has now, and the threads they create later, off these CPUs. Negative entries are ignored.
void avoid_cpus(std::initializer_list<int> cpus);

std::string to_json(const TimingReport& t);
std::string to_json(const RunResult& r);

}  // namespace legged
