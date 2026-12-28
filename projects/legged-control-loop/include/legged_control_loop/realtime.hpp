// Runs a controller against the simulated robot on the wall clock: the simulator does not wait for the controller.
//
// Three threads, each with its own fixed rate. They exchange only the newest value and never wait for each other:
//
//   physics  every dt           newest torque -> one simulation step -> state
//   control  every dt           newest state, newest plan -> torque
//   plan     every plan period  newest state -> plan (network or MPC)
//
// Within one period the threads start one after the other (see RunOptions). When every cycle is on time, the
// controller sees exactly the states it sees in run_lockstep(), and the result is the same number for number.
// Whatever differs is therefore an effect of timing.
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

namespace legged {

struct RunOptions {
  double seconds = 10.0;
  VelocityCommand command;  // until set_command() is called; the score refers to this one
  Episode episode;
  double push = 0.0;  // [m/s]
  // Start of the plan and control cycles after the start of the physics step that produces their state.
  std::int64_t plan_offset_ns = 300'000;
  std::int64_t control_offset_ns = 1'000'000;
  int physics_cpu = -1, control_cpu = -1, plan_cpu = -1;  // -1: not pinned
};

struct RunResult {
  Score score;
  double simulated = 0.0;  // [s]
  double distance = 0.0;   // straight line, horizontal [m]
  // Physics steps that had to use a torque computed from an older state than the newest one.
  std::uint64_t steps = 0, stale_steps = 0, max_staleness = 0;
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
  LatestValue<TorqueCommand> torque_;
  LatestValue<VelocityCommand> command_for_control_, command_for_plan_;
  LatestValue<Telemetry> telemetry_;
};

// Keeps every thread the process has now, and the threads they create later, off these CPUs. Negative entries are ignored.
void avoid_cpus(std::initializer_list<int> cpus);

std::string to_json(const TimingReport& t);
std::string to_json(const RunResult& r);

}  // namespace legged
