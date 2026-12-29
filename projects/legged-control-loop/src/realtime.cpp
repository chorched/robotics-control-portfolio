#include "legged_control_loop/realtime.hpp"

#include <pthread.h>
#include <sched.h>
#include <sys/prctl.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <filesystem>
#include <functional>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <thread>

namespace legged {
namespace {

std::int64_t to_ns(double seconds) { return std::llround(seconds * 1e9); }

std::uint64_t cycles(double seconds, std::int64_t period_ns) { return static_cast<std::uint64_t>(to_ns(seconds) / period_ns); }

bool pin_to(int cpu) {
  if (cpu < 0) return true;
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(cpu, &set);
  return pthread_setaffinity_np(pthread_self(), sizeof(set), &set) == 0;
}

}  // namespace

RealtimeLoop::RealtimeLoop(Plant& plant, Controller& ctrl, const RunOptions& opt)
    : plant_(plant),
      ctrl_(ctrl),
      opt_(opt),
      dt_ns_(to_ns(plant.dt())),
      plan_ns_(to_ns(ctrl.plan_period())),
      physics_loop_(dt_ns_, cycles(opt.seconds, dt_ns_), Overrun::kCatchUp),
      control_loop_(dt_ns_, cycles(opt.seconds, dt_ns_), Overrun::kSkip),
      plan_loop_(plan_ns_, cycles(opt.seconds, plan_ns_), Overrun::kSkip),
      estimator_(plant.model()),
      command_for_control_(opt.command),
      command_for_plan_(opt.command) {
  if (plan_ns_ % dt_ns_ != 0) throw std::runtime_error("the plan period must be a multiple of the physics step");
}

void RealtimeLoop::set_command(const VelocityCommand& cmd) {
  command_for_control_.write(cmd);
  command_for_plan_.write(cmd);
}

RunResult RealtimeLoop::run() {
  plant_.reset(opt_.episode.dq, opt_.episode.dv);
  const RobotState start_state = plant_.state();
  sensors_.reset(opt_.sensor_seed);
  const SensorData first_sample = sensors_.read(plant_);
  const RobotState first = opt_.estimate ? estimator_.reset(first_sample) : start_state;
  sensors_for_control_.write(first_sample);
  ctrl_.reset(first);
  ctrl_.plan(first, opt_.command);
  torque_.write({ctrl_.torque(first, opt_.command), first.tick});
  state_for_control_.write(first);
  state_for_plan_.write(first);

  RunResult result;
  Scorer scorer(opt_.command, plant_.dt());
  bool fell = false;
  const auto push_tick = static_cast<std::uint64_t>(std::llround(opt_.episode.t_push / plant_.dt()));

  const std::function<void(std::uint64_t)> physics = [&](std::uint64_t) {
    const TorqueCommand& cmd = torque_.read();
    const std::uint64_t now = result.steps, age = now - cmd.tick;
    result.stale_steps += age > 0;
    result.max_staleness = std::max(result.max_staleness, age);
    const JointVec applied = plant_.step(cmd.tau);
    ++result.steps;
    const RobotState after = plant_.state();
    scorer.add(after, applied);
    if (plant_.fallen()) {
      fell = true;
      stop_.store(true);
      return;
    }
    // The controller sees the push in the state of the same tick, as in run_lockstep().
    const bool pushed = opt_.push != 0.0 && result.steps == push_tick;
    const Eigen::Vector2d dv(0.0, opt_.push * opt_.episode.side);
    if (pushed) opt_.push_duration > 0.0 ? plant_.push(dv, opt_.push_duration) : plant_.push(dv);
    const RobotState next = pushed ? plant_.state() : after;
    if (opt_.estimate) {
      sensors_for_control_.write(sensors_.read(plant_));
    } else {
      state_for_control_.write(next);
      state_for_plan_.write(next);
    }
    telemetry_.write({next, applied});
  };
  std::atomic<std::uint64_t> planned_tick{first.tick};  // state behind the newest plan
  const auto plan_ticks = static_cast<std::uint64_t>(plan_ns_ / dt_ns_);
  const std::function<void(std::uint64_t)> control = [&](std::uint64_t) {
    RobotState estimated;
    if (opt_.estimate) {
      estimated = estimator_.update(sensors_for_control_.read(), plant_.dt());
    }
    const RobotState& s = opt_.estimate ? estimated : state_for_control_.read();
    const std::uint64_t known = opt_.estimate && s.tick > 0 ? s.tick - 1 : s.tick;
    result.stale_plans += planned_tick.load(std::memory_order_acquire) != known - known % plan_ticks;
    torque_.write({ctrl_.torque(s, command_for_control_.read()), s.tick});
    if (opt_.estimate) state_for_plan_.write(s);
  };
  const std::function<void(std::uint64_t)> plan = [&](std::uint64_t) {
    const RobotState& s = state_for_plan_.read();
    ctrl_.plan(s, command_for_plan_.read());
    planned_tick.store(s.tick, std::memory_order_release);
  };

  std::atomic<bool> pinned{true};
  const std::int64_t start = PeriodicLoop::now_ns() + 50'000'000;  // time for the threads to start
  const auto launch = [&](PeriodicLoop& loop, std::int64_t offset, int cpu, const std::function<void(std::uint64_t)>& work) {
    return std::thread([&loop, &work, &pinned, this, start, offset, cpu] {
      if (!pin_to(cpu)) pinned.store(false);
      prctl(PR_SET_TIMERSLACK, 1UL);  // default 50 us
      loop.run(start + offset, stop_, work);
    });
  };
  // Physics slot k turns state k into state k + 1. State n * plan_ticks exists after slot n * plan_ticks - 1.
  std::thread plan_thread = launch(plan_loop_, plan_ns_ - dt_ns_ + (opt_.estimate ? opt_.plan_offset_estimate_ns : opt_.plan_offset_ns), opt_.plan_cpu, plan);
  std::thread control_thread = launch(control_loop_, opt_.control_offset_ns, opt_.control_cpu, control);
  std::thread physics_thread = launch(physics_loop_, 0, opt_.physics_cpu, physics);
  physics_thread.join();
  stop_.store(true);
  control_thread.join();
  plan_thread.join();
  if (!pinned.load()) throw std::runtime_error("could not pin a thread to its CPU");

  const RobotState last = plant_.state();
  result.simulated = last.time;
  result.distance = (last.position - start_state.position).head<2>().norm();
  result.score = scorer.score(fell, fell ? last.time : 0.0);
  if (opt_.estimate) {  // the threads have ended
    const RobotState e = estimator_.update(sensors_.read(plant_), plant_.dt());
    const Eigen::Matrix3d D = (e.orientation * last.orientation.conjugate()).normalized().toRotationMatrix();
    result.heading_drift = std::atan2(D(1, 0), D(0, 0));
    result.position_drift = (e.position - last.position).head<2>().norm();
  }
  result.physics = physics_loop_.report();
  result.control = control_loop_.report();
  result.plan = plan_loop_.report();
  return result;
}

void avoid_cpus(std::initializer_list<int> cpus) {
  for (const auto& task : std::filesystem::directory_iterator("/proc/self/task")) {
    const auto tid = static_cast<pid_t>(std::stol(task.path().filename().string()));
    cpu_set_t set;
    if (sched_getaffinity(tid, sizeof(set), &set) != 0) continue;  // the thread has just ended
    for (int c : cpus) {
      if (c >= 0) CPU_CLR(c, &set);
    }
    if (sched_setaffinity(tid, sizeof(set), &set) != 0 && errno != ESRCH) throw std::runtime_error("could not set the CPU affinity");
  }
}

std::string to_json(const TimingReport& t) {
  const auto percentiles = [](const Percentiles& p) {
    std::ostringstream o;
    o << std::fixed << std::setprecision(1) << "{\"p50\": " << p.p50 << ", \"p99\": " << p.p99 << ", \"p99.9\": " << p.p999 << ", \"max\": " << p.max << "}";
    return o.str();
  };
  std::ostringstream o;
  o << "{\"scheduled\": " << t.scheduled << ", \"missed\": " << t.missed << ", \"skipped\": " << t.skipped << ", \"miss_rate\": " << t.miss_rate()
    << ", \"jitter_us\": " << percentiles(t.jitter) << ", \"work_us\": " << percentiles(t.work) << ", \"late_at\": [" << std::fixed << std::setprecision(3);
  for (std::size_t i = 0; i < t.late_at.size(); ++i) o << (i ? ", " : "") << t.late_at[i];
  o << "]}";
  return o.str();
}

std::string to_json(const RunResult& r) {
  std::ostringstream o;
  o << std::setprecision(10) << "{\n  \"fell\": " << (r.score.fell ? "true" : "false") << ",\n  \"t_fall\": " << r.score.t_fall
    << ",\n  \"simulated_s\": " << r.simulated << ",\n  \"distance_m\": " << r.distance << ",\n  \"v_err\": " << r.score.v_err
    << ",\n  \"tau_rms\": " << r.score.tau_rms << ",\n  \"steps\": " << r.steps << ",\n  \"stale_steps\": " << r.stale_steps
    << ",\n  \"max_staleness\": " << r.max_staleness << ",\n  \"stale_plans\": " << r.stale_plans << ",\n  \"heading_drift_rad\": " << r.heading_drift << ",\n  \"position_drift_m\": " << r.position_drift
    << ",\n  \"physics\": " << to_json(r.physics) << ",\n  \"control\": " << to_json(r.control)
    << ",\n  \"plan\": " << to_json(r.plan) << "\n}\n";
  return o.str();
}

}  // namespace legged
