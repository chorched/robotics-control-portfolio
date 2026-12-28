// Runs test episodes on the wall clock and prints one CSV row per episode, then the timing of all episodes together.
// realtime_exam MODEL.xml POLICY.yaml|mpc EPISODES.bin PUSH FIRST LAST PHYSICS_CPU,CONTROL_CPU,PLAN_CPU SUMMARY.json
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <stdexcept>
#include <vector>

#include "legged_control_loop/realtime.hpp"
#include "legged_control_loop/trot_controller.hpp"

int main(int argc, char** argv) try {
  using namespace legged;
  if (argc != 9) {
    std::fprintf(stderr, "usage: %s MODEL.xml POLICY.yaml|mpc EPISODES.bin PUSH FIRST LAST CPU,CPU,CPU SUMMARY.json\n", argv[0]);
    return 2;
  }
  const auto episodes = read_episodes(argv[3]);
  const std::size_t first = std::strtoul(argv[5], nullptr, 10), last = std::min(std::strtoul(argv[6], nullptr, 10), episodes.size());
  RunOptions opt;
  opt.command = {0.5, 0.0, 0.0};
  opt.push = std::atof(argv[4]);
  if (std::sscanf(argv[7], "%d,%d,%d", &opt.physics_cpu, &opt.control_cpu, &opt.plan_cpu) != 3) throw std::runtime_error("expected three CPUs");
  avoid_cpus({opt.physics_cpu, opt.control_cpu, opt.plan_cpu});

  Plant plant(argv[1]);
  const auto ctrl = make_controller(argv[2], plant);
  TimingLog physics, control, plan;
  std::size_t falls = 0;
  std::uint64_t steps = 0, stale = 0;
  std::printf("episode,fell,t_fall,v_err,tau_rms,stale_steps,stale_plans,control_missed,plan_missed\n");
  for (std::size_t i = first; i < last; ++i) {
    opt.episode = episodes[i];
    RealtimeLoop loop(plant, *ctrl, opt);
    const RunResult r = loop.run();
    physics.add(loop.physics_loop());
    control.add(loop.control_loop());
    plan.add(loop.plan_loop());
    falls += r.score.fell;
    steps += r.steps;
    stale += r.stale_steps;
    std::printf("%zu,%d,%.17g,%.17g,%.17g,%llu,%llu,%llu,%llu\n", i, r.score.fell, r.score.t_fall, r.score.v_err, r.score.tau_rms,
                static_cast<unsigned long long>(r.stale_steps), static_cast<unsigned long long>(r.stale_plans), static_cast<unsigned long long>(r.control.missed),
                static_cast<unsigned long long>(r.plan.missed));
    std::fflush(stdout);
  }
  std::ofstream out(argv[8]);
  out << "{\n  \"episodes\": " << last - first << ",\n  \"falls\": " << falls << ",\n  \"steps\": " << steps << ",\n  \"stale_steps\": " << stale
      << ",\n  \"physics\": " << to_json(physics.report()) << ",\n  \"control\": " << to_json(control.report())
      << ",\n  \"plan\": " << to_json(plan.report()) << "\n}\n";
  if (!out) throw std::runtime_error("cannot write the summary");
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "%s\n", e.what());
  return 1;
}
