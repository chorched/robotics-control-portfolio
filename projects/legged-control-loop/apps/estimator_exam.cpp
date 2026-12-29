// Runs test episodes with the state from the simulator or from the estimator; the simulator waits for the controller.
// estimator_exam MODEL.xml POLICY.yaml|mpc EPISODES.bin PUSH PUSH_SECONDS truth|ERROR_SCALE FIRST LAST [name=value ...]
// The names are the members of EstimatorParams, "seconds", the length of an episode (10), and strip_from, strip_to
// [m] and strip (friction): a strip across the path. With one, slip columns follow the others. The sensor errors of an episode follow from its number.
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>

#include "legged_control_loop/episode.hpp"
#include "legged_control_loop/trot_controller.hpp"

int main(int argc, char** argv) try {
  using namespace legged;
  if (argc < 9) {
    std::fprintf(stderr, "usage: %s MODEL.xml POLICY.yaml|mpc EPISODES.bin PUSH PUSH_SECONDS truth|ERROR_SCALE FIRST LAST [name=value ...]\n", argv[0]);
    return 2;
  }
  EstimatorParams p;
  PlantParams floor;
  const std::map<std::string, double*> names = {{"accel", &p.accel}, {"gyro", &p.gyro}, {"accel_walk", &p.accel_walk}, {"gyro_walk", &p.gyro_walk},
                                                {"slip", &p.slip},   {"free", &p.free}, {"foot", &p.foot},             {"floor", &p.floor},
                                                {"load", &p.load},   {"load_cutoff", &p.load_cutoff}, {"gate", &p.gate}, {"v0", &p.v0},                 {"tilt0", &p.tilt0}, {"z0", &p.z0},
                                                {"strip_from", &floor.strip_from}, {"strip_to", &floor.strip_to}, {"strip", &floor.strip_friction}};
  double seconds = 10.0;
  for (int i = 9; i < argc; ++i) {
    const std::string a = argv[i];
    const auto eq = a.find('=');
    if (a.substr(0, eq) == "seconds") {
      seconds = std::stod(a.substr(eq + 1));
      continue;
    }
    const auto it = names.find(a.substr(0, eq));
    if (eq == std::string::npos || it == names.end()) throw std::runtime_error("unknown parameter " + a);
    *it->second = std::stod(a.substr(eq + 1));
  }
  const auto episodes = read_episodes(argv[3]);
  const std::string source = argv[6];
  const bool strip = floor.strip_to > floor.strip_from;
  Plant plant(argv[1], floor);
  const auto ctrl = make_controller(argv[2], plant);
  std::unique_ptr<Estimation> est;
  if (source != "truth") est = std::make_unique<Estimation>(plant, SensorErrors{}.scaled(std::stod(source)), p);
  if (std::strtoul(argv[7], nullptr, 10) == 0) std::printf("episode,fell,t_fall,v_err,tau_rms,est_v_rms,est_v_max,est_z_rms,est_tilt_rms,est_heading_end,est_xy_end,rejected%s\n",
                                                                strip ? ",loaded,sliding,sliding_rejected,sliding_unloaded,strip_rejected,rejected_sliding,cross_cycles,cross_v_rms,cross_v_max" : "");
  for (std::size_t i = std::strtoul(argv[7], nullptr, 10); i < std::strtoul(argv[8], nullptr, 10) && i < episodes.size(); ++i) {
    SlipLog slip;
    const Score s = run_lockstep(plant, *ctrl, episodes[i], {0.5, 0.0, 0.0}, std::atof(argv[4]), seconds, PlanTiming::kWhenDue, std::atof(argv[5]), est.get(), i, strip ? &slip : nullptr);
    const Estimation::Errors e = est ? est->errors() : Estimation::Errors{};
    std::printf("%zu,%d,%.17g,%.17g,%.17g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%llu", i, s.fell, s.t_fall, s.v_err, s.tau_rms, e.velocity, e.velocity_max, e.height,
                e.tilt, e.heading, e.position, static_cast<unsigned long long>(e.rejected));
    if (strip) {
      for (std::uint64_t n : {slip.loaded, slip.sliding, slip.sliding_rejected, slip.sliding_unloaded, slip.rejected, slip.rejected_sliding, slip.cycles})
        std::printf(",%llu", static_cast<unsigned long long>(n));
      std::printf(",%.6g,%.6g", slip.rms(), slip.error_max);
    }
    std::printf("\n");
  }
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "%s\n", e.what());
  return 1;
}
