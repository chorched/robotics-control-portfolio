// Runs test episodes with the simulator waiting for the controller, and prints one CSV row per episode.
// lockstep_exam MODEL.xml POLICY.yaml|mpc EPISODES.bin PUSH [FIRST LAST [fixed]]
// With "fixed" the controller plans once per plan period only, as it does on the wall clock.
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>

#include "legged_control_loop/episode.hpp"
#include "legged_control_loop/trot_controller.hpp"

int main(int argc, char** argv) try {
  using namespace legged;
  if (argc != 5 && argc != 7 && !(argc == 8 && std::string(argv[7]) == "fixed")) {
    std::fprintf(stderr, "usage: %s MODEL.xml POLICY.yaml|mpc EPISODES.bin PUSH [FIRST LAST [fixed]]\n", argv[0]);
    return 2;
  }
  const auto episodes = read_episodes(argv[3]);
  const double push = std::atof(argv[4]);
  const std::size_t first = argc >= 7 ? std::strtoul(argv[5], nullptr, 10) : 0;
  const std::size_t last = argc >= 7 ? std::strtoul(argv[6], nullptr, 10) : episodes.size();
  const PlanTiming timing = argc == 8 ? PlanTiming::kFixedRate : PlanTiming::kWhenDue;
  Plant plant(argv[1]);
  const auto ctrl = make_controller(argv[2], plant);
  for (std::size_t i = first; i < last && i < episodes.size(); ++i) {
    const Score s = run_lockstep(plant, *ctrl, episodes[i], {0.5, 0.0, 0.0}, push, 10.0, timing);
    std::printf("%zu,%d,%.17g,%.17g,%.17g\n", i, s.fell, s.t_fall, s.v_err, s.tau_rms);
  }
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "%s\n", e.what());
  return 1;
}
