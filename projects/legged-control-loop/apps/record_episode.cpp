// Records one episode of the trot on estimated states, for tools/render_episode.py. One CSV row every 10 ms:
// time, true qpos (19), true qvel (18), torque (12), push acceleration along y, estimated position (3), estimated
// quaternion (4), estimated velocity (3), centre of mass predicted by the newest MPC solution (10 x 3, estimator's world).
// record_episode MODEL.xml EPISODES.bin INDEX PUSH PUSH_SECONDS SECONDS > OUT.csv
#include <mujoco/mujoco.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>

#include "legged_control_loop/episode.hpp"
#include "legged_control_loop/trot_controller.hpp"

int main(int argc, char** argv) try {
  using namespace legged;
  if (argc != 7) {
    std::fprintf(stderr, "usage: %s MODEL.xml EPISODES.bin INDEX PUSH PUSH_SECONDS SECONDS\n", argv[0]);
    return 2;
  }
  const std::size_t index = std::strtoul(argv[3], nullptr, 10);
  const Episode ep = read_episodes(argv[2]).at(index);
  const double push = std::atof(argv[4]), duration = std::atof(argv[5]), seconds = std::atof(argv[6]);
  const VelocityCommand cmd{0.5, 0.0, 0.0};
  Plant plant(argv[1]);
  TrotController trot(plant.model(), plant.dt());
  Estimation est(plant);
  plant.reset(ep.dq, ep.dv);
  RobotState s = est.reset(plant, index);
  trot.reset(s);
  const long first = std::lround(ep.t_push / plant.dt()), last = first + std::lround(duration / plant.dt());
  const auto print = [](const double* x, int n) {
    for (int i = 0; i < n; ++i) std::printf(",%.9g", x[i]);
  };
  for (long k = 0; k < std::lround(seconds / plant.dt()); ++k) {
    if (k == first) plant.push({0.0, push * ep.side}, duration);
    if (trot.plan_due(s.tick, plant.dt())) trot.plan(s, cmd);
    const JointVec tau = trot.torque(s, cmd);
    if (k % 5 == 0) {
      const Eigen::Matrix<double, 3, MpcParams::N> com = trot.predicted_com();
      const double a = k >= first && k < last ? push * ep.side / duration : 0.0;
      const Eigen::Vector4d quat(s.orientation.w(), s.orientation.x(), s.orientation.y(), s.orientation.z());
      std::printf("%.4f", static_cast<double>(k) * plant.dt());
      print(plant.data()->qpos, 19);
      print(plant.data()->qvel, 18);
      print(tau.data(), kJoints);
      print(&a, 1);
      print(s.position.data(), 3);
      print(quat.data(), 4);
      print(s.linear_velocity.data(), 3);
      print(com.data(), 3 * MpcParams::N);
      std::printf("\n");
    }
    plant.step(tau);
    if (plant.fallen()) {
      std::fprintf(stderr, "fell\n");
      return 1;
    }
    s = est.update(plant);
  }
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "%s\n", e.what());
  return 1;
}
