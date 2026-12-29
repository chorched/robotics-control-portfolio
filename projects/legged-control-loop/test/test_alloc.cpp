// The control step must not allocate. Counts the calls of malloc and its relatives in this process (glibc only).
// Needs the robot model and a policy: LEGGED_MODEL=scene.xml LEGGED_POLICY=policy.yaml. Skipped without them.
#include <gtest/gtest.h>

#include <cstdlib>
#include <string>

#include "legged_control_loop/state_estimator.hpp"
#include "legged_control_loop/trot_controller.hpp"

namespace {
bool counting = false;
long allocations = 0;
}  // namespace

extern "C" {
void* __libc_malloc(std::size_t);
void* __libc_calloc(std::size_t, std::size_t);
void* __libc_realloc(void*, std::size_t);
void* __libc_memalign(std::size_t, std::size_t);
void* malloc(std::size_t n) {
  allocations += counting;
  return __libc_malloc(n);
}
void* calloc(std::size_t k, std::size_t n) {
  allocations += counting;
  return __libc_calloc(k, n);
}
void* realloc(void* p, std::size_t n) {
  allocations += counting;
  return __libc_realloc(p, n);
}
void* aligned_alloc(std::size_t a, std::size_t n) {
  allocations += counting;
  return __libc_memalign(a, n);
}
}

using namespace legged;

TEST(Allocation, TheCounterWorks) {
  allocations = 0;
  counting = true;
  void* volatile p = std::malloc(100);
  counting = false;
  std::free(p);
  EXPECT_EQ(allocations, 1);
}

// From the first tick, through stance, both diagonal pairs and a push.
TEST(Allocation, NoneInTheControlStep) {
  const char *model = std::getenv("LEGGED_MODEL"), *policy = std::getenv("LEGGED_POLICY");
  if (!model || !policy) GTEST_SKIP() << "set LEGGED_MODEL and LEGGED_POLICY";
  for (const std::string& name : {std::string("mpc"), std::string(policy)}) {
    Plant plant(model);
    const auto ctrl = make_controller(name, plant);
    ctrl->reset(plant.state());
    const VelocityCommand cmd{0.5, 0.0, 0.0};
    allocations = 0;
    for (int k = 0; k < 1500; ++k) {
      if (k == 1000) plant.push({0.0, 1.0});
      const RobotState s = plant.state();
      if (ctrl->plan_due(s.tick, plant.dt())) ctrl->plan(s, cmd);
      counting = true;
      const JointVec tau = ctrl->torque(s, cmd);
      counting = false;
      plant.step(tau);
    }
    EXPECT_FALSE(plant.fallen());
    EXPECT_EQ(allocations, 0) << name;
  }
}

TEST(Allocation, NoneInTheEstimator) {
  const char* model = std::getenv("LEGGED_MODEL");
  if (!model) GTEST_SKIP() << "set LEGGED_MODEL";
  Plant plant(model);
  SensorModel sensors;
  StateEstimator est(plant.model());
  sensors.reset(0);
  est.reset(sensors.read(plant));
  allocations = 0;
  for (int k = 0; k < 100; ++k) {
    plant.step(JointVec::Zero());
    const SensorData d = sensors.read(plant);
    counting = true;
    est.update(d, plant.dt());
    counting = false;
  }
  EXPECT_EQ(allocations, 0);
}
