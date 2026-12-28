// Needs the robot model and a policy: LEGGED_MODEL=scene.xml LEGGED_POLICY=policy.yaml. Skipped without them.
#include <gtest/gtest.h>

#include <chrono>
#include <cstdlib>
#include <memory>
#include <thread>

#include "legged_control_loop/realtime.hpp"
#include "legged_control_loop/trot_controller.hpp"

using namespace legged;

namespace {

class Sim : public testing::Test {
 protected:
  void SetUp() override {
    const char *model = std::getenv("LEGGED_MODEL"), *policy = std::getenv("LEGGED_POLICY");
    if (!model || !policy) GTEST_SKIP() << "set LEGGED_MODEL and LEGGED_POLICY";
    plant = std::make_unique<Plant>(model);
    walker = std::make_unique<PolicyController>(Policy::load(policy));
  }
  std::unique_ptr<Plant> plant;
  std::unique_ptr<PolicyController> walker;
};

// Holds the default stance, and takes as long as it is told to.
class SlowStand : public Controller {
 public:
  explicit SlowStand(std::chrono::microseconds work) : work_(work) {}
  double plan_period() const override { return 0.02; }
  void reset(const RobotState&) override {}
  void plan(const RobotState&, const VelocityCommand&) override {}
  JointVec torque(const RobotState& s, const VelocityCommand&) override {
    std::this_thread::sleep_for(work_);
    return pd_torque({default_stance(), JointVec::Constant(80.0), JointVec::Constant(4.5)}, s.q, s.qd);
  }

 private:
  std::chrono::microseconds work_;
};

}  // namespace

TEST_F(Sim, ResetIsRepeatable) {
  const RobotState a = plant->state();
  for (int i = 0; i < 50; ++i) plant->step(JointVec::Constant(5.0));
  EXPECT_NE(plant->state().q, a.q);
  plant->reset();
  EXPECT_EQ(plant->state().tick, 0u);
  EXPECT_EQ(plant->state().q, a.q);
  EXPECT_EQ(plant->state().position, a.position);
}

TEST_F(Sim, PushChangesOnlyTheHorizontalVelocity) {
  const RobotState a = plant->state();
  plant->push({0.3, -0.7});
  const RobotState b = plant->state();
  EXPECT_NEAR(b.linear_velocity.x() - a.linear_velocity.x(), 0.3, 1e-12);
  EXPECT_NEAR(b.linear_velocity.y() - a.linear_velocity.y(), -0.7, 1e-12);
  EXPECT_EQ(b.linear_velocity.z(), a.linear_velocity.z());
  EXPECT_EQ(b.q, a.q);
}

TEST_F(Sim, MotorLimitIsApplied) { EXPECT_LE(plant->step(JointVec::Constant(500.0)).maxCoeff(), 80.0); }

TEST_F(Sim, FallsWithoutTorque) {
  for (int i = 0; i < 1000 && !plant->fallen(); ++i) plant->step(JointVec::Zero());
  EXPECT_TRUE(plant->fallen());
}

// Numbers are equal when every cycle is on time. A busy test machine may delay some, so the test asks for less.
TEST_F(Sim, WallClockMatchesLockstep) {
  RunOptions opt;
  opt.seconds = 5.0;
  opt.command = {0.5, 0.0, 0.0};
  opt.episode.t_push = 3.0;
  opt.push = 0.5;
  const Score lock = run_lockstep(*plant, *walker, opt.episode, opt.command, opt.push, opt.seconds);
  const RunResult wall = RealtimeLoop(*plant, *walker, opt).run();
  std::printf("velocity error %.17g, lockstep %.17g; %llu of %llu steps used an old torque\n", wall.score.v_err, lock.v_err,
              static_cast<unsigned long long>(wall.stale_steps), static_cast<unsigned long long>(wall.steps));
  EXPECT_FALSE(lock.fell);
  EXPECT_FALSE(wall.score.fell);
  EXPECT_EQ(wall.steps, 2500u);
  EXPECT_NEAR(wall.score.v_err, lock.v_err, 0.03);
}

// The claim behind the timing results: without an old torque or an old plan, the wall-clock run is the simulation that
// waits, bit for bit. Short runs, because one late cycle spoils a run; skipped if the machine is too busy for a clean one.
TEST_F(Sim, CleanWallClockRunIsBitForBitTheSame) {
  TrotController trot(plant->model(), plant->dt());
  for (Controller* ctrl : {static_cast<Controller*>(walker.get()), static_cast<Controller*>(&trot)}) {
    RunOptions opt;
    opt.seconds = 2.0;
    opt.command = {0.5, 0.0, 0.0};
    opt.episode.t_push = 1.0;
    opt.push = 0.5;
    const auto last_state = [&] { return plant->state(); };
    run_lockstep(*plant, *ctrl, opt.episode, opt.command, opt.push, opt.seconds, PlanTiming::kFixedRate);
    const RobotState expected = last_state();
    int clean = 0;
    for (int i = 0; i < 20 && clean < 2; ++i) {
      const RunResult r = RealtimeLoop(*plant, *ctrl, opt).run();
      if (r.stale_steps != 0 || r.stale_plans != 0) continue;
      ++clean;
      EXPECT_EQ(last_state().position, expected.position);
      EXPECT_EQ(last_state().q, expected.q);
      EXPECT_EQ(last_state().qd, expected.qd);
    }
    std::printf("%s: %d clean runs\n", ctrl == &trot ? "trot" : "policy", clean);
    if (clean == 0) GTEST_SKIP() << "no run without a late cycle";
  }
}

TEST_F(Sim, SimulatorDoesNotWaitForASlowController) {
  SlowStand slow(std::chrono::milliseconds(5));  // 2.5 control periods
  RunOptions opt;
  opt.seconds = 1.0;
  const std::int64_t t0 = PeriodicLoop::now_ns();
  const RunResult r = RealtimeLoop(*plant, slow, opt).run();
  const double wall = static_cast<double>(PeriodicLoop::now_ns() - t0) * 1e-9;
  EXPECT_EQ(r.steps, 500u);
  EXPECT_LT(wall, 1.5);
  EXPECT_GT(r.control.miss_rate(), 0.9);
  EXPECT_GT(r.stale_steps, 250u);
  EXPECT_GE(r.max_staleness, 2u);
}
