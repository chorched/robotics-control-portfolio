// Needs the robot model: LEGGED_MODEL=scene.xml. Skipped without it.
#include <gtest/gtest.h>

#include <cstdlib>
#include <memory>
#include <random>
#include <vector>

#include "legged_control_loop/episode.hpp"
#include "legged_control_loop/realtime.hpp"
#include "legged_control_loop/trot_controller.hpp"

using namespace legged;

class Estimator : public ::testing::Test {
 protected:
  void SetUp() override {
    const char* model = std::getenv("LEGGED_MODEL");
    if (!model) GTEST_SKIP() << "set LEGGED_MODEL";
    plant = std::make_unique<Plant>(model);
  }
  std::unique_ptr<Plant> plant;
};

TEST_F(Estimator, AccelerometerSeesTheSpreadPushAndNothingInFreeFall) {
  for (int i = 0; i < 5; ++i) plant->step(JointVec::Zero());  // the feet start above the floor
  const RobotState before = plant->state();
  if (before.position.z() < 0.58) GTEST_SKIP() << "already on the floor";
  EXPECT_LT(plant->specific_force().norm(), 1.0);
  plant->push({0.0, 0.3}, 0.02);
  plant->step(JointVec::Zero());
  EXPECT_NEAR(plant->specific_force().y(), 15.0, 1.0);
}

TEST_F(Estimator, SpreadPushChangesTheVelocityByTheSameAmount) {
  const double v0 = plant->state().linear_velocity.y();
  plant->push({0.0, 0.1}, 0.01);
  for (int i = 0; i < 8; ++i) plant->step(JointVec::Zero());
  EXPECT_NEAR(plant->state().linear_velocity.y() - v0, 0.1, 0.01);
}

TEST_F(Estimator, SameSeedSameSamples) {
  SensorModel a, b;
  a.reset(7);
  b.reset(7);
  const SensorData x = a.read(*plant), y = b.read(*plant);
  EXPECT_EQ(x.accel, y.accel);
  EXPECT_EQ(x.q, y.q);
  b.reset(8);
  EXPECT_NE(x.accel, b.read(*plant).accel);
}

// The filter runs beside a controller that uses the true state, so its errors cannot feed back.
TEST_F(Estimator, FollowsAPushedTrot) {
  TrotController trot(plant->model(), plant->dt());
  Estimation est(*plant);
  const VelocityCommand cmd{0.5, 0.0, 0.0};
  est.reset(*plant, 1);
  trot.reset(plant->state());
  for (int k = 0; k < 3000; ++k) {
    if (k == 1500) plant->push({0.0, 1.5}, 0.1);
    const RobotState s = plant->state();
    if (trot.plan_due(s.tick, plant->dt())) trot.plan(s, cmd);
    plant->step(trot.torque(s, cmd));
    est.update(*plant);
  }
  ASSERT_FALSE(plant->fallen());
  const Estimation::Errors e = est.errors();
  EXPECT_LT(e.velocity, 0.05);
  EXPECT_LT(e.velocity_max, 0.25);
  EXPECT_LT(e.tilt, 0.01);
  EXPECT_LT(e.height, 0.03);
}

// Neither a missing sample nor a repeated one may upset the filter: both happen on the wall clock.
TEST_F(Estimator, SurvivesSkippedAndRepeatedSamples) {
  TrotController trot(plant->model(), plant->dt());
  SensorModel sensors;
  StateEstimator est(plant->model());
  sensors.reset(1);
  est.reset(sensors.read(*plant));
  trot.reset(plant->state());
  double worst = 0.0;
  for (int k = 1; k <= 2000; ++k) {
    const RobotState s = plant->state();
    if (trot.plan_due(s.tick, plant->dt())) trot.plan(s, {0.5, 0.0, 0.0});
    plant->step(trot.torque(s, {0.5, 0.0, 0.0}));
    const SensorData d = sensors.read(*plant);
    if (k % 50 == 0) continue;
    const RobotState a = est.update(d, plant->dt()), b = est.update(d, plant->dt());
    EXPECT_EQ(a.linear_velocity, b.linear_velocity);
    if (k > 500) worst = std::max(worst, (a.linear_velocity - plant->state().linear_velocity).head<2>().norm());
  }
  EXPECT_LT(worst, 0.25);
}

TEST_F(Estimator, CleanWallClockRunIsBitForBitTheSame) {
  TrotController trot(plant->model(), plant->dt());
  Estimation est(*plant);
  RunOptions opt;
  opt.seconds = 1.5;
  opt.command = {0.5, 0.0, 0.0};
  opt.episode.t_push = 1.0;
  opt.push = 0.5;
  opt.push_duration = 0.1;
  opt.estimate = true;
  opt.sensor_seed = 3;
  run_lockstep(*plant, trot, opt.episode, opt.command, opt.push, opt.seconds, PlanTiming::kFixedRate, opt.push_duration, &est, opt.sensor_seed);
  const RobotState expected = plant->state();
  int clean = 0;
  for (int i = 0; i < 20 && clean < 2; ++i) {
    const RunResult r = RealtimeLoop(*plant, trot, opt).run();
    EXPECT_FALSE(r.score.fell);
    if (r.stale_steps != 0 || r.stale_plans != 0) continue;
    ++clean;
    EXPECT_EQ(plant->state().position, expected.position);
    EXPECT_EQ(plant->state().q, expected.q);
  }
  std::printf("%d clean runs\n", clean);
  if (clean == 0) GTEST_SKIP() << "no run without a late cycle";
}

// The estimator and the controller get nothing but sensor samples and the robot model. Record the samples of a closed-loop
// run, then feed them to a second pair with a model of its own and no simulated robot: every torque must be the same.
TEST_F(Estimator, SensorSamplesAloneGiveTheSameTorques) {
  const VelocityCommand cmd{0.5, 0.0, 0.0};
  std::vector<SensorData> samples;
  std::vector<JointVec> torques;
  const auto cycle = [&cmd](TrotController& trot, const RobotState& s) {
    if (trot.plan_due(s.tick, 0.002)) trot.plan(s, cmd);
    return trot.torque(s, cmd);
  };
  {
    TrotController trot(plant->model(), 0.002);
    StateEstimator est(plant->model());
    SensorModel sensors;
    sensors.reset(5);
    samples.push_back(sensors.read(*plant));
    RobotState s = est.reset(samples.back());
    trot.reset(s);
    for (int k = 0; k < 3000; ++k) {
      if (k == 1500) plant->push({0.0, 1.5}, 0.1);
      torques.push_back(cycle(trot, s));
      plant->step(torques.back());
      samples.push_back(sensors.read(*plant));
      s = est.update(samples.back(), 0.002);
    }
    ASSERT_FALSE(plant->fallen());
  }
  plant.reset();  // destroys the simulated robot
  const ModelPtr model = load_model(std::getenv("LEGGED_MODEL"), {});
  TrotController trot(model.get(), 0.002);
  StateEstimator est(model.get());
  RobotState s = est.reset(samples.front());
  trot.reset(s);
  for (std::size_t k = 0; k < torques.size(); ++k) {
    ASSERT_EQ(cycle(trot, s), torques[k]) << "tick " << k;
    s = est.update(samples[k + 1], 0.002);
  }

  // Once more with the simulated robot present and its model shared, as in the exams, but with a random true state.
  plant = std::make_unique<Plant>(std::getenv("LEGGED_MODEL"));
  TrotController beside(plant->model(), 0.002);
  StateEstimator filter(plant->model());
  std::mt19937_64 rng(1);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  const auto scramble = [&] {
    JointVec dq, tau;
    for (int j = 0; j < kJoints; ++j) dq[j] = u(rng), tau[j] = 80 * u(rng);
    plant->reset(dq, {3 * u(rng), 3 * u(rng)});
    plant->step(tau);
  };
  scramble();
  s = filter.reset(samples.front());
  beside.reset(s);
  for (std::size_t k = 0; k < torques.size(); ++k) {
    scramble();
    ASSERT_EQ(cycle(beside, s), torques[k]) << "tick " << k;
    s = filter.update(samples[k + 1], 0.002);
  }
}

// Walking on a strip with little friction, and beside the strip. A foot that lands still moves for a moment on any floor.
TEST_F(Estimator, FeetSlideOnTheSlipperyStripOnly) {
  const auto share = [](double from, double to) {
    PlantParams p;
    p.strip_from = from;
    p.strip_to = to;
    p.strip_friction = 0.30;
    Plant robot(std::getenv("LEGGED_MODEL"), p);
    TrotController trot(robot.model(), p.dt);
    trot.reset(robot.state());
    double weight = 0.0;
    int loaded = 0, sliding = 0;
    for (int k = 0; k < 1500; ++k) {
      const RobotState s = robot.state();
      if (trot.plan_due(s.tick, p.dt)) trot.plan(s, {0.5, 0.0, 0.0});
      robot.step(trot.torque(s, {0.5, 0.0, 0.0}));
      if (k < 500) continue;
      for (const FootContact& c : robot.contacts()) {
        weight += c.load / 1000.0;
        loaded += c.load > SlipLog::kLoad;
        sliding += c.load > SlipLog::kLoad && c.slide > SlipLog::kSlide;
      }
    }
    EXPECT_FALSE(robot.fallen()) << from;
    EXPECT_NEAR(weight, 52.1 * 9.81, 15.0) << from << " height " << robot.state().position.z();  // on average the floor carries the robot
    return static_cast<double>(sliding) / loaded;
  };
  const double on = share(-5.0, 5.0), beside = share(50.0, 60.0);
  std::printf("sliding: %.3f on the strip, %.3f beside it\n", on, beside);
  EXPECT_GT(on, 0.3);
  EXPECT_LT(beside, 0.15);
}
