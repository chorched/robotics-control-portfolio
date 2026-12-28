#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <thread>

#include "legged_control_loop/latest_value.hpp"
#include "legged_control_loop/periodic_loop.hpp"
#include "legged_control_loop/policy.hpp"

using namespace legged;

TEST(LatestValue, ReturnsInitialThenNewest) {
  LatestValue<int> v(7);
  EXPECT_EQ(v.read(), 7);
  v.write(1);
  v.write(2);
  v.write(3);
  EXPECT_EQ(v.read(), 3);
  EXPECT_EQ(v.read(), 3);
}

// A torn value would show up as two halves that differ; an old value as a counter that goes back.
TEST(LatestValue, NeverTornNeverOlder) {
  struct Pair {
    std::array<std::uint64_t, 32> a{};
  };
  LatestValue<Pair> v;
  std::atomic<bool> done{false};
  constexpr std::uint64_t kWrites = 300000;
  std::thread writer([&] {
    Pair p;
    for (std::uint64_t i = 1; i <= kWrites; ++i) {
      p.a.fill(i);
      v.write(p);
    }
    done = true;
  });
  std::uint64_t last = 0;
  bool ok = true;
  while (!done) {
    const Pair& p = v.read();
    for (auto x : p.a) ok = ok && x == p.a[0];
    ok = ok && p.a[0] >= last;
    last = p.a[0];
  }
  writer.join();
  EXPECT_TRUE(ok);
  EXPECT_EQ(v.read().a[0], kWrites);
}

TEST(PeriodicLoop, RunsEverySlotWhenFast) {
  PeriodicLoop loop(2'000'000, 100, Overrun::kSkip);
  std::atomic<bool> stop{false};
  std::uint64_t sum = 0;
  loop.run(PeriodicLoop::now_ns() + 2'000'000, stop, [&](std::uint64_t k) { sum += k; });
  const TimingReport r = loop.report();
  EXPECT_EQ(r.scheduled, 100u);
  EXPECT_EQ(loop.log().size() + r.skipped, 100u);
  if (r.skipped == 0) {
    EXPECT_EQ(sum, 4950u);
  }
}

// One cycle of 25 ms in a 10 ms loop: slot 3 ends in slot 5, so slots 4 and 5 are gone and three slots count as missed.
TEST(PeriodicLoop, SkipCountsLostSlots) {
  PeriodicLoop loop(10'000'000, 10, Overrun::kSkip);
  std::atomic<bool> stop{false};
  std::vector<std::uint64_t> ran;
  loop.run(PeriodicLoop::now_ns(), stop, [&](std::uint64_t k) {
    ran.push_back(k);
    if (k == 3) std::this_thread::sleep_for(std::chrono::milliseconds(25));
  });
  EXPECT_EQ(ran, (std::vector<std::uint64_t>{0, 1, 2, 3, 6, 7, 8, 9}));
  EXPECT_EQ(loop.report().scheduled, 10u);
  EXPECT_EQ(loop.report().missed, 3u);
}

TEST(PeriodicLoop, CatchUpLosesNoSlot) {
  PeriodicLoop loop(10'000'000, 10, Overrun::kCatchUp);
  std::atomic<bool> stop{false};
  int n = 0;
  const auto t0 = PeriodicLoop::now_ns();
  loop.run(t0, stop, [&](std::uint64_t k) {
    ++n;
    if (k == 3) std::this_thread::sleep_for(std::chrono::milliseconds(25));
  });
  EXPECT_EQ(n, 10);
  EXPECT_EQ(loop.report().skipped, 0u);
  EXPECT_LT(PeriodicLoop::now_ns() - t0, 105'000'000);  // back on schedule at the end
}

TEST(Percentiles, NearestRank) {
  std::vector<std::int64_t> v;
  for (int i = 1000; i >= 1; --i) v.push_back(i * 1000);
  const Percentiles p = percentiles_us(v);
  EXPECT_DOUBLE_EQ(p.p50, 500);
  EXPECT_DOUBLE_EQ(p.p99, 990);
  EXPECT_DOUBLE_EQ(p.p999, 999);
  EXPECT_DOUBLE_EQ(p.max, 1000);
}

TEST(Motor, ClipFollowsTorqueSpeedLine) {
  const MotorLimits m;
  JointVec tau = JointVec::Constant(200), qd = JointVec::Zero();
  qd[1] = 5.0;   // 120 (1 - 5/7.5) = 40
  qd[2] = -5.0;  // braking side: torque limit
  const JointVec out = clip_dc_motor(m, tau, qd);
  EXPECT_DOUBLE_EQ(out[0], 80);
  EXPECT_NEAR(out[1], 40, 1e-12);
  EXPECT_DOUBLE_EQ(out[2], 80);
}

// Same outputs as the Python network on 1000 random observations. Needs LEGGED_POLICY=<name>.yaml from tools/export_policy.py.
TEST(Policy, MatchesPythonNetwork) {
  const char* path = std::getenv("LEGGED_POLICY");
  if (!path) GTEST_SKIP() << "LEGGED_POLICY is not set";
  Policy p = Policy::load(path);
  std::string fixture(path);
  fixture.replace(fixture.rfind(".yaml"), 5, ".fixture.bin");
  std::ifstream f(fixture, std::ios::binary);
  ASSERT_TRUE(f);
  Eigen::VectorXd x(p.net().inputs()), y(kJoints);
  double worst = 0;
  int n = 0;
  while (f.read(reinterpret_cast<char*>(x.data()), x.size() * 8) && f.read(reinterpret_cast<char*>(y.data()), y.size() * 8)) {
    worst = std::max(worst, (p.net().forward(x) - y).cwiseAbs().maxCoeff());
    ++n;
  }
  RecordProperty("worst", std::to_string(worst));
  printf("%d observations, largest difference %.3g\n", n, worst);
  EXPECT_EQ(n, 1000);
  EXPECT_LE(worst, 1e-9);
}
