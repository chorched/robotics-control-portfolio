#include <gtest/gtest.h>

#include "legged_control_loop/qp.hpp"
#include "legged_control_loop/trot_controller.hpp"

using namespace legged;

// min |x - (3, 1)|^2 / 2  s.t.  x0 <= 2,  x0 + x1 = 2.5   ->   x = (2, 0.5)
TEST(DenseQp, BoundAndEquality) {
  DenseQp qp(2, 1, 1);
  qp.H.setIdentity();
  qp.g << -3, -1;
  qp.A << 1, 1;
  qp.ub[0] = 2;
  qp.lb[2] = qp.ub[2] = 2.5;
  for (int i = 0; i < 3; ++i) {  // the second call takes another path than the first
    ASSERT_TRUE(qp.solve());
    EXPECT_NEAR(qp.x()[0], 2.0, 1e-9);
    EXPECT_NEAR(qp.x()[1], 0.5, 1e-9);
  }
}

TEST(DenseQp, SaysWhenThereIsNoSolutionAndRecovers) {
  DenseQp qp(1, 1);
  qp.H.setIdentity();
  qp.g << 0;
  qp.A << 1;
  qp.ub[0] = 1;
  qp.lb[1] = 2;
  EXPECT_FALSE(qp.solve());
  EXPECT_FALSE(qp.solve());
  qp.ub[0] = 5;
  ASSERT_TRUE(qp.solve());
  EXPECT_NEAR(qp.x()[0], 2.0, 1e-9);
}

TEST(Gait, DiagonalPairsAndDoubleSupport) {
  const GaitParams g;
  const Contacts all{true, true, true, true}, rf_lh{false, true, true, false}, lf_rh{true, false, false, true};
  EXPECT_EQ(gait_contacts(g, 0.0), all);
  EXPECT_EQ(gait_contacts(g, 0.31), all);  // offset 0.5 is still below the duty of 0.55 for 25 ms
  EXPECT_EQ(gait_contacts(g, 0.40), lf_rh);
  EXPECT_EQ(gait_contacts(g, 0.56), all);
  EXPECT_EQ(gait_contacts(g, 0.70), rf_lh);
}

TEST(Swing, StartsAndEndsAtRestAndReachesTheTop) {
  const Eigen::Vector3d p0(0.1, 0.2, 0.03), p1(0.3, 0.1, 0.03);
  const FootTrajectory a = swing_trajectory(p0, p1, 0.0, 0.2, 0.07), m = swing_trajectory(p0, p1, 0.5, 0.2, 0.07),
                       b = swing_trajectory(p0, p1, 1.0, 0.2, 0.07);
  EXPECT_LT((a.p - p0).norm() + a.v.norm() + a.a.norm(), 1e-12);
  EXPECT_LT((b.p - p1).norm() + b.v.norm() + b.a.norm(), 1e-9);
  EXPECT_NEAR(m.p.z(), 0.10, 1e-12);
  EXPECT_NEAR(m.v.z(), 0.0, 1e-12);
}
