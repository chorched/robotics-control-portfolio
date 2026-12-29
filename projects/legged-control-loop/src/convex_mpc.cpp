#include "legged_control_loop/convex_mpc.hpp"

#include <algorithm>
#include <cmath>

namespace legged {
namespace {
constexpr double kGravity = 9.81;
constexpr int kNx = 12;
}  // namespace

Eigen::Matrix3d yaw_rotation(double yaw) { return Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix(); }

Eigen::Matrix3d skew(const Eigen::Vector3d& r) {
  Eigen::Matrix3d s;
  s << 0, -r.z(), r.y(), r.z(), 0, -r.x(), -r.y(), r.x(), 0;
  return s;
}

Eigen::Matrix<double, 4, 3> friction_rows(double mu) {
  Eigen::Matrix<double, 4, 3> a;
  a << 1, 0, -mu, -1, 0, -mu, 0, 1, -mu, 0, -1, -mu;
  return a;
}

ConvexMpc::ConvexMpc(double mass, const Eigen::Matrix3d& body_inertia, const MpcParams& p) : mass_(mass), inertia_(body_inertia), p_(p) {}

std::optional<Feet> ConvexMpc::solve(const MpcProblem& pb) {
  constexpr int N = MpcParams::N;
  const double dt = p_.dt;
  int forces = 0;
  for (const Contacts& c : pb.contact) forces += static_cast<int>(std::count(c.begin(), c.end(), true));
  if (forces == 0) return Feet::Zero();
  auto& slot = qp_[forces];
  if (!slot) {
    slot = std::make_unique<DenseQp>(3 * forces, 4 * forces);
    for (int c = 0; c < forces; ++c) {
      slot->A.block<4, 3>(4 * c, 3 * c) = friction_rows(p_.mu);
      slot->lb[3 * c + 2] = p_.fz_min;
      slot->ub[3 * c + 2] = p_.fz_max;
    }
    slot->ub.tail(4 * forces).setZero();
  }
  DenseQp& qp = *slot;

  const Eigen::Matrix3d Rz = yaw_rotation(pb.x0[2]);
  const Eigen::Matrix3d Iinv = (Rz * inertia_ * Rz.transpose()).inverse();
  Eigen::Matrix<double, kNx, kNx> Ac = Eigen::Matrix<double, kNx, kNx>::Zero();
  Ac.block<3, 3>(0, 6) = Rz.transpose();
  Ac.block<3, 3>(3, 9).setIdentity();

  // Ac is nilpotent (Ac^2 = 0), so the powers of the transition matrix are exactly I + n dt Ac.
  S_.setZero(kNx * N, 3 * forces);
  int col = 0;
  for (int k = 0; k < N; ++k) {
    for (int leg = 0; leg < kLegs; ++leg) {
      if (!pb.contact[k][leg]) continue;
      Eigen::Matrix<double, kNx, 3> B = Eigen::Matrix<double, kNx, 3>::Zero();
      B.block<3, 3>(6, 0) = Iinv * skew(pb.feet[k].col(leg)) * dt;
      B.block<3, 3>(9, 0) = Eigen::Matrix3d::Identity() * (dt / mass_);
      const Eigen::Matrix<double, kNx, 3> AB = Ac * B;
      for (int j = k; j < N; ++j) S_.block<kNx, 3>(kNx * j, col) = B + (j - k + 0.5) * dt * AB;
      col += 3;
    }
  }
  Eigen::Matrix<double, kNx * N, 1> error;
  const BodyState drift = Ac * pb.x0;
  for (int j = 0; j < N; ++j) {
    const double t = (j + 1) * dt;
    BodyState free = pb.x0 + t * drift;
    free[5] -= 0.5 * kGravity * t * t;
    free[11] -= kGravity * t;
    free_.segment<kNx>(kNx * j) = free;
    error.segment<kNx>(kNx * j) = free - pb.reference[j];
  }
  SW_ = S_;
  for (int j = 0; j < N; ++j) SW_.middleRows<kNx>(kNx * j).array().colwise() *= p_.Q.array();
  qp.H.noalias() = S_.transpose() * SW_;
  qp.H.diagonal().array() += p_.R;
  qp.g.noalias() = SW_.transpose() * error;
  solved_ = nullptr;
  if (!qp.solve()) return std::nullopt;
  solved_ = &qp;

  Feet out = Feet::Zero();
  col = 0;
  for (int leg = 0; leg < kLegs; ++leg) {
    if (!pb.contact[0][leg]) continue;
    out.col(leg) = qp.x().segment<3>(col);
    col += 3;
  }
  return out;
}

Eigen::Matrix<double, 3, MpcParams::N> ConvexMpc::predicted_com() const {
  Eigen::Matrix<double, 3, MpcParams::N> com = Eigen::Matrix<double, 3, MpcParams::N>::Zero();
  if (!solved_) return com;
  const Eigen::VectorXd x = free_ + S_ * solved_->x();
  for (int j = 0; j < MpcParams::N; ++j) com.col(j) = x.segment<3>(kNx * j + 3);
  return com;
}

}  // namespace legged
