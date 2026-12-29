#include "legged_control_loop/state_estimator.hpp"

#include <cmath>

#include "legged_control_loop/convex_mpc.hpp"

namespace legged {
namespace {
const Eigen::Vector3d kGravity(0, 0, 9.81);
const Eigen::Matrix3d kI = Eigen::Matrix3d::Identity();

Eigen::Matrix3d exp_map(const Eigen::Vector3d& r) {
  const double a = r.norm();
  return a < 1e-12 ? Eigen::Matrix3d(kI + skew(r)) : Eigen::AngleAxisd(a, r / a).toRotationMatrix();
}
}  // namespace

void StateEstimator::legs(const SensorData& d, double dt) {
  RobotState s;
  s.orientation = Eigen::Quaterniond(R_);
  s.angular_velocity = d.gyro - bg_;
  s.q = d.q;
  s.qd = d.qd;
  legs_.update(s);
  rel_ = legs_.feet();
  // Joint torque that is not explained by the motion, low-passed: M qdd + h - tau = J' f. The derivative of the measured
  // speeds goes through the same filter. Without M qdd a swinging leg looks loaded.
  DofVec speed = legs_.velocity();
  speed.head<3>().setZero();  // the base acceleration comes from the accelerometer
  const double a = dt > 0.0 ? 1.0 - std::exp(-2.0 * M_PI * p_.load_cutoff * dt) : 1.0;
  if (dt > 0.0) {
    DofVec qdd = a / dt * (speed - speed_);
    qdd.head<3>() = R_ * (d.accel - ba_) - kGravity;
    const auto M = legs_.inertia();
    const JointVec now = legs_.bias().tail<kJoints>() - d.tau;
    speed_ += a * (speed - speed_);
    unexplained_ += a * (now + M.block<kJoints, 3>(6, 0) * qdd.head<3>() - unexplained_);
    ground_ = unexplained_ + M.block<kJoints, kDofs - 3>(6, 3) * qdd.tail<kDofs - 3>();
  } else {
    speed_ = speed;
    ground_ = unexplained_ = legs_.bias().tail<kJoints>() - d.tau;
  }
  for (int leg = 0; leg < kLegs; ++leg) {
    const Eigen::Vector3d centre = rel_.col(leg), bottom = centre - Eigen::Vector3d(0, 0, kFootRadius);
    const FootJacobian Jb = legs_.jacobian(leg, bottom);
    roll_.col(leg) = legs_.jacobian(leg, centre) * legs_.velocity() - Jb * legs_.velocity();
    // Damped, for a nearly straight leg.
    const Eigen::Matrix3d J = Jb.block<3, 3>(0, 6 + 3 * leg);
    const Eigen::Vector3d f = (J * J.transpose() + 1e-4 * kI).ldlt().solve(J * ground_.segment<3>(3 * leg));
    loaded_[leg] = f.z() > p_.load;
  }
}

RobotState StateEstimator::state(const SensorData& d) const {
  RobotState s;
  s.tick = d.tick;
  s.time = d.time;
  s.position = x_;
  s.orientation = Eigen::Quaterniond(R_);
  s.linear_velocity = v_;
  s.angular_velocity = d.gyro - bg_;
  s.q = d.q;
  s.qd = d.qd;
  return s;
}

RobotState StateEstimator::reset(const SensorData& d) {
  tick_ = d.tick;
  R_.setIdentity();
  v_.setZero();
  ba_.setZero();
  bg_.setZero();
  rejected_ = 0;
  released_ = {};
  legs(d, 0.0);
  x_ = Eigen::Vector3d(0, 0, kFootRadius - rel_.row(2).minCoeff());
  c_ = rel_.colwise() + x_;
  Eigen::Matrix<double, N, 1> s;
  s << 0, 0, p_.z0, p_.v0, p_.v0, p_.v0, p_.tilt0, p_.tilt0, 0, Eigen::Matrix<double, 12, 1>::Constant(p_.z0), Eigen::Vector3d::Constant(p_.accel_bias0),
      Eigen::Vector3d::Constant(p_.gyro_bias0);
  S_ = s.cwiseAbs2().asDiagonal();
  return state(d);
}

template <int M>
void StateEstimator::correct(const Eigen::Matrix<double, M, N>& H, const Eigen::Matrix<double, M, 1>& y, const Eigen::Matrix<double, M, M>& W) {
  const Eigen::Matrix<double, N, M> SH = S_ * H.transpose();
  const Eigen::Matrix<double, N, M> K = SH * W.inverse();
  const Eigen::Matrix<double, N, 1> e = K * y;
  S_.noalias() -= K * SH.transpose();
  S_ = (0.5 * (S_ + S_.transpose())).eval();
  x_ += e.segment<3>(P);
  v_ += e.segment<3>(V);
  R_ = exp_map(e.segment<3>(T)) * R_;
  for (int leg = 0; leg < kLegs; ++leg) c_.col(leg) += e.segment<3>(C + 3 * leg);
  ba_ += e.segment<3>(BA);
  bg_ += e.segment<3>(BG);
}

RobotState StateEstimator::update(const SensorData& d, double dt) {
  if (d.tick == tick_) return state(d);
  dt *= static_cast<double>(d.tick - tick_);
  tick_ = d.tick;
  released_ = {};

  // The orientation error is a small rotation in world axes: R_true = exp(theta) R.
  R_ = Eigen::Quaterniond(R_ * exp_map((d.gyro - bg_) * dt)).normalized().toRotationMatrix();
  const Eigen::Vector3d f = R_ * (d.accel - ba_);
  v_ += (f - kGravity) * dt;
  x_ += v_ * dt;
  legs(d, dt);
  for (int leg = 0; leg < kLegs; ++leg) {
    if (loaded_[leg]) c_.col(leg) += roll_.col(leg) * dt;
  }
  Cov F = Cov::Identity();
  F.block<3, 3>(P, V) = kI * dt;
  F.block<3, 3>(V, T) = -skew(f) * dt;
  F.block<3, 3>(V, BA) = -R_ * dt;
  F.block<3, 3>(T, BG) = -R_ * dt;
  const Cov FS = F * S_;
  S_.noalias() = FS * F.transpose();
  const auto add = [this](int at, double variance) { S_.diagonal().segment<3>(at).array() += variance; };
  add(V, p_.accel * p_.accel * dt * dt);
  add(T, p_.gyro * p_.gyro * dt * dt);
  add(BA, p_.accel_walk * p_.accel_walk * dt);
  add(BG, p_.gyro_walk * p_.gyro_walk * dt);
  for (int leg = 0; leg < kLegs; ++leg) add(C + 3 * leg, (loaded_[leg] ? p_.slip * p_.slip : p_.free * p_.free) * dt);

  for (int leg = 0; leg < kLegs; ++leg) {
    const int at = C + 3 * leg;
    Eigen::Matrix<double, 3, N> H = Eigen::Matrix<double, 3, N>::Zero();
    H.block<3, 3>(0, P) = -kI;
    H.block<3, 3>(0, T) = skew(rel_.col(leg));
    H.block<3, 3>(0, at) = kI;
    const Eigen::Vector3d y = rel_.col(leg) - (c_.col(leg) - x_);
    const auto innovation = [&] { return Eigen::Matrix3d(H * S_ * H.transpose() + p_.foot * p_.foot * kI); };
    Eigen::Matrix3d W = innovation();
    if (loaded_[leg] && y.dot(W.ldlt().solve(y)) > p_.gate) {  // slides: forget where it was
      loaded_[leg] = false;
      ++rejected_;
      released_[leg] = true;
      add(at, p_.free * p_.free * dt);
      W = innovation();
    }
    correct<3>(H, y, W);
    if (!loaded_[leg]) continue;
    Eigen::Matrix<double, 1, N> h = Eigen::Matrix<double, 1, N>::Zero();
    h[at + 2] = 1.0;
    correct<1>(h, Eigen::Matrix<double, 1, 1>(kFootRadius - c_(2, leg)), Eigen::Matrix<double, 1, 1>(S_(at + 2, at + 2) + p_.floor * p_.floor));
  }
  return state(d);
}

}  // namespace legged
