#include "legged_control_loop/whole_body.hpp"

#include <algorithm>
#include <stdexcept>

namespace legged {

WholeBodyController::WholeBodyController(const WholeBodyParams& p) : p_(p) {
  for (int nc = 0; nc <= kLegs; ++nc) {
    const int n = kDofs + 3 * nc;
    qp_[nc] = std::make_unique<DenseQp>(n, kDofs + 4 * nc, 6);
    DenseQp& qp = *qp_[nc];
    for (int c = 0; c < nc; ++c) {
      qp.A.block<4, 3>(kDofs + 4 * c, kDofs + 3 * c) = friction_rows(p_.mu);
      qp.lb[kDofs + 3 * c + 2] = 0.0;
      qp.ub[kDofs + 3 * c + 2] = p_.fz_max;
    }
    qp.ub.tail(4 * nc).setZero();
    // The solver allocates in its first call. Make that call here, with a stand-in problem that solve() overwrites.
    qp.H.setIdentity();
    qp.A.topLeftCorner<kDofs, kDofs>().setIdentity();
    qp.lb.segment<6>(n).setZero();
    qp.ub.segment<6>(n).setZero();
    if (!qp.solve()) throw std::runtime_error("the QP solver failed on a trivial problem");
  }
}

bool WholeBodyController::solve(const RobotModel& robot, const WholeBodyTasks& t, JointVec& tau) {
  const int nc = static_cast<int>(std::count(t.contact.begin(), t.contact.end(), true));
  DenseQp& qp = *qp_[nc];
  const int n = kDofs + 3 * nc;
  const DofVec& qd = robot.velocity();
  const DofVec h = robot.bias();

  Eigen::Matrix<double, kDofs, kDofs> H = Eigen::Matrix<double, kDofs, kDofs>::Identity() * p_.w_qdd;
  DofVec g = DofVec::Zero();
  H.diagonal().head<3>() += p_.w_lin;
  H.diagonal().segment<3>(3) += p_.w_ang;
  g.head<3>() -= p_.w_lin.cwiseProduct(t.linear);
  g.segment<3>(3) -= p_.w_ang.cwiseProduct(t.angular);

  qp.A.topLeftCorner<kDofs, kDofs>() = robot.inertia();
  const Feet feet = robot.feet();
  int c = 0;
  for (int leg = 0; leg < kLegs; ++leg) {
    Eigen::Vector3d point = feet.col(leg);
    if (t.contact[leg]) point.z() -= kFootRadius;
    const FootJacobian J = robot.jacobian(leg, point), Jd = robot.jacobian_dot(leg, point);
    const double w = t.contact[leg] ? p_.w_stance : p_.w_swing;
    const Eigen::Vector3d a = t.contact[leg] ? Eigen::Vector3d(-p_.kd_stance * (J * qd)) : Eigen::Vector3d(t.swing.col(leg));
    H.noalias() += w * J.transpose() * J;
    g.noalias() -= w * J.transpose() * (a - Jd * qd);
    if (t.contact[leg]) {
      qp.A.block<kDofs, 3>(0, kDofs + 3 * c) = -J.transpose();
      qp.g.segment<3>(kDofs + 3 * c) = -p_.w_force * t.force.col(leg);
      ++c;
    }
  }
  qp.H.topLeftCorner<kDofs, kDofs>() = H;
  qp.H.diagonal().tail(3 * nc).setConstant(p_.w_force);
  qp.g.head<kDofs>() = g;
  qp.lb.segment<6>(n) = -h.head<6>();
  qp.ub.segment<6>(n) = -h.head<6>();
  qp.lb.segment<kJoints>(n + 6) = t.tau_min - h.tail<kJoints>();
  qp.ub.segment<kJoints>(n + 6) = t.tau_max - h.tail<kJoints>();
  if (!qp.solve()) return false;
  tau.noalias() = qp.A.middleRows<kJoints>(6) * qp.x();
  tau += h.tail<kJoints>();
  return true;
}

}  // namespace legged
