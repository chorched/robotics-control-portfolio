#include "legged_control_loop/robot_model.hpp"

#include <mujoco/mujoco.h>

#include <stdexcept>

namespace legged {

RobotModel::RobotModel(const mjModel_* m) : m_(m), d_(mj_makeData(m)), base_(mj_name2id(m, mjOBJ_BODY, "base")) {
  constexpr std::array<const char*, kLegs> kShanks = {"LF_SHANK", "RF_SHANK", "LH_SHANK", "RH_SHANK"};
  for (int leg = 0; leg < kLegs; ++leg) {
    shank_[leg] = mj_name2id(m, mjOBJ_BODY, kShanks[leg]);
    foot_geom_[leg] = -1;
    for (int g = m->ngeom - 1; g >= 0; --g) {
      if (m->geom_bodyid[g] == shank_[leg] && m->geom_priority[g] == 1) foot_geom_[leg] = g;
    }
    if (shank_[leg] < 0 || foot_geom_[leg] < 0) throw std::runtime_error("the model has no foot where one is expected");
  }
  if (base_ < 0) throw std::runtime_error("the model has no body called base");
  mass_ = mj_getTotalmass(m);
}

void RobotModel::update(const RobotState& s) {
  mjData* d = d_.get();
  Eigen::Map<Eigen::Vector3d>(d->qpos) = s.position;
  Eigen::Map<Eigen::Vector4d>(d->qpos + 3) << s.orientation.w(), s.orientation.x(), s.orientation.y(), s.orientation.z();
  Eigen::Map<JointVec>(d->qpos + 7) = s.q;
  qd_ << s.linear_velocity, s.angular_velocity, s.qd;
  Eigen::Map<DofVec>(d->qvel) = qd_;
  rotation_ = s.orientation.normalized().toRotationMatrix();
  mj_kinematics(m_, d);
  mj_comPos(m_, d);
  mj_makeM(m_, d);
  mj_comVel(m_, d);
  mj_rne(m_, d, 0, d->qfrc_bias);
  mj_subtreeVel(m_, d);
}

Eigen::Vector3d RobotModel::com() const { return Eigen::Map<const Eigen::Vector3d>(d_->subtree_com + 3 * base_); }

Eigen::Vector3d RobotModel::com_velocity() const { return Eigen::Map<const Eigen::Vector3d>(d_->subtree_linvel + 3 * base_); }

Feet RobotModel::feet() const {
  Feet f;
  for (int leg = 0; leg < kLegs; ++leg) f.col(leg) = Eigen::Map<const Eigen::Vector3d>(d_->geom_xpos + 3 * foot_geom_[leg]);
  return f;
}

Eigen::Matrix<double, kDofs, kDofs, Eigen::RowMajor> RobotModel::inertia() const {
  Eigen::Matrix<double, kDofs, kDofs, Eigen::RowMajor> M;
  mj_fullM(m_, d_.get(), M.data());
  return M;
}

DofVec RobotModel::bias() const { return Eigen::Map<const DofVec>(d_->qfrc_bias); }

FootJacobian RobotModel::jacobian(int leg, const Eigen::Vector3d& point) const {
  FootJacobian J;
  mj_jac(m_, d_.get(), J.data(), nullptr, point.data(), shank_[leg]);
  return J;
}

FootJacobian RobotModel::jacobian_dot(int leg, const Eigen::Vector3d& point) const {
  FootJacobian J;
  mj_jacDot(m_, d_.get(), J.data(), nullptr, point.data(), shank_[leg]);
  return J;
}

}  // namespace legged
