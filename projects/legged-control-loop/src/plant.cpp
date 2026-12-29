#include "legged_control_loop/plant.hpp"

#include <mujoco/mujoco.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace legged {

void ModelDeleter::operator()(mjModel_* m) const { mj_deleteModel(m); }
void ModelDeleter::operator()(mjData_* d) const { mj_deleteData(d); }

JointVec default_stance() {
  JointVec q;
  q << 0, .4, -.8, 0, .4, -.8, 0, -.4, .8, 0, -.4, .8;
  return q;
}

ModelPtr load_model(const std::string& xml_path, const PlantParams& p) {
  char error[1000] = "";
  ModelPtr m(mj_loadXML(xml_path.c_str(), nullptr, error, sizeof(error)));
  if (!m) throw std::runtime_error(std::string("cannot load the robot model: ") + error);
  if (m->nv != 6 + kJoints || m->nu != kJoints) throw std::runtime_error("expected a floating base and 12 actuated joints");
  constexpr std::array<const char*, kJoints> kNames = {"LF_HAA", "LF_HFE", "LF_KFE", "RF_HAA", "RF_HFE", "RF_KFE",
                                                       "LH_HAA", "LH_HFE", "LH_KFE", "RH_HAA", "RH_HFE", "RH_KFE"};
  for (int j = 0; j < kJoints; ++j) {
    if (mj_name2id(m.get(), mjOBJ_JOINT, kNames[j]) != j + 1) throw std::runtime_error("unexpected joint order in the model");
  }
  m->opt.timestep = p.dt;
  for (int u = 0; u < m->nu; ++u) {  // position servos become plain torque sources
    m->actuator_gainprm[u * mjNGAIN] = 1.0;
    std::fill_n(m->actuator_biasprm + u * mjNBIAS, 3, 0.0);
    m->actuator_ctrlrange[2 * u] = -1e3;
    m->actuator_ctrlrange[2 * u + 1] = 1e3;
    m->actuator_forcerange[2 * u] = -p.motor.tau_max;
    m->actuator_forcerange[2 * u + 1] = p.motor.tau_max;
  }
  for (int i = 6; i < m->nv; ++i) {
    m->dof_damping[i] = 0.0;
    m->dof_frictionloss[i] = 0.0;
    m->dof_armature[i] = p.armature;
  }
  for (int g = 0; g < m->ngeom; ++g) {
    if (m->geom_priority[g] == 1) m->geom_friction[3 * g] = p.friction;  // the four feet
  }
  return m;
}

Plant::Plant(const std::string& xml_path, const PlantParams& p) : params_(p), m_(load_model(xml_path, p)), d_(mj_makeData(m_.get())) {
  constexpr std::array<const char*, kLegs> kShanks = {"LF_SHANK", "RF_SHANK", "LH_SHANK", "RH_SHANK"};
  for (int leg = 0; leg < kLegs; ++leg) {
    const int shank = mj_name2id(m_.get(), mjOBJ_BODY, kShanks[leg]);
    for (int g = 0; g < m_->ngeom; ++g) {
      if (m_->geom_bodyid[g] == shank && m_->geom_priority[g] == 1) foot_[leg] = g;
    }
  }
  reset();
}

void Plant::reset(const JointVec& dq, const Eigen::Vector2d& dv) {
  mj_resetData(m_.get(), d_.get());
  Eigen::Map<Eigen::Matrix<double, 7, 1>>(d_->qpos) << 0, 0, 0.6, 1, 0, 0, 0;
  Eigen::Map<JointVec>(d_->qpos + 7) = default_stance() + dq;
  Eigen::Map<Eigen::Vector2d>(d_->qvel) = dv;
  for (int g : foot_) m_->geom_friction[3 * g] = params_.friction;
  contacts_ = {};
  mj_step1(m_.get(), d_.get());
  tick_ = 0;
  applied_.setZero();
  specific_force_ << 0, 0, 9.81;
  push_steps_ = 0;
}

JointVec Plant::step(const JointVec& tau) {
  const JointVec applied = clip_dc_motor(params_.motor, tau, Eigen::Map<const JointVec>(d_->qvel + 6));
  Eigen::Map<JointVec>(d_->ctrl) = applied;
  const Eigen::Vector2d a = push_steps_ > 0 ? push_accel_ : Eigen::Vector2d(0, 0);
  for (int b = 1; b < m_->nbody; ++b) Eigen::Map<Eigen::Vector2d>(d_->xfrc_applied + 6 * b) = m_->body_mass[b] * a;
  push_steps_ = std::max(push_steps_ - 1, 0L);
  const Eigen::Vector3d before = Eigen::Map<const Eigen::Vector3d>(d_->qvel);
  mj_step2(m_.get(), d_.get());
  if (params_.strip_to > params_.strip_from) feet_on_strip();
  mj_step1(m_.get(), d_.get());  // positions and velocities are now valid for the next state()
  ++tick_;
  applied_ = applied;
  const RobotState s = state();
  specific_force_ = s.orientation.normalized().conjugate() * ((s.linear_velocity - before) / params_.dt - Eigen::Map<const Eigen::Vector3d>(m_->opt.gravity));
  return applied;
}

// Between the two halves of a step: the contacts, their forces and the positions still belong to the step just taken, and
// the friction set here holds for the contacts of the next one.
void Plant::feet_on_strip() {
  contacts_ = {};
  for (int leg = 0; leg < kLegs; ++leg) {
    const double x = contacts_[leg].x = d_->geom_xpos[3 * foot_[leg]];
    m_->geom_friction[3 * foot_[leg]] = x >= params_.strip_from && x <= params_.strip_to ? params_.strip_friction : params_.friction;
  }
  for (int i = 0; i < d_->ncon; ++i) {
    const mjContact& c = d_->contact[i];
    for (int leg = 0; leg < kLegs; ++leg) {
      if (c.geom[0] != foot_[leg] && c.geom[1] != foot_[leg]) continue;
      std::array<mjtNum, 6> force{};
      mj_contactForce(m_.get(), d_.get(), i, force.data());
      Eigen::Matrix<double, 3, 6 + kJoints, Eigen::RowMajor> J;
      mj_jac(m_.get(), d_.get(), J.data(), nullptr, c.pos, m_->geom_bodyid[foot_[leg]]);
      const Eigen::Vector3d v = J * Eigen::Map<const Eigen::Matrix<double, 6 + kJoints, 1>>(d_->qvel);
      contacts_[leg].load += force[0];
      contacts_[leg].slide = std::max(contacts_[leg].slide, v.head<2>().norm());
    }
  }
}

void Plant::push(const Eigen::Vector2d& dv) {
  Eigen::Map<Eigen::Vector2d>(d_->qvel) += dv;
  mj_step1(m_.get(), d_.get());
}

void Plant::push(const Eigen::Vector2d& dv, double duration) {
  push_steps_ = std::max(std::lround(duration / params_.dt), 1L);
  push_accel_ = dv / (static_cast<double>(push_steps_) * params_.dt);
}

RobotState Plant::state() const {
  RobotState s;
  s.tick = tick_;
  s.time = static_cast<double>(tick_) * params_.dt;
  s.position = Eigen::Map<const Eigen::Vector3d>(d_->qpos);
  s.orientation = Eigen::Quaterniond(d_->qpos[3], d_->qpos[4], d_->qpos[5], d_->qpos[6]);
  s.linear_velocity = Eigen::Map<const Eigen::Vector3d>(d_->qvel);
  s.angular_velocity = Eigen::Map<const Eigen::Vector3d>(d_->qvel + 3);
  s.q = Eigen::Map<const JointVec>(d_->qpos + 7);
  s.qd = Eigen::Map<const JointVec>(d_->qvel + 6);
  return s;
}

bool Plant::fallen() const {
  const RobotState s = state();
  return s.position.z() < 0.25 || s.orientation.normalized().toRotationMatrix()(2, 2) < 0.5;
}

}  // namespace legged
