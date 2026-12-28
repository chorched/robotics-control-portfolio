#include "legged_control_loop/trot_controller.hpp"

#include <algorithm>
#include <cmath>

namespace legged {
namespace {

constexpr double kPhaseEps = 1e-9;  // [s] so that rounding does not move a gait event by one tick
const Eigen::Vector3d kGravity(0, 0, 9.81);
const Eigen::Vector3d kFootBottom(0, 0, kFootRadius);

Eigen::Vector3d roll_pitch_yaw(const Eigen::Matrix3d& R) {
  return {std::atan2(R(2, 1), R(2, 2)), -std::asin(std::clamp(R(2, 0), -1.0, 1.0)), std::atan2(R(1, 0), R(0, 0))};
}

Eigen::Vector3d rotation_log(const Eigen::Matrix3d& R) {
  const Eigen::Vector3d v = 0.5 * Eigen::Vector3d(R(2, 1) - R(1, 2), R(0, 2) - R(2, 0), R(1, 0) - R(0, 1));
  const double s = v.norm(), c = 0.5 * (R.trace() - 1.0);
  return s < 1e-6 ? v : Eigen::Vector3d(v / s * std::atan2(s, c));
}

}  // namespace

double gait_phase(const GaitParams& g, int leg, double t) {
  const double x = (t - g.stand) / g.period + g.offset[leg];
  return x - std::floor(x);
}

Contacts gait_contacts(const GaitParams& g, double t) {
  Contacts c{true, true, true, true};
  if (t < g.stand) return c;
  for (int leg = 0; leg < kLegs; ++leg) c[leg] = gait_phase(g, leg, t + kPhaseEps) < g.duty;
  return c;
}

FootTrajectory swing_trajectory(const Eigen::Vector3d& p0, const Eigen::Vector3d& p1, double s, double duration, double height) {
  const auto blend = [](double u) {
    const double u2 = u * u, u3 = u2 * u, u4 = u3 * u;
    return Eigen::Vector3d(10 * u3 - 15 * u4 + 6 * u4 * u, 30 * u2 - 60 * u3 + 30 * u4, 60 * u - 180 * u2 + 120 * u3);
  };
  const Eigen::Vector3d b = blend(s), d = p1 - p0;
  FootTrajectory f{p0 + d * b[0], d * b[1] / duration, d * b[2] / (duration * duration)};
  const double top = std::max(p0.z(), p1.z()) + height;
  const bool up = s < 0.5;
  const double z0 = up ? p0.z() : top, z1 = up ? top : p1.z();
  const Eigen::Vector3d bz = blend(up ? 2 * s : 2 * s - 1);
  f.p.z() = z0 + (z1 - z0) * bz[0];
  f.v.z() = (z1 - z0) * bz[1] * 2 / duration;
  f.a.z() = (z1 - z0) * bz[2] * 4 / (duration * duration);
  return f;
}

TrotController::TrotController(const mjModel_* model, double dt, const TrotParams& p)
    : p_(p), dt_(dt), plan_model_(model), control_model_(model), whole_body_(p.whole_body) {}

void TrotController::reset(const RobotState& s) {
  control_model_.update(s);
  const Eigen::Matrix3d R = control_model_.rotation();
  const double mass = control_model_.mass();
  // Composite inertia about the com, body axes, in the pose of the reset.
  com_offset_ = R.transpose() * (control_model_.com() - s.position);
  inertia_ = control_model_.inertia().block<3, 3>(3, 3) -
             mass * (com_offset_.squaredNorm() * Eigen::Matrix3d::Identity() - com_offset_ * com_offset_.transpose());
  mpc_ = std::make_unique<ConvexMpc>(mass, inertia_, p_.mpc);
  const Feet feet = control_model_.feet(), body = R.transpose() * (feet.colwise() - s.position);
  const double hx = body.row(0).cwiseAbs().mean(), hy = body.row(1).cwiseAbs().mean();
  hip_ << hx, hx, -hx, -hx, hy, -hy, hy, -hy, 0, 0, 0, 0;
  plan_yaw_ = control_yaw_ = {};
  last_force_.setZero();
  force_.write(last_force_);
  was_ = {true, true, true, true};
  lift_ = feet;
  tau_.setZero();
  failures_ = 0;
}

bool TrotController::plan_due(std::uint64_t tick, double dt) const {
  if (Controller::plan_due(tick, dt)) return true;
  return gait_contacts(p_.gait, static_cast<double>(tick) * dt) != gait_contacts(p_.gait, static_cast<double>(tick - 1) * dt);
}

Eigen::Vector3d TrotController::ramped(const VelocityCommand& cmd, double t) const {
  return std::clamp((t - p_.gait.stand) / p_.ramp, 0.0, 1.0) * Eigen::Vector3d(cmd.vx, cmd.vy, cmd.yaw_rate);
}

void TrotController::advance(YawReference& y, std::uint64_t tick, const VelocityCommand& cmd) const {
  for (; y.next_tick <= tick; ++y.next_tick) y.yaw += ramped(cmd, static_cast<double>(y.next_tick) * dt_).z() * dt_;
}

Eigen::Vector3d TrotController::foothold(int leg, const Eigen::Vector3d& base, const Eigen::Vector3d& v, double time_left,
                                         const Eigen::Vector3d& v_cmd, const Eigen::Matrix3d& Rz) const {
  Eigen::Vector3d shift = v * (p_.gait.duty * p_.gait.period / 2) + p_.k_raibert * (v - v_cmd);
  shift.z() = 0;
  shift *= std::min(1.0, p_.reach / std::max(shift.norm(), 1e-9));
  Eigen::Vector3d out = base + Rz * hip_.col(leg) + time_left * v + shift;
  out.z() = kFootRadius;
  return out;
}

void TrotController::plan(const RobotState& s, const VelocityCommand& command) {
  constexpr int N = MpcParams::N;
  const GaitParams& gait = p_.gait;
  const double t = static_cast<double>(s.tick) * dt_, h = p_.mpc.dt;
  const Contacts contact = gait_contacts(gait, t);
  const Eigen::Vector3d cmd = ramped(command, t);
  advance(plan_yaw_, s.tick, command);
  plan_model_.update(s);
  const Eigen::Matrix3d R = plan_model_.rotation(), Rz = yaw_rotation(plan_yaw_.yaw);
  const Eigen::Vector3d com = plan_model_.com(), v_cmd = Rz * Eigen::Vector3d(cmd.x(), cmd.y(), 0);

  MpcProblem pb;
  pb.x0 << roll_pitch_yaw(R), com, R * s.angular_velocity, plan_model_.com_velocity();
  const Feet now = plan_model_.feet();
  Contacts still = contact;  // feet that have not left the floor since now
  for (int k = 0; k < N; ++k) {
    BodyState& x = pb.reference[k];
    x << 0, 0, plan_yaw_.yaw, com + (k + 1) * h * v_cmd, 0, 0, 0, v_cmd;
    x[5] = p_.z_ref + com_offset_.z();
    const double tk = t + (k + 0.5) * h;
    pb.contact[k] = k == 0 ? contact : gait_contacts(gait, tk);
    Eigen::Vector3d com_k = com + (k + 0.5) * h * v_cmd;
    com_k.z() = com.z();
    for (int leg = 0; leg < kLegs; ++leg) {
      still[leg] = still[leg] && pb.contact[k][leg];
      // A later stance: assume that the foot landed so that the stance is symmetric about the hip.
      Eigen::Vector3d foot = com_k - Rz * com_offset_ - gait_phase(gait, leg, tk) * gait.period * v_cmd + Rz * hip_.col(leg) +
                             v_cmd * (gait.duty * gait.period / 2);
      foot.z() = kFootRadius;
      if (still[leg]) foot = now.col(leg);
      pb.feet[k].col(leg) = foot - kFootBottom - com_k;
    }
  }
  if (const auto f = mpc_->solve(pb)) {
    last_force_ = *f;
  } else {
    failures_.fetch_add(1, std::memory_order_relaxed);
  }
  force_.write(last_force_);
}

JointVec TrotController::torque(const RobotState& s, const VelocityCommand& command) {
  const GaitParams& gait = p_.gait;
  const double t = static_cast<double>(s.tick) * dt_;
  const Eigen::Vector3d cmd = ramped(command, t);
  advance(control_yaw_, s.tick, command);
  control_model_.update(s);
  const Feet feet = control_model_.feet(), &force = force_.read();
  const Eigen::Matrix3d R = control_model_.rotation(), Rz = yaw_rotation(control_yaw_.yaw);
  const Eigen::Vector3d com = control_model_.com(), v_com = control_model_.com_velocity(), v_cmd = Rz * Eigen::Vector3d(cmd.x(), cmd.y(), 0);

  WholeBodyTasks tasks;
  tasks.contact = gait_contacts(gait, t);
  tasks.force = force;
  const double swing_time = (1 - gait.duty) * gait.period;
  for (int leg = 0; leg < kLegs; ++leg) {
    if (tasks.contact[leg]) continue;
    if (was_[leg]) lift_.col(leg) = feet.col(leg);
    const double u = std::clamp((gait_phase(gait, leg, t + kPhaseEps) - gait.duty) / (1 - gait.duty), 0.0, 1.0);
    const Eigen::Vector3d goal = foothold(leg, s.position, v_com, (1 - u) * swing_time, v_cmd, Rz);
    const FootTrajectory ref = swing_trajectory(lift_.col(leg), goal, u, swing_time, p_.swing_height);
    const Eigen::Vector3d v = control_model_.jacobian(leg, feet.col(leg)) * control_model_.velocity();
    tasks.swing.col(leg) = ref.a + p_.kp_swing * (ref.p - feet.col(leg)) + p_.kd_swing * (ref.v - v);
  }
  was_ = tasks.contact;

  // Base: feedback, plus the acceleration that the planned forces give a rigid body.
  tasks.linear = p_.kp_lin.cwiseProduct(Eigen::Vector3d(0, 0, p_.z_ref - s.position.z())) + p_.kd_lin.cwiseProduct(v_cmd - s.linear_velocity) +
                 force.rowwise().sum() / control_model_.mass() - kGravity;
  Eigen::Vector3d moment = Eigen::Vector3d::Zero();
  for (int leg = 0; leg < kLegs; ++leg) moment += (feet.col(leg) - kFootBottom - com).cross(force.col(leg));
  tasks.angular = p_.kp_ang.cwiseProduct(rotation_log(R.transpose() * Rz)) +
                  p_.kd_ang.cwiseProduct(Eigen::Vector3d(0, 0, cmd.z()) - s.angular_velocity) + inertia_.inverse() * (R.transpose() * moment);
  dc_motor_range(p_.motor, s.qd, tasks.tau_min, tasks.tau_max);
  if (!whole_body_.solve(control_model_, tasks, tau_)) failures_.fetch_add(1, std::memory_order_relaxed);
  return tau_;
}

std::unique_ptr<Controller> make_controller(const std::string& name, const Plant& plant) {
  if (name == "mpc") return std::make_unique<TrotController>(plant.model(), plant.dt());
  return std::make_unique<PolicyController>(Policy::load(name));
}

}  // namespace legged
