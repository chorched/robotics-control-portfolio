#include "legged_control_loop/policy.hpp"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <numbers>
#include <stdexcept>
#include <utility>

namespace legged {
namespace {

const std::map<std::string, ObsTerm> kTerms = {
    {"base_lin_vel", ObsTerm::kBaseLinVel}, {"base_ang_vel", ObsTerm::kBaseAngVel}, {"projected_gravity", ObsTerm::kProjectedGravity},
    {"command", ObsTerm::kCommand},         {"joint_pos", ObsTerm::kJointPos},      {"joint_vel", ObsTerm::kJointVel},
    {"last_action", ObsTerm::kLastAction},  {"gait_clock", ObsTerm::kGaitClock},    {"height_scan", ObsTerm::kHeightScan}};

int term_size(ObsTerm t, int height_points) {
  switch (t) {
    case ObsTerm::kBaseLinVel:
    case ObsTerm::kBaseAngVel:
    case ObsTerm::kProjectedGravity:
    case ObsTerm::kCommand:
      return 3;
    case ObsTerm::kJointPos:
    case ObsTerm::kJointVel:
    case ObsTerm::kLastAction:
      return kJoints;
    case ObsTerm::kGaitClock:
      return 2;
    case ObsTerm::kHeightScan:
      return height_points;
  }
  throw std::logic_error("unknown observation term");
}

JointVec read_joints(const YAML::Node& n, const std::string& key) {
  const auto v = n[key].as<std::vector<double>>();
  if (v.size() != kJoints) throw std::runtime_error(key + " needs 12 values");
  return Eigen::Map<const JointVec>(v.data());
}

// Little-endian float64, row-major weight then bias, layer after layer.
std::vector<Mlp::Layer> read_weights(const std::filesystem::path& path, const std::vector<int>& sizes) {
  if (sizes.size() < 2) throw std::runtime_error("layers needs at least an input and an output size");
  std::uintmax_t count = 0;
  for (std::size_t i = 0; i + 1 < sizes.size(); ++i) count += static_cast<std::uintmax_t>(sizes[i] + 1) * sizes[i + 1];
  if (std::filesystem::file_size(path) != count * sizeof(double)) throw std::runtime_error(path.string() + " does not match the layer sizes");
  std::ifstream f(path, std::ios::binary);
  std::vector<Mlp::Layer> layers;
  for (std::size_t i = 0; i + 1 < sizes.size(); ++i) {
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> w(sizes[i + 1], sizes[i]);
    Eigen::VectorXd b(sizes[i + 1]);
    f.read(reinterpret_cast<char*>(w.data()), static_cast<std::streamsize>(w.size() * sizeof(double)));
    f.read(reinterpret_cast<char*>(b.data()), static_cast<std::streamsize>(b.size() * sizeof(double)));
    layers.push_back({w, b});
  }
  if (!f) throw std::runtime_error("could not read " + path.string());
  return layers;
}

}  // namespace

Mlp::Mlp(std::vector<Layer> layers) : layers_(std::move(layers)) {
  if (layers_.empty()) throw std::runtime_error("network without layers");
  for (std::size_t i = 0; i < layers_.size(); ++i) {
    const auto& l = layers_[i];
    if (l.bias.size() != l.weight.rows() || (i && l.weight.cols() != layers_[i - 1].weight.rows())) throw std::runtime_error("layer sizes do not fit");
    activations_.emplace_back(l.weight.rows());
  }
}

const Eigen::VectorXd& Mlp::forward(const Eigen::VectorXd& x) {
  for (std::size_t i = 0; i < layers_.size(); ++i) {
    Eigen::VectorXd& y = activations_[i];
    y.noalias() = layers_[i].weight * (i ? activations_[i - 1] : x);
    y += layers_[i].bias;
    if (i + 1 < layers_.size()) y = y.unaryExpr([](double v) { return v > 0.0 ? v : std::expm1(v); });
  }
  return activations_.back();
}

int observation_size(const PolicySpec& spec) {
  int n = 0;
  for (ObsTerm t : spec.observation) n += term_size(t, spec.height_points);
  return n;
}

Policy::Policy(PolicySpec spec, Mlp net) : spec_(std::move(spec)), net_(std::move(net)), obs_(observation_size(spec_)) {
  if (net_.inputs() != obs_.size() || net_.outputs() != kJoints) throw std::runtime_error("network size does not match the observation or the joints");
  std::array<bool, kJoints> seen{};
  for (int j : spec_.joint_order) {
    if (j < 0 || j >= kJoints || seen[j]) throw std::runtime_error("joint_order is not a permutation");
    seen[j] = true;
  }
}

Policy Policy::load(const std::string& yaml_path) {
  const YAML::Node n = YAML::LoadFile(yaml_path);
  PolicySpec s;
  s.period = n["period"].as<double>();
  s.default_q = read_joints(n, "default_q");
  s.kp = read_joints(n, "kp");
  s.kd = read_joints(n, "kd");
  s.action_scale = n["action_scale"].as<double>();
  s.joint_order = n["joint_order"].as<std::array<int, kJoints>>();
  s.height_points = n["height_points"].as<int>(0);
  for (const auto& t : n["observation"]) {
    const auto it = kTerms.find(t.as<std::string>());
    if (it == kTerms.end()) throw std::runtime_error("unknown observation term " + t.as<std::string>());
    s.observation.push_back(it->second);
  }
  if (const auto c = n["gait_clock"]) {
    s.clock_stand = c["stand"].as<double>();
    s.clock_period = c["period"].as<double>();
  }
  const auto weights = std::filesystem::path(yaml_path).parent_path() / n["weights"].as<std::string>();
  return Policy(std::move(s), Mlp(read_weights(weights, n["layers"].as<std::vector<int>>())));
}

void Policy::reset() { last_action_.setZero(); }

const Eigen::VectorXd& Policy::observe(const RobotState& s, const VelocityCommand& cmd, const Eigen::VectorXd& height_scan) {
  const Eigen::Matrix3d r = s.orientation.toRotationMatrix();
  int at = 0;
  for (ObsTerm t : spec_.observation) {
    const int n = term_size(t, spec_.height_points);
    auto out = obs_.segment(at, n);
    at += n;
    switch (t) {
      case ObsTerm::kBaseLinVel: out = r.transpose() * s.linear_velocity; break;
      case ObsTerm::kBaseAngVel: out = s.angular_velocity; break;
      case ObsTerm::kProjectedGravity: out = -r.row(2).transpose(); break;
      case ObsTerm::kCommand: out = Eigen::Vector3d(cmd.vx, cmd.vy, cmd.yaw_rate); break;
      case ObsTerm::kJointPos:
        for (int k = 0; k < kJoints; ++k) out[k] = s.q[spec_.joint_order[k]] - spec_.default_q[spec_.joint_order[k]];
        break;
      case ObsTerm::kJointVel:
        for (int k = 0; k < kJoints; ++k) out[k] = s.qd[spec_.joint_order[k]];
        break;
      case ObsTerm::kLastAction: out = last_action_; break;
      case ObsTerm::kGaitClock: {
        const double a = 2.0 * std::numbers::pi * (s.time - spec_.clock_stand) / spec_.clock_period;
        out = s.time < spec_.clock_stand - 1e-9 ? Eigen::Vector2d(0.0, 0.0) : Eigen::Vector2d(std::sin(a), std::cos(a));
        break;
      }
      case ObsTerm::kHeightScan:
        if (height_scan.size() != n) throw std::runtime_error("height scan has the wrong size");
        out = height_scan;
        break;
    }
  }
  return obs_;
}

JointTarget Policy::act(const RobotState& s, const VelocityCommand& cmd, const Eigen::VectorXd& height_scan) {
  last_action_ = net_.forward(observe(s, cmd, height_scan));
  JointTarget t{spec_.default_q, spec_.kp, spec_.kd};
  for (int k = 0; k < kJoints; ++k) t.q[spec_.joint_order[k]] += spec_.action_scale * last_action_[k];
  return t;
}

JointVec pd_torque(const JointTarget& t, const JointVec& q, const JointVec& qd) {
  return t.kp.cwiseProduct(t.q - q) - t.kd.cwiseProduct(qd);
}

void dc_motor_range(const MotorLimits& m, const JointVec& qd, JointVec& lo, JointVec& hi) {
  const double v_max = m.qd_free * (1.0 + m.tau_max / m.tau_stall);
  for (int j = 0; j < kJoints; ++j) {
    const double v = std::clamp(qd[j], -v_max, v_max);
    lo[j] = std::max(m.tau_stall * (-1.0 - v / m.qd_free), -m.tau_max);
    hi[j] = std::min(m.tau_stall * (1.0 - v / m.qd_free), m.tau_max);
  }
}

JointVec clip_dc_motor(const MotorLimits& m, const JointVec& tau, const JointVec& qd) {
  JointVec lo, hi;
  dc_motor_range(m, qd, lo, hi);
  return tau.cwiseMax(lo).cwiseMin(hi);
}

}  // namespace legged
