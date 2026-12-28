// A trained policy: what it observes, the network, and how its output becomes joint targets.
//
// Everything that ties a network to its training environment is read from one YAML file next to the weights (see
// tools/export_policy.py), so a new policy needs a new file and, only if it observes something new, a new term.
#pragma once

#include <Eigen/Dense>
#include <array>
#include <string>
#include <vector>

#include "legged_control_loop/types.hpp"

namespace legged {

// Fully connected network with ELU between the layers and a linear output.
class Mlp {
 public:
  struct Layer {
    Eigen::MatrixXd weight;
    Eigen::VectorXd bias;
  };
  Mlp() = default;
  explicit Mlp(std::vector<Layer> layers);

  int inputs() const { return static_cast<int>(layers_.front().weight.cols()); }
  int outputs() const { return static_cast<int>(layers_.back().weight.rows()); }
  // Does not allocate. The reference stays valid until the next call.
  const Eigen::VectorXd& forward(const Eigen::VectorXd& x);

 private:
  std::vector<Layer> layers_;
  std::vector<Eigen::VectorXd> activations_;
};

enum class ObsTerm { kBaseLinVel, kBaseAngVel, kProjectedGravity, kCommand, kJointPos, kJointVel, kLastAction, kGaitClock, kHeightScan };

struct PolicySpec {
  double period = 0.02;  // [s]
  JointVec default_q = JointVec::Zero();
  JointVec kp = JointVec::Zero(), kd = JointVec::Zero();
  double action_scale = 1.0;
  std::array<int, kJoints> joint_order{};  // joint_order[k] = robot index of the k-th joint of the network
  std::vector<ObsTerm> observation;
  double clock_stand = 0.0, clock_period = 0.0;  // gait clock: zeros for clock_stand seconds, then sin and cos
  int height_points = 0;                         // size of the height scan, 0 if the policy is blind
};

struct JointTarget {
  JointVec q = JointVec::Zero();
  JointVec kp = JointVec::Zero(), kd = JointVec::Zero();
};

class Policy {
 public:
  Policy(PolicySpec spec, Mlp net);
  // Reads <yaml_path> and the weight file it names. Throws std::runtime_error if the sizes do not fit together.
  static Policy load(const std::string& yaml_path);

  void reset();
  // height_scan may be empty for a blind policy.
  JointTarget act(const RobotState& s, const VelocityCommand& cmd, const Eigen::VectorXd& height_scan = {});
  // The observation without evaluating the network, for tests.
  const Eigen::VectorXd& observe(const RobotState& s, const VelocityCommand& cmd, const Eigen::VectorXd& height_scan = {});

  const PolicySpec& spec() const { return spec_; }
  Mlp& net() { return net_; }

 private:
  PolicySpec spec_;
  Mlp net_;
  Eigen::VectorXd obs_;
  JointVec last_action_ = JointVec::Zero();
};

int observation_size(const PolicySpec& spec);

// Joint PD with zero target velocity.
JointVec pd_torque(const JointTarget& target, const JointVec& q, const JointVec& qd);

// Torque a DC motor can still give at joint speed qd: the smaller of the torque limit and the torque-speed line.
struct MotorLimits {
  double tau_max = 80.0, tau_stall = 120.0, qd_free = 7.5;
};
void dc_motor_range(const MotorLimits& m, const JointVec& qd, JointVec& lo, JointVec& hi);
JointVec clip_dc_motor(const MotorLimits& m, const JointVec& tau, const JointVec& qd);

}  // namespace legged
