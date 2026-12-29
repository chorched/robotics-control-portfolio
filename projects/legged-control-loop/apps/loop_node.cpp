// The wall-clock loop as a ROS 2 node. ROS runs in threads of its own at 50 Hz and never touches the 2 ms loops.
//
//   in   cmd_vel        geometry_msgs/Twist
//   out  joint_states   sensor_msgs/JointState
//        odom           nav_msgs/Odometry, simulated ground truth
//        diagnostics    diagnostic_msgs/DiagnosticArray, missed cycles of the three loops, once per second
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <diagnostic_msgs/msg/diagnostic_array.hpp>
#include <exception>
#include <fstream>
#include <geometry_msgs/msg/twist.hpp>
#include <memory>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <string>
#include <thread>
#include <vector>

#include "legged_control_loop/realtime.hpp"
#include "legged_control_loop/trot_controller.hpp"

namespace {

using namespace std::chrono_literals;

constexpr auto kPublishPeriod = 20ms;
constexpr auto kCommandTimeout = 500ms;  // stop walking when a commander that was there goes silent
const std::vector<std::string> kJointNames = {"LF_HAA", "LF_HFE", "LF_KFE", "RF_HAA", "RF_HFE", "RF_KFE",
                                              "LH_HAA", "LH_HFE", "LH_KFE", "RH_HAA", "RH_HFE", "RH_KFE"};

class Bridge {
 public:
  Bridge(rclcpp::Node& node, legged::RealtimeLoop& loop)
      : node_(node),
        loop_(loop),
        joints_(node.create_publisher<sensor_msgs::msg::JointState>("joint_states", rclcpp::SensorDataQoS())),
        odom_(node.create_publisher<nav_msgs::msg::Odometry>("odom", rclcpp::SensorDataQoS())),
        diagnostics_(node.create_publisher<diagnostic_msgs::msg::DiagnosticArray>("diagnostics", 1)),
        command_(node.create_subscription<geometry_msgs::msg::Twist>("cmd_vel", 1,
                                                                     [this](const geometry_msgs::msg::Twist& m) {
                                                                       loop_.set_command({m.linear.x, m.linear.y, m.angular.z});
                                                                       last_command_ = std::chrono::steady_clock::now();
                                                                       commanded_ = true;
                                                                     })),
        timer_(node.create_wall_timer(kPublishPeriod, [this] { publish(); })) {}

 private:
  void publish() {
    if (commanded_ && std::chrono::steady_clock::now() - last_command_ > kCommandTimeout) {
      loop_.set_command({});
      commanded_ = false;
    }
    const legged::Telemetry& t = loop_.telemetry();
    const legged::RobotState& s = t.state;
    const auto stamp = node_.now();

    sensor_msgs::msg::JointState js;
    js.header.stamp = stamp;
    js.name = kJointNames;
    js.position.assign(s.q.begin(), s.q.end());
    js.velocity.assign(s.qd.begin(), s.qd.end());
    js.effort.assign(t.torque.begin(), t.torque.end());
    joints_->publish(js);

    nav_msgs::msg::Odometry od;
    od.header.stamp = stamp;
    od.header.frame_id = "world";
    od.child_frame_id = "base";
    od.pose.pose.position.x = s.position.x();
    od.pose.pose.position.y = s.position.y();
    od.pose.pose.position.z = s.position.z();
    od.pose.pose.orientation.w = s.orientation.w();
    od.pose.pose.orientation.x = s.orientation.x();
    od.pose.pose.orientation.y = s.orientation.y();
    od.pose.pose.orientation.z = s.orientation.z();
    const Eigen::Vector3d v = s.orientation.conjugate() * s.linear_velocity;  // Odometry wants the body frame
    od.twist.twist.linear.x = v.x();
    od.twist.twist.linear.y = v.y();
    od.twist.twist.linear.z = v.z();
    od.twist.twist.angular.x = s.angular_velocity.x();
    od.twist.twist.angular.y = s.angular_velocity.y();
    od.twist.twist.angular.z = s.angular_velocity.z();
    odom_->publish(od);

    if (++ticks_ % 50 == 0) publish_diagnostics(stamp);
  }

  void publish_diagnostics(const rclcpp::Time& stamp) {
    diagnostic_msgs::msg::DiagnosticArray out;
    out.header.stamp = stamp;
    const auto add = [&out](const std::string& name, const legged::PeriodicLoop& loop) {
      diagnostic_msgs::msg::DiagnosticStatus status;
      const std::uint64_t scheduled = loop.live_scheduled(), missed = loop.live_missed();
      status.name = "legged_control_loop: " + name;
      status.level = missed * 1000 > scheduled ? diagnostic_msgs::msg::DiagnosticStatus::WARN : diagnostic_msgs::msg::DiagnosticStatus::OK;
      status.message = std::to_string(missed) + " of " + std::to_string(scheduled) + " cycles missed";
      out.status.push_back(status);
    };
    add("physics", loop_.physics_loop());
    add("control", loop_.control_loop());
    add("plan", loop_.plan_loop());
    diagnostics_->publish(out);
  }

  rclcpp::Node& node_;
  legged::RealtimeLoop& loop_;
  rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr joints_;
  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr odom_;
  rclcpp::Publisher<diagnostic_msgs::msg::DiagnosticArray>::SharedPtr diagnostics_;
  rclcpp::Subscription<geometry_msgs::msg::Twist>::SharedPtr command_;
  rclcpp::TimerBase::SharedPtr timer_;
  std::chrono::steady_clock::time_point last_command_;
  bool commanded_ = false;
  std::uint64_t ticks_ = 0;
};

}  // namespace

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  int code = 0;
  try {
    auto node = std::make_shared<rclcpp::Node>("legged_control_loop");
    legged::RunOptions opt;
    const auto model = node->declare_parameter<std::string>("model");
    const auto controller_name = node->declare_parameter<std::string>("controller");  // "mpc" or the YAML file of a policy
    const auto report = node->declare_parameter<std::string>("report", "");
    opt.seconds = node->declare_parameter("seconds", 60.0);
    opt.command = {node->declare_parameter("vx", 0.5), node->declare_parameter("vy", 0.0), node->declare_parameter("yaw_rate", 0.0)};
    opt.estimate = node->declare_parameter("estimate", false);  // state from IMU and joints instead of the simulator
    const auto cpus = node->declare_parameter("cpus", std::vector<std::int64_t>{-1, -1, -1});  // physics, control, plan
    if (cpus.size() != 3) throw std::runtime_error("cpus needs three entries: physics, control, plan");
    opt.physics_cpu = static_cast<int>(cpus[0]);
    opt.control_cpu = static_cast<int>(cpus[1]);
    opt.plan_cpu = static_cast<int>(cpus[2]);
    // The middleware has started its threads by now; keep them away from the loops.
    legged::avoid_cpus({opt.physics_cpu, opt.control_cpu, opt.plan_cpu});

    legged::Plant plant(model);
    const auto controller = legged::make_controller(controller_name, plant);
    legged::RealtimeLoop loop(plant, *controller, opt);

    Bridge bridge(*node, loop);
    std::exception_ptr error;
    legged::RunResult result;
    std::thread runner([&] {
      try {
        result = loop.run();
      } catch (...) {
        error = std::current_exception();
      }
      rclcpp::shutdown();
    });
    rclcpp::spin(node);
    loop.request_stop();
    runner.join();
    if (error) std::rethrow_exception(error);

    const std::string json = legged::to_json(result);
    std::fputs(json.c_str(), stdout);
    if (!report.empty() && !(std::ofstream(report) << json)) throw std::runtime_error("cannot write " + report);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    code = 1;
  }
  if (rclcpp::ok()) rclcpp::shutdown();
  return code;
}
