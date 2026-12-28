# Fixed-rate control loop for a legged robot (C++, ROS 2)

A control loop for a simulated quadruped (ANYmal C in MuJoCo). It runs on the wall clock, can switch between two
controllers, and records how late every cycle is. **Simulation only. It has not run on a robot, and it is not hard real time.**

Most simulations wait for the controller, so a controller that is too slow still looks fine. Here the simulator does not
wait. If the controller is late, the robot keeps the old torque.

![Four threads and how late the control thread wakes up](media/control_loop.png)

| Thread | Period | Work |
|---|---|---|
| physics | 2 ms | newest torque, one MuJoCo step, state |
| control | 2 ms | newest state and plan to joint torque: joint PD, or a whole-body QP |
| plan | 20 ms | a policy network, or a convex MPC with a 0.5 s horizon |
| ROS 2 | 20 ms | velocity command in, state and timing out; never touches the loops above |

The threads hand over only the newest value, through a lock-free triple buffer. A queue would fill up with old states, and
with a mutex the fast thread could wait for the slow one.

How much does running on the wall clock change the result?

- **Policy network:** a run in which no torque and no plan was old is bit for bit the same as the simulation that waits. Any
  difference comes from timing.
- **MPC:** the two also plan at different times. The simulation that waits solves one extra MPC whenever the stance feet
  change; the plan thread runs every 20 ms and does not. Bit-for-bit equality holds only against a waiting simulation that also
  plans every 20 ms. The table under Results separates the two effects.

## Results

Desktop PC, Ubuntu in WSL2 (a virtual machine, no real-time kernel). Nothing else heavy was running.
A cycle is **missed** if its output is ready after the start of the next cycle, or if it was skipped. The limit of 0.1 % was
fixed before the first measurement, and each test was run once.

| Test | Missed control cycles (500 Hz) | Missed plan cycles (50 Hz) | Control wake-up delay, median / 99.9 % / max |
|---|---|---|---|
| Policy network, 10 min, run 1 | 2 of 300,000 | 0 | 0.07 / 0.58 / 2.3 ms |
| Policy network, 10 min, run 2 | **294 of 300,000 = 0.098 %** | 0 | 0.07 / 0.58 / 9.5 ms |
| Policy network, 10 min, run 3 | 91 of 300,000 = 0.030 % | 0 | 0.07 / 0.55 / 9.7 ms |
| MPC and whole-body control, 128 episodes of 10 s | 12 of 640,000 = 0.002 % | 0 | 0.07 / 0.55 / 3.1 ms |

- Run 2 is almost at the limit. The misses came in bursts. The control work itself never took more than 0.28 ms, so the thread
  woke up late. I did not find out what took the processor.
- MPC and whole-body control, pushed sideways by 1.5 m/s: 0 falls in 128 episodes. The mean velocity error was 0.125 m/s on the wall
  clock and 0.122 m/s when the simulator waits. The gap comes from the extra plans, not from late cycles:

  | 128 episodes, MPC | Mean velocity error |
  |---|---|
  | simulator waits, extra plan at every change of the stance feet | 0.1224 m/s |
  | simulator waits, one plan every 20 ms | 0.1257 m/s |
  | wall clock, one plan every 20 ms | 0.1254 m/s |

- Median time per cycle: 0.16 ms for the plan thread with the MPC, 0.027 ms for the control thread with the whole-body QP.

- These timings were measured before two later changes and have not been repeated. The whole-body QP now gets its memory at
  start-up; before, the control thread allocated once per program run, at the first step on two feet. The loop now also counts control
  cycles that used an old plan; that number is not known for the runs above.

Raw numbers: [`results/`](results/).

## Limits

- The controllers get the true state from the simulator. There is no state estimation, sensor noise or communication delay,
  and simulator and controller share one process.
- The MPC knows the exact mass, inertia and friction, and takes foot contact from the gait clock, not from a sensor.
- The pass limits say nothing about a robot's onboard computer.

## Build and test

Needs ROS 2, Eigen, yaml-cpp, an unpacked [MuJoCo](https://github.com/google-deepmind/mujoco/releases) release and the C
sources of the QP solver [DAQP](https://github.com/darnstrom/daqp) (`csrc/` in its source package). Tested with ROS 2 Lyrical,
MuJoCo 3.15.0 and DAQP 0.12.1.

```bash
cd <this folder>
export DAQP_DIR=/path/to/daqp/csrc MUJOCO_DIR=/path/to/mujoco-3.15.0
export LD_LIBRARY_PATH=$MUJOCO_DIR/lib:$LD_LIBRARY_PATH
colcon build
export LEGGED_MODEL=$PWD/model/scene.xml LEGGED_POLICY=$PWD/policies/ppo_flat.yaml
for t in core sim trot alloc; do ./build/legged_control_loop/test_$t; done
```

## Run

```bash
source install/setup.bash

# 60 s on the wall clock with ROS 2 topics cmd_vel, joint_states, odom and diagnostics
ros2 run legged_control_loop loop_node --ros-args -p model:=$LEGGED_MODEL -p controller:=mpc \
  -p seconds:=60.0 -p "cpus:=[4,6,8]" -p report:=timing.json

# the 128 test episodes with the simulator waiting: episode, fell, time of the fall, velocity error, torque
ros2 run legged_control_loop lockstep_exam $LEGGED_MODEL mpc policies/test_episodes.bin 1.5

# the same with one plan every 20 ms and no extra plans
ros2 run legged_control_loop lockstep_exam $LEGGED_MODEL mpc policies/test_episodes.bin 1.5 0 128 fixed
```

`controller` is `mpc` or the YAML file of a policy. `cpus` pins physics, control and plan to one CPU each and keeps the other
threads of the process off them.

## Where to look

| File | Content |
|---|---|
| `include/.../latest_value.hpp` | the triple buffer |
| `src/periodic_loop.cpp` | absolute wake-up times, missed and skipped cycles |
| `src/realtime.cpp` | the three threads |
| `src/convex_mpc.cpp`, `src/whole_body.cpp` | the two QPs |
| `apps/loop_node.cpp` | the ROS 2 node |

## Credits

The MPC follows Di Carlo et al., *Dynamic Locomotion in the MIT Cheetah 3 Through Convex Model-Predictive Control* (IROS 2018).
Both QPs are solved with DAQP. Robot model: ANYmal C from MuJoCo Menagerie, BSD 3-Clause, Copyright 2020 ANYbotics AG, with the
meshes removed and the inertia of the body corrected ([license](model/LICENSE)). Not affiliated with ANYbotics.
