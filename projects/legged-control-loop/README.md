# Fixed-rate control loop for a legged robot (C++, ROS 2)

A control loop for a simulated quadruped (ANYmal C in MuJoCo). It runs on the wall clock, can switch between two
controllers, and records how late every cycle is. The state can be the simulator's true one or an estimate from an IMU and the
joints; the estimate has been tested with the MPC controller. **Simulation only. It has not run on a robot, and it is not hard real time.**

Most simulations wait for the controller, so a controller that is too slow still looks fine. Here the simulator does not
wait. If the controller is late, the robot keeps the old torque.

![Trot on estimated states, pushed sideways: contact forces and the path predicted by the MPC](media/estimated_trot_en.gif)

*MPC and whole-body control on the estimated state, pushed sideways by 1.5 m/s. Orange: contact force on each foot, from the
simulator. Blue: centre of mass over the next 0.5 s, predicted by the MPC. The simulator waits for the controller here. Flat floor;
the sensor errors are assumed values.*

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

## State estimation

On a robot nobody hands you the position, tilt and velocity of the body. An error-state extended Kalman filter (27 error states)
estimates them every 2 ms from an IMU, joint angles, joint speeds and joint torques, with the foot positions in the state (after Bloesch et al. 2012).

| Quantity | Predicted with | Corrected with |
|---|---|---|
| Velocity, height | accelerometer | legs that carry load: the foot does not slide, and it is on a flat floor |
| Roll, pitch | gyroscope | accelerometer together with the loaded legs |
| Heading, horizontal position | gyroscope, velocity | the loaded legs only; there is no absolute reference, so both drift |
| Which feet carry load | | ground force worked out from the joint torques, not the gait clock |

**Result.** The same 128 episodes of 10 s, each with a sideways push of 1.5 m/s spread over 0.1 s; the simulator waits for the
controller. The limits (at most 6 falls, at most 1.25 times the velocity error) were fixed before the filter was written, and the
test was run once.

| State given to the MPC and whole-body controller | Falls | Mean velocity error | Relative to true state |
|---|---|---|---|
| true state | 0 / 128 | 0.122 m/s | 1 |
| **estimated** | **0 / 128** | 0.131 m/s | **1.08** |
| estimated, all sensor errors 5 times larger | 0 / 128 | 0.130 m/s | 1.07 |

How far the estimate is from the truth, mean over the episodes (worst episode in brackets):

| | Horizontal velocity, rms | Heading after 10 s | Heading after 10 min |
|---|---|---|---|
| assumed sensor errors | 0.021 (0.030) m/s | 1.2° (2.9°) | 4.7° (8.8°); 13.7° in the wall-clock runs below |
| 5 times larger | 0.046 (0.066) m/s | 6.7° (13°) | 82° (127°) |

The 10 min column comes from 16 walks without a push, with the simulator waiting; none fell. The three wall-clock runs share one other
start and one set of sensor errors, and drifted by 13.7°, so 8.8° is not an upper bound. With the larger errors the robot still walks, but its heading is
useless.

**Does the controller still see the truth somewhere?** A test records the sensor samples of a closed-loop run and feeds them to a
second filter and controller, once with no simulated robot at all and once with the true state replaced by random numbers at every
step. All 3000 torques are the same bit for bit (`SensorSamplesAloneGiveTheSameTorques`).

**On slippery ground the estimate gets much worse.** I laid a strip with friction 0.25 across the path (from 1.5 m to 3.0 m; 0.6
elsewhere) and told neither the filter nor the controller. 128 episodes of 10 s, no push. I had fixed the rules before writing the
code: if the controller that gets the true state falls more than 6 times, the test is too hard and does not count. It fell 9 times,
so **this test is void: it is not a pass**, and I did not repeat it. What the runs still show, for this friction only:

| 128 episodes, estimated state | Velocity error of the estimate while crossing, mean (worst episode) |
|---|---|
| ordinary floor | 0.009 (0.012) m/s |
| slippery strip | 0.093 (0.35) m/s |
| slippery strip, slip check switched off | 0.097 (0.31) m/s |

The filter has a check that should drop a sliding foot: it rejects a foot whose measured motion does not fit. It caught 0.3 % of the
foot samples that really slid (more than 0.1 m/s under more than 60 N), and without it the error is about the same. It looks at one 2 ms step
at a time, so a slow slide, or loaded feet sliding together, may not stand out; I have not tested that explanation. The friction was
chosen on other episodes, with the true-state controller only.

**A mistake worth knowing about.** My first filter took a swinging leg for a loaded one 15 % of the time, because I had left the
leg's own inertia out of the force estimate. Setting all sensor errors to zero barely helped, which showed that noise was not the
problem. With the inertia included, the false detections in that episode fell to 0.01 %.

Assumed sensor errors, per 2 ms sample (white noise, one standard deviation; bias constant in an episode, uniform on each axis).
They come from no data sheet and no measurement:

| | Noise | Bias |
|---|---|---|
| accelerometer | 0.2 m/s² | ±0.2 m/s² |
| gyroscope | 0.01 rad/s | ±0.005 rad/s |
| joint angle / speed / torque | 0.001 rad / 0.05 rad/s / 1 N m | none |

## Timing on the wall clock

Desktop PC, Ubuntu in WSL2 (a virtual machine, no real-time kernel). Nothing else heavy was running.
A cycle is **missed** if its output is ready after the start of the next cycle, or if it was skipped. The limit of 0.1 % was
fixed before the first measurement, and each test was run once. The first four rows used the true state from the simulator, the last
three the estimate, with the Kalman filter in the control thread (`estimate:=true`).

| Test | Missed control cycles (500 Hz) | Missed plan cycles (50 Hz) | Control wake-up delay, median / 99.9 % / max |
|---|---|---|---|
| Policy network, 10 min, run 1 | 2 of 300,000 | 0 | 0.07 / 0.58 / 2.3 ms |
| Policy network, 10 min, run 2 | **294 of 300,000 = 0.098 %** | 0 | 0.07 / 0.58 / 9.5 ms |
| Policy network, 10 min, run 3 | 91 of 300,000 = 0.030 % | 0 | 0.07 / 0.55 / 9.7 ms |
| MPC and whole-body control, 128 episodes of 10 s | 12 of 640,000 = 0.002 % | 0 | 0.07 / 0.55 / 3.1 ms |
| **MPC on the estimated state**, 10 min, run 1 | 4 of 300,000 = 0.001 % | 0 | 0.07 / 0.54 / 3.9 ms |
| **MPC on the estimated state**, 10 min, run 2 | 2 of 300,000 = 0.001 % | 0 | 0.08 / 0.55 / 2.4 ms |
| **MPC on the estimated state**, 10 min, run 3 | 4 of 300,000 = 0.001 % | 0 | 0.08 / 0.54 / 2.2 ms |

- The three runs on the estimate walked at 0.5 m/s without a push and did not fall. They share the same start and the same sensor
  errors, so they repeat the timing, not the walk. Filter and whole-body QP together took 0.046 ms per cycle (median), 1.3 ms at most.
- In the first of these runs the physics thread once woke up 14.3 ms late, and the robot kept an old torque for 7 steps. I did not find the cause.
  This is why the loop is not hard real time: it keeps its schedule on a quiet PC, and nothing guarantees it.
- Policy network, run 2, is almost at the limit. The misses came in bursts. The control work itself never took more than 0.28 ms, so the thread
  woke up late. I did not find out what took the processor.
- MPC and whole-body control, pushed sideways by 1.5 m/s: 0 falls in 128 episodes. The mean velocity error was 0.125 m/s on the wall
  clock and 0.122 m/s when the simulator waits. The gap comes from the extra plans, not from late cycles:

  | 128 episodes, MPC | Mean velocity error |
  |---|---|
  | simulator waits, extra plan at every change of the stance feet | 0.1224 m/s |
  | simulator waits, one plan every 20 ms | 0.1257 m/s |
  | wall clock, one plan every 20 ms | 0.1254 m/s |

- Median time per cycle: 0.16 ms for the plan thread with the MPC, 0.027 ms for the control thread with the whole-body QP.
- The first four rows were measured before two later changes and have not been repeated. The whole-body QP now gets its memory at
  start-up; before, the control thread allocated once per program run, at the first step on two feet. The loop now also counts control
  cycles that used an old plan; that number is not known for those four rows.

Raw numbers: [`results/`](results/).

## Limits

- State estimation was tested on flat ground only, with assumed sensor errors. There is no delay, mounting error, scale error or
  temperature drift, and the filter starts with the robot level and at rest.
- The estimated height is about 19 mm too large, because the soft foot pads of the simulated robot sink in and the filter does not
  know that.
- The filter detects foot contact from the joint torques, but the MPC and the whole-body controller still take the stance feet from
  the gait clock.
- Slippery ground: no passed test. When feet slide, the velocity estimate is about ten times worse, and the filter's check misses
  almost all of it (see above). Friction 0.25, one strip across the whole path, no push; nothing else was tried.
- On the ordinary floor that check rejected a foot 53 times in the 128 pushed episodes with the assumed sensor errors, and 2233 times
  with errors 5 times larger. Each count is one foot in one 2 ms step, not one slip.
- Filter and controllers know the exact mass, inertia and leg lengths, and, apart from the slippery strip, the friction.
- There is no communication delay; simulator and controller share one process.
- The `odom` topic is the true state of the simulator, also with `estimate:=true`.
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
for t in core sim trot alloc estimator; do ./build/legged_control_loop/test_$t; done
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

# the 128 episodes on the estimated state; "truth" instead of 1 gives the true state, 5 gives 5 times the sensor errors
ros2 run legged_control_loop estimator_exam $LEGGED_MODEL mpc policies/test_episodes_estimator.bin 1.5 0.1 1 0 128

# the slippery strip; add gate=inf to switch the slip check off, "truth" instead of 1 for the true state
ros2 run legged_control_loop estimator_exam $LEGGED_MODEL mpc policies/test_episodes_slip.bin 0 0 1 0 128 \
  strip_from=1.5 strip_to=3.0 strip=0.25

# the animation; needs mujoco, numpy, Pillow, ffmpeg and the ANYmal C scene with meshes from MuJoCo Menagerie
ros2 run legged_control_loop record_episode $LEGGED_MODEL policies/test_episodes_estimator.bin 0 1.5 0.1 10 > episode.csv
python tools/render_episode.py /path/to/anybotics_anymal_c/scene.xml episode.csv out.gif /path/to/font.ttf
```

`controller` is `mpc` or the YAML file of a policy. `estimate:=true` runs it on the estimated state. `cpus` pins physics, control and plan to one CPU each and keeps the other
threads of the process off them.

## Where to look

| File | Content |
|---|---|
| `include/.../latest_value.hpp` | the triple buffer |
| `src/periodic_loop.cpp` | absolute wake-up times, missed and skipped cycles |
| `src/realtime.cpp` | the three threads |
| `src/state_estimator.cpp` | the Kalman filter |
| `src/sensors.cpp` | sensor samples with their errors |
| `src/convex_mpc.cpp`, `src/whole_body.cpp` | the two QPs |
| `apps/loop_node.cpp` | the ROS 2 node |

## Credits

The MPC follows Di Carlo et al., *Dynamic Locomotion in the MIT Cheetah 3 Through Convex Model-Predictive Control* (IROS 2018).
The filter follows Bloesch et al., *State Estimation for Legged Robots: Consistent Fusion of Leg Kinematics and IMU* (RSS 2012).
Both QPs are solved with DAQP. Robot model: ANYmal C from MuJoCo Menagerie, BSD 3-Clause, Copyright 2020 ANYbotics AG, with the
meshes removed and the inertia of the body corrected ([license](model/LICENSE)). Not affiliated with ANYbotics.
