# Robotics & Control Portfolio

**Allen Li** · MSc Systems and Control, TU Delft · [LinkedIn](https://www.linkedin.com/in/allen-li-767913163) · [GitHub profile](https://github.com/chorched) · learned policies: [robot-learning-portfolio](https://github.com/chorched/robot-learning-portfolio)

Work in robot control, system identification and learning for control, measured against tuned baselines.

## Projects

<table>
<tr>
<td colspan="2" valign="top">
<a href="projects/legged-control-loop/"><img src="projects/legged-control-loop/media/control_loop.png" alt="Four threads and how late the control thread wakes up" width="100%"></a><br>
<a href="projects/legged-control-loop/"><b>Fixed-rate control loop for a legged robot</b></a> <i>(C++, ROS 2, simulation)</i><br>
Convex MPC at 50 Hz and whole-body control at 500 Hz for a trotting ANYmal C. The simulator runs on the wall clock and does not wait for the controller, and every late cycle is counted. A Kalman filter on an IMU and the joints can replace the simulator's true state (flat floor, assumed sensor errors).<br><br>
<b>12 of 640,000</b> control cycles missed on a desktop PC (not hard real time) · <b>0 falls in 128</b> sideways pushes of 1.5 m/s
</td>
</tr>
<tr>
<td width="50%" valign="top">
<a href="coursework/inverted-pendulum-hardware/"><img src="coursework/inverted-pendulum-hardware/figures/hardware_replay_mpc.gif" width="100%"></a><br>
<a href="coursework/inverted-pendulum-hardware/"><b>Inverted pendulum on real hardware</b></a> <i>(course project)</i><br>
LQR, LQI and constrained MPC on a physical cart-pendulum at 100 Hz.<br><br>
MPC tracks with <b>24–26%</b> lower RMSE than LQR/LQI
</td>
<td width="50%" valign="top">
<a href="https://github.com/chorched/robot-learning-portfolio/tree/main/projects/quadruped-hind-legs"><img src="https://raw.githubusercontent.com/chorched/robot-learning-portfolio/main/projects/quadruped-hind-legs/media/walk_getup_push.gif" width="100%"></a><br>
<a href="https://github.com/chorched/robot-learning-portfolio/tree/main/projects/quadruped-hind-legs"><b>Quadruped on its hind legs</b></a> <i>(simulation, in the robot-learning repository)</i><br>
ANYmal C walks on its hind legs, stays up when pushed, and gets back up after a fall. PPO in Isaac Lab, tested in MuJoCo.<br><br>
<b>1030/1036</b> pushes of 1-2 m/s survived (best of two training seeds)
</td>
</tr>
<tr>
<td width="50%" valign="top">
<a href="https://github.com/chorched/dough-manipulation-sim"><img src="media/hero_dough_skills.gif" width="100%"></a><br>
<a href="https://github.com/chorched/dough-manipulation-sim"><b>Dough manipulation in simulation</b></a> <i>(separate repository, with code)</i><br>
Five studies on a soft, batch-varying material: a differentiable GPU simulator, depth-camera feedback, PPO, behaviour cloning and diffusion policy, system identification, visual servoing.<br><br>
<b>58 vs 35 of 64</b> pieces twisted correctly with camera feedback, against a tuned fixed program (idealised grip)
</td>
<td width="50%" valign="top">
<a href="https://github.com/chorched/robot-learning-portfolio/tree/main/projects/vla-realtime"><img src="https://raw.githubusercontent.com/chorched/robot-learning-portfolio/main/projects/vla-realtime/media/moving_target.gif" width="100%"></a><br>
<a href="https://github.com/chorched/robot-learning-portfolio/tree/main/projects/vla-realtime"><b>Real-time execution of a VLA policy</b></a> <i>(simulation, in the robot-learning repository, with code)</i><br>
A slow GPU policy in a 20 Hz control loop: latency, stale actions and what decides real-time success. Clip: a moving target. Predicting its path raised success from 0.16-0.17 to 0.45-0.48 at 0.025-0.075 m/s, and lowered it from 0.40 to 0.17 at 0.10 m/s.<br><br>
Success <b>0/24 → 15/24</b> after fixing the stale-action rule
</td>
</tr>
</table>

## Skills shown

Control: LQR/LQI, constrained MPC, whole-body control, visual servoing, iterative learning control · Identification: friction
identification, material identification, real-to-sim parameter identification · Learning for control: PPO, domain
randomisation, behaviour cloning, diffusion policy · Tools: C++, ROS 2, Python, PyTorch, MuJoCo, NVIDIA Warp, MATLAB/Simulink.
