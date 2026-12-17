# Robotics & Control Portfolio

[![tests](https://github.com/chorched/robotics-control-portfolio/actions/workflows/tests.yml/badge.svg)](https://github.com/chorched/robotics-control-portfolio/actions/workflows/tests.yml)

**Allen (Changhao) Li** · MSc Systems and Control, TU Delft · [LinkedIn](https://www.linkedin.com/in/allen-li-767913163)

Projects in robot control, system identification and reinforcement learning for control. Each one starts
from a concrete control problem, builds the model and the controller, and measures the result against
tuned baselines. Limits are stated at the end of every page.

## Projects

<table>
<tr>
<td width="50%" valign="top">
<a href="projects/residual-rl/"><img src="projects/residual-rl/figures/demo_tracking.gif" width="100%"></a><br>
<a href="projects/residual-rl/"><b>Residual PPO on an impedance controller</b></a><br>
Torque-level end-effector tracking on a 7-DoF Fetch arm in MuJoCo under friction, mass error and force pulses.<br><br>
Beats the tuned impedance controller in <b>7 of 8</b> cells (<b>5.5 vs 34.7 mm</b> nominal) · plain PPO ends 60–80% of episodes early
</td>
<td width="50%" valign="top">
<a href="projects/dough-manipulation/"><img src="projects/dough-manipulation/media/hero_dough_skills.gif" width="100%"></a><br>
<a href="projects/dough-manipulation/"><b>Dough manipulation in simulation</b></a><br>
Four studies on a soft, batch-varying material: PPO + system identification for pressing, stress feedback vs learned policies for stretching, latency-compensated visual servoing, GPU MPM handling with ILC.<br><br>
Pressing <b>70% → 8% → 53–60%</b> after sys-ID (best scripted: 42%) · ILC matched CMA-ES with <b>40 vs 192</b> trials · <b>1.7 mm</b> grasp error at 0–300 ms latency
</td>
</tr>
<tr>
<td width="50%" valign="top">
<a href="projects/servo-compliance/"><img src="projects/servo-compliance/figures/demo_admittance.gif" width="100%"></a><br>
<a href="projects/servo-compliance/"><b>Compliant control of a low-cost servo arm</b></a><br>
Force control on an SO-101 that only accepts position commands: servo audit, actuator calibration, delayed admittance stability.<br><br>
Actuator model NRMSE <b>0.164 → 0.085</b> · derived stability limit confirmed in closed-loop MuJoCo
</td>
<td width="50%" valign="top">
<a href="coursework/inverted-pendulum-hardware/"><img src="coursework/inverted-pendulum-hardware/figures/hardware_replay_mpc.gif" width="100%"></a><br>
<a href="coursework/inverted-pendulum-hardware/"><b>Inverted pendulum: LQR, LQI and MPC on real hardware</b></a> <i>(course project)</i><br>
Modelling, friction identification and three controllers deployed on a physical cart-pendulum.<br><br>
Identification <b>R² 0.94 / 0.97</b> · constrained MPC tracks with <b>24–26%</b> lower RMSE than LQR/LQI
</td>
</tr>
<tr>
<td width="50%" valign="top">
<a href="coursework/learned-double-pendulum/"><img src="coursework/learned-double-pendulum/figures/lnn_rollout.gif" width="100%"></a><br>
<a href="coursework/learned-double-pendulum/"><b>Learned dynamics and control of a double pendulum</b></a> <i>(course project)</i><br>
Lagrangian neural networks, Gaussian-process dynamics, computed-torque control and iterative learning control.<br><br>
ILC tracking RMSE <b>0.33 → &lt;0.02 rad</b> · LNN rollout follows the chaotic motion for ~7.5 s
</td>
<td width="50%" valign="top">
</td>
</tr>
</table>

## Skills shown

Control: impedance and admittance control, visual servoing, LQR/LQI, constrained MPC, computed-torque control, iterative
learning control, stability analysis with delay · Identification: actuator calibration, friction
identification, material identification, real-to-sim parameter identification · Learning for control: PPO, residual RL, domain
randomisation, behaviour cloning, flow matching, Lagrangian neural networks, Gaussian processes · Tools: Python, PyTorch, MuJoCo,
Stable-Baselines3, JAX, MATLAB/Simulink.

More robot-learning work: [robot-learning-portfolio](https://github.com/chorched/robot-learning-portfolio).

```bash
git clone https://github.com/chorched/robotics-control-portfolio
cd robotics-control-portfolio/projects/<project>
pip install -r requirements.txt
```
