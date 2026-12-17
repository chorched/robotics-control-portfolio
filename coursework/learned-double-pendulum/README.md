# Learning-based dynamics and control of a double pendulum

**Course project · TU Delft RO47021 Intelligent Control Systems (2025/26) · results page**

| Lagrangian neural network rollout vs. true dynamics | Iterative learning control after 1,000 trials |
| --- | --- |
| ![LNN rollout](figures/lnn_rollout.gif) | ![ILC tracking](figures/ilc_tracking.gif) |

A two-link pendulum robot, simulated in JAX, used as the carrier for model-based and learning-based control.

## What was done

| Step | Result |
| --- | --- |
| **Analytical model and baselines** | Euler–Lagrange dynamics; PD, PD + gravity compensation, PD + feedforward and computed-torque tracking of joint- and task-space trajectories |
| **Lagrangian neural network** | Learns the Lagrangian so that the predicted motion obeys the Euler–Lagrange structure; trained on simulated trajectories, validation MSE of next-step joint acceleration down to ~1e-6 |
| **Multi-step rollout** | The learned model follows the true chaotic motion for about 7.5 s before the trajectories separate, which is expected for a double pendulum |
| **Control with the learned model** | Computed-torque control using the LNN in place of the analytical model |
| **Iterative learning control** | Learns the feedforward over repeated trials: joint-1 tracking RMSE falls from 0.33 rad to under 0.02 rad within 1,000 iterations |
| **Gaussian-process dynamics** | GP forward-dynamics model with predictive uncertainty, compared with an MLP; used to analyse where the learned model can be trusted |

## Learned dynamics

![LNN training](figures/lnn_training.png)

![LNN rollout states](figures/lnn_rollout_states.png)

## Control

![control with learned model](figures/control_with_learned_model.gif)

![ILC convergence](figures/ilc_convergence.png)

## Gaussian-process forward dynamics

![GP phase portrait](figures/gp_phase_portrait.png)

*Phase portrait of the GP-learned dynamics of the first joint; colour is the predictive standard deviation,
low near the training data and high away from it.*

*This page shows results only. The assignment code is not published, in line with the course's rules on
sharing solutions.*
