# Inverted pendulum on a cart: LQR, LQI and constrained MPC on real hardware

**Course project · TU Delft SC42035 Integration Project Systems and Control (2025/26) · results page**

![hardware replay](figures/hardware_replay_mpc.gif)

*Replay of a logged hardware run (2× speed): the MPC controller balances the pendulum upright while the cart
tracks a ±20 cm sine reference, and is pushed by hand three times. Cart position and pendulum angle are the
real encoder signals.*

The plant is an underactuated cart-pendulum: a DC motor drives the cart through a belt, the pendulum hangs
from a free hinge, and the controller only reaches the pendulum through the cart's acceleration. Everything
below ran on the physical rig at 100 Hz (Simulink Real-Time).

## What was done

| Step | Result |
| --- | --- |
| **Modelling** | Nonlinear Euler–Lagrange model, linearised around the downward and upright equilibria; discrete-time upright model for design |
| **System identification** | Pendulum parameters frozen from free-swing data; cart friction (viscous, Coulomb, bias) and input gain identified from forced runs: **R² = 0.94** for cart acceleration, **0.97** for pendulum acceleration |
| **LQR / LQI** | Discrete Riccati design on the identified model, plus an input-equivalent friction feedforward; LQI adds a position-integral state against offsets and constant disturbances |
| **Constrained MPC** | 20-step QP with input and input-rate constraints and a Riccati terminal weight, solved in the real-time loop |
| **Hardware tests** | All three controllers balanced the pendulum upright and recovered from hand pushes; disturbance rejection at zero reference: ~1.3–1.4 cm cart RMS, pendulum within 1–2° RMS |

## Tracking on the real rig

![tracking RMSE](figures/tracking_rmse.png)

The MPC tracks with the least phase lag: 24–26 % lower RMSE than LQR/LQI in every scene. LQR and LQI are
nearly identical in tracking; LQI's advantage shows up against low-frequency offsets.

![MPC sine tracking](figures/mpc_sine_tracking.png)

## Identification and controller structure

![friction identification](figures/friction_identification.png)

![controller structure](figures/controller_structure.png)

## Limits

- The deployed MPC has no integral state and no terminal set, so it is a constrained QP-MPC without the full
  stability guarantee of a terminal-set design.
- All controllers receive only a position reference (velocity reference = 0), which causes the phase lag
  visible on moving references.
- RMSE is computed after removing each run's mean cart position, because the logs do not store the
  reference directly.

*This page shows results only. The assignment code is not published, in line with the course's rules on
sharing solutions.*
