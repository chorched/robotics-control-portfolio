# Compliant control of a low-cost servo arm

**SO-101 · STS3215 hobby servos · actuator identification · admittance control · MuJoCo**

![block diagram](figures/block_diagram.png)

The SO-101 is a ~€200 arm built from Feetech STS3215 servos. The servos accept position commands
only and have no torque sensor. Can such an arm still feel contact and press with a controlled force?

I worked through the chain bottom-up: what the servo registers actually mean, a servo model fitted to
real-robot data, a force estimator built on that model, and an admittance controller with a stability
condition derived on paper and then checked in simulation. A learned payload detector is tested
separately, on tasks it was not trained on.

![admittance demo](figures/demo_admittance.gif)

*Calibrated SO-101 in MuJoCo pressing a spring-mounted plate to 2 N with a one-sample sensing delay. Below the derived limit (g = 0.5) the force settles; above it (g = 1.2) the loop never settles and the reference hits its travel limits. Regenerate with `figures/make_demo_gif.py`.*

## Results

| Step | Result |
| --- | --- |
| **Signal audit** | `Present_Load` is a PWM duty cycle, not a torque; `Present_Current` is sign-magnitude and LeRobot reads it as unsigned. On real data the duty cycle is the better torque proxy (R² 0.56–0.83 per joint vs 0.01–0.71). |
| **Servo model** | Fitted to public real-robot trajectories: test NRMSE **0.164 → 0.085** against the public MuJoCo model. The effective gain is $k_p = 14.1$; the public model uses 998. |
| **Stability condition** | Pure-damping admittance with $d$ samples of sensing delay is stable iff $0 < g < 2\sin\frac{\pi}{2(2d+1)}$, i.e. $g<2$ for $d=0$ and $g<1$ for $d=1$. In closed-loop MuJoCo, sustained instability starts **exactly at $g=1$ and $g=2$**. |
| **Force accuracy** | Bound $\lvert f_{ss}-f_d\rvert \le \delta + \lvert e_{ss}\rvert$ held on **16/16** evaluable runs; best steady-state error 0.022 N at $f_d = 2$ N. |
| **Motor model** | From the same public data: the servo firmware law (`Load = 12 + 4·|e|` counts past a 1-step deadband), armature resistance **R ≈ 4.0–4.5 Ω**, back-EMF **k_e ≈ k_t ≈ 1.8–2.1** (output side), Coulomb friction **0.57 N·m** at the shoulder. This explains the black-box gain: $(k_t/R)\,V_{bus}\,P = 13$ vs fitted 14.1. |
| **Holding 2 N** | In MuJoCo with that motor model: `c·Load + b` misses by **0.85 N**; voltage + back-EMF + friction model misses by **0.12–0.16 N**, also on an 11 V supply (5 seeds). |
| **Learned payload detection** | On an unseen task a small 1D-CNN reaches AUROC 0.85–1.00, above a physics-residual baseline in 3 of 4 directions. Its decision threshold does **not** transfer, and re-thresholding with ≤ 4 labels per class failed the pre-registered gate (2/4 directions). |

## 1 · Servo model from real data

The public SO-101 MuJoCo model ships with $k_p = 998$. I replayed the recorded commands of real 0 g
trajectories from the [NeuralActuator dataset](https://huggingface.co/datasets/frankzydou/NAD) open loop.
I then identified a global $k_p$, $k_v$ and joint friction with a log grid followed by Nelder–Mead
on two training trajectories. The validation split was not used in the fit, and the test split is the one reported.

![calibration](figures/result_calibration.png)

The fitted gain should be read as an *effective* replay gain. It absorbs servo lag that a rigid MuJoCo
position actuator cannot represent. It also makes the arm soft: about 680 N/m vertically at the press
pose, which shapes everything downstream.

## 2 · Admittance control and its stability limit

The controller moves the position reference in proportion to the force error, with a dead zone
$S_\delta$ and damping $D_a$:

$$
p_r[k+1] = p_r[k] - \frac{\Delta t}{D_a}\,S_\delta\big(\hat f[k-d] - f_d\big).
$$

Against a contact of effective stiffness $k_\text{eff}$ (arm and plate springs in series) the force error
obeys $e[k+1] = e[k] - g\,e[k-d]$ with $g = k_\text{eff}\Delta t / D_a$. Its characteristic polynomial
$z^{d+1} - z^d + g$ has all roots inside the unit circle iff

$$
0 < g < g_{\max}(d) = 2\sin\frac{\pi}{2(2d+1)} .
$$

I tested this on the calibrated arm pressing a spring-mounted plate. The force was estimated only from
quantised, noisy, delayed `Present_Load` readings, with gravity and Coulomb friction compensated.

![stability](figures/result_stability.png)

The sustained boundary lands where the theory puts it. Intermittent failures start earlier, around
$g \approx 0.7$ for $d = 1$: the linear model has no servo lag, no joint damping and no sensor noise.
For hardware I would therefore keep $g \le 0.5$. Past the boundary the force does not run away.
Instead the reference limit-cycles between its travel limits at about 2 Hz:

![traces](figures/result_traces.png)

I also reproduced an existing compliance loop (Minimalist Compliance Control) in the same simulator,
as a reference point: force correlation 0.90, MAE 1.12 N.

## 3 · From PWM duty to torque: a motor model with friction

`Present_Load` is the duty the servo's own position loop puts on the motor. The STS3215 has no
current loop in position mode, so the duty sets the motor **voltage** $u\,V_{bus}$, not the torque.
Between duty and joint torque sit the bus voltage, the back-EMF and the gear friction, and at a 2 N
press only about 0.4 N·m reaches the shoulder: friction is the same size as the signal.

$$
i_m = \frac{u\,V_{bus} - k_e\,\omega}{R},\qquad
\tau_m = k_t\, i_m,\qquad
\tau_m - \tau_f(\omega) = M\ddot q + c + g - J^\top f_{ext}
$$

with $\tau_f = \tau_c\,\mathrm{sgn}\,\omega + b_v\,\omega$ while sliding and $|\tau_f| \le \tau_s$ at rest.

![motor identification](figures/result_motor_id.png)

**Identification on real data** (`motor_id.py`, NAD SO-101, 80 training trajectories, 5 payloads):

1. **Firmware law.** Load against position error is a staircase: 0 for $|e| \le 1$ step, then
   $12 + 4|e|$ counts (punch plus P gain). Load carries no information beyond the servo's own
   position error.
2. **Electrical.** `Present_Current` reads the *supply* current $|u|\,|i_m|$, so
   $u V = R\,i_m + k_e\,\omega$ is linear: $R$ = 4.47 / 4.12 / 3.95 Ω (shoulder / elbow / wrist,
   R² 0.95–0.98). The vendor's 12 V, 2.7 A stall figure gives 4.4 Ω.
3. **Mechanical.** With $i_m$ known, regress the model torque (MuJoCo inverse dynamics plus the held
   weight) on $i_m$, $\mathrm{sgn}\,\omega$ and $\omega$: $k_t$ = 1.77 / 2.07 / 2.07, which is
   $k_e$ again (1.84 / 1.99 / 2.17), as it must be for a DC motor. Coulomb friction 0.57 / 0.51 / 0.18 N·m.
4. **Standstill.** The friction the arm holds when stopped depends on the direction it came from:
   +0.43 vs −0.29 N·m at the shoulder.

Back-EMF ($b_e = k_t k_e / R \approx 0.73$ N·m·s/rad) and viscous friction both scale with $\omega$;
torque data alone only gives their sum, the current register separates them.

On held-out real trajectories (`go_up_and_stay_still`, held weight 2–4.9 N), the motor model with
the one-sided rest value cuts the **bias** of the weight estimate from +0.94 N to +0.15 N; the
**spread** (MAE ≈ 1.0 N) stays, because where in the friction band a joint stops is not observable.
On `pick_and_place` the motor model is worse than the proxy (MAE 1.35–1.89 N vs 1.00–1.06 N): there the
"held" label spans the whole grasp, including frames where the object still rests on the table.

**Closed loop in simulation** (`press_motor.py`). Every joint becomes a torque actuator driven by
the identified firmware law, motor and friction (a stiff MuJoCo friction constraint, so joints
really stick). A calibration that would transfer to the real arm, constant-velocity sweeps and a
staircase per joint in free space, re-identifies the parameters: $a$ within 1–3 %, $b_e$ within
2–15 %, $\tau_c$ within 1–7 % on shoulder and elbow (wrist about 25–35 % low). Then the arm holds 2 N on a
300 N/m plate:

![motor press](figures/result_motor_press.png)

| Estimator | 12.2 V | 11.0 V (supply sag) |
| --- | --- | --- |
| `c·Load + b` (previous approach) | 0.85 N | 0.84 N |
| motor model (V, back-EMF, Coulomb when sliding, 0 at rest) | **0.16 N** | **0.12 N** |
| + rest friction from the approach side | 0.75 N | 1.62 N |
| + ±0.01 / 0.03 rad dither, 2-sample average | 0.21 / 0.24 N | 0.32 / 0.23 N |

Mean $|f_{ss} - f_d|$ over 5 seeds; the bound $|f_{ss}-f_d| \le \delta + |e_{ss}|$ held in 50/50 runs.
The worst case the friction band allows, $\sum_j |J_{zj}|\,\tau_{s,j} / \lVert J_z\rVert^2 \approx 3.5$ N,
is larger than the target: whether 2 N can be held depends on the joints sliding into contact,
which a slow admittance approach does. The one-sided rest value, which helped on the real
static holds, transfers badly to contact: in free space the arm stops against gravity, in contact
against the plate. Dither breaks stiction but adds 0.1 N of ripple and did not beat the plain model.

**The same loop as a digital control problem.** The force-error recursion has the open loop
$L(z) = g\,z^{-d}/(z-1)$, a discrete integrator with $d$ samples of delay. Crossover is at
$\theta_c = 2\arcsin(g/2)$ and

$$ \mathrm{PM} = 90^\circ - (d + \tfrac12)\,\theta_c , $$

which reaches zero exactly at the root-locus limit $g = 2\sin\frac{\pi}{2(2d+1)}$. The practical
$g = 0.5$ at $d = 1$ is PM 46.6° and gain margin 2; the delay alone costs $d\,\theta_c = 29^\circ$.
Sampling at 30× the closed-loop bandwidth means $g = 2\pi/30 \approx 0.21$ and PM 72°.

![phase margin](figures/result_phase_margin.png)

## 4 · Learned payload detection on a new task

Can servo telemetry tell whether the arm is carrying a load, on a task the detector never saw?
On the NAD dataset (OpenManipulator-X and SO-101), each detector was trained and calibrated on one task
family and tested on every trajectory of the other.

![load detection](figures/result_load_detection.png)

The ranking transfers, but the threshold does not. A detector moved to a new task needs labelled data
from that task, or a score calibration that is stable across tasks. A follow-up attempt to set the
threshold from unloaded target trajectories alone also failed its gate (0/4 directions). The pretrained
NeuralActuator force model reproduces its published accuracy on CPU (force MAE 0.086 N vs 0.12 N
reported) but scores only 0.69 AUROC on the unseen task.

## Code

```
servo_compliance/
  sts3215.py            register decoding (sign-magnitude current, PWM-duty load)
  calibration.py        MuJoCo replay, NRMSE, kp/kv/friction identification, torque-proxy regression
  admittance.py         control law, closed-form stability limit, phase margin, idealised 1-DoF press
  motor.py              DC motor + friction model, firmware law, identification (pure functions)
  motor_id.py           identification on public SO-101 data, held-weight test
  press_motor.py        motor-model arm in MuJoCo: calibration sweeps, 2 N press, four estimators
  press.py              closed-loop press on the calibrated arm: estimator, admittance, IK, k_eff test
  load_detector.py      dual-head 1D-CNN payload detector (PyTorch)
  threshold_transfer.py AUROC, threshold transfer, few-label re-thresholding (numpy only)
results/                numbers behind every figure; load_scores.json = per-trajectory detector scores
figures/                make_figures.py regenerates all plots
tests/                  18 tests: stability limit, phase margin, register decoding, firmware law,
                        motor identification on synthetic data, reproduction of the registered gate
```

```bash
pip install numpy matplotlib pytest            # analysis, figures, tests
pip install mujoco scipy                       # simulation
pytest tests
python -m servo_compliance.threshold_transfer  # reproduces the B6t/B7t numbers from the shipped scores

# with the public data and model (not redistributed here):
#   NAD:      https://huggingface.co/datasets/frankzydou/NAD           -> data/so101
#   SO-101:   https://github.com/TheRobotStudio/SO-ARM100              -> Simulation/SO101/so101_new_calib.xml
python -m servo_compliance.calibration --nad <NAD>/data/so101 --xml <SO101>/so101_new_calib.xml [--fit]
python -m servo_compliance.press --xml <SO101>/so101_new_calib.xml --d 1 --g 0.5
python -m servo_compliance.press --xml <SO101>/so101_new_calib.xml --boundary
python -m servo_compliance.motor_id --nad <NAD>/data/so101 --xml <NAD>/robot_so101/so101_new_calib.xml
python -m servo_compliance.press_motor --xml <SO101>/so101_new_calib.xml --seeds 5
python figures/make_motor_figures.py
```

**Reproducibility check.** With this cleaned-up code, `calibration.py --fit` gives the original
parameters to four digits ($k_p = 14.0887$, objective 0.5405) and the same test NRMSE (0.0847 vs 0.1643).
`press.py` measures the same $k_\text{eff} = 246.6$ N/m. Its 5-seed boundary run gives
d = 1: 5, 5, 5, 3, 2, 0 stable runs at g = 0.6 … 1.2, and d = 0: 4, 1, 3, 1, 0, 0 at g = 1.4 … 2.5.
These match the original run within seed noise; the figures show the original run.

## Limits

- Everything is simulation or public offline data. The hardware stage (SO-101 follower arm, load cell,
  springs) has not started.
- The joint sign/offset mapping is only identifiable on 2 of 6 joints; the others are tie-broken to the
  identity. Only one trajectory was used to choose it.
- With the soft calibrated arm, stiff plates (2–10 kN/m) are dominated by arm compliance, so the
  "hard contact" cases mostly test the arm.
- The motor model's torque side rests on the public MuJoCo rigid-body model; its mass errors land
  in the identified friction. Velocity is only resolved to ~0.08 rad/s, so no Stribeck curve could be
  identified, and the friction term makes the estimate noisy while joints move (see the trace).
- The current register has no sign; the electrical fit assumes the motor is motoring.
- The SO-101 data has no valid force labels. Force-estimation accuracy is therefore only measured on
  OpenManipulator-X, and each direction has only 10 payload-free trajectories, so false-acceptance rates
  are resolved to 0.1.
