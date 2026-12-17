r"""DC motor and gear-friction model of an STS3215 joint (output side).

Why: ``Present_Load`` is the PWM duty the servo's own position loop puts on the
motor. The STS3215 has no current loop in position mode, so the duty sets the
motor *voltage* (V_m = u * V_bus), not the torque. Between duty and joint torque sit
the bus voltage, the back-EMF and the gear friction. With a 2 N press only ~0.4 N m
reaches the shoulder, the same order as the friction, so a plain ``c * Load + b``
proxy cannot hold 2 N reliably.

Model (all quantities referred to the joint/output shaft, L neglected: the
electrical time constant is well under one 2 ms step)::

    i_m   = (u V_bus - k_e w) / R                       armature current
    tau_m = k_t i_m = a u V_bus - b_e w                 a = k_t / R,  b_e = k_t k_e / R
    tau_f = sgn(w) [tau_c + (tau_s - tau_c) exp(-(w/w_s)^2)] + b_v w      moving
    |tau_f| <= tau_s                                                       standstill
    tau_m - tau_f = tau_load   (= M qdd + bias - J^T f_ext)

Back-EMF damping ``b_e`` and viscous friction ``b_v`` both multiply w, so torque
data alone only gives their sum. The current register separates them: the shunt
sits in the supply line, so ``Present_Current`` reads the supply current
I_s = |u| |i_m|, and u V_bus = R i_m + k_e w is linear in (i_m, w).

Every function here is pure (arrays in, arrays out). Fitting returns new parameter
objects; nothing in this module touches a simulator, a file or global state.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import numpy as np

STEPS_PER_REV = 4096
RAD_PER_STEP = 2.0 * np.pi / STEPS_PER_REV
LOAD_LSB = 0.001  # duty fraction per Present_Load count
CURRENT_LSB_A = 6.5e-3
VOLT_LSB = 0.1  # Present_Voltage is in decivolts

# 12 V STS3215 (1:345) vendor listing, used only as a sanity prior: 30 kg cm stall
# torque and ~2.7 A stall current at 12 V; R = 12 / 2.7 ~ 4.4 ohm.
DATASHEET_12V = dict(v=12.0, stall_torque_nm=2.94, stall_current_a=2.7, gear=345)


@dataclass(frozen=True)
class MotorParams:
    a: float  # N m per volt of applied motor voltage  (k_t / R, output side, includes gear efficiency)
    b_e: float  # back-EMF damping, N m s / rad          (k_t k_e / R)
    tau_c: float  # Coulomb friction, N m
    tau_s: float  # breakaway (stiction) torque, N m
    w_s: float  # Stribeck velocity, rad/s
    b_v: float  # viscous friction, N m s / rad
    r_ohm: float = float("nan")  # armature resistance (from the current fit)
    k_e: float = float("nan")  # back-EMF constant at the output, V s / rad

    def to_dict(self) -> dict:
        return {k: float(v) for k, v in asdict(self).items()}


# ---------------------------------------------------------------- decoding (pure)

def compute_duty(load_counts) -> np.ndarray:
    """Signed Present_Load counts (as stored in NAD) -> duty in [-1, 1]."""
    return np.asarray(load_counts, float) * LOAD_LSB


def compute_bus_voltage(volts_dv) -> np.ndarray:
    return np.asarray(volts_dv, float) * VOLT_LSB


def compute_velocity(vel_steps) -> np.ndarray:
    return np.asarray(vel_steps, float) * RAD_PER_STEP


# ---------------------------------------------------------------- forward model (pure)

def compute_motor_torque(duty, v_bus, w, p: MotorParams) -> np.ndarray:
    """Torque the motor delivers at the joint before friction."""
    return p.a * np.asarray(duty) * np.asarray(v_bus) - p.b_e * np.asarray(w)


def compute_friction_moving(w, p: MotorParams) -> np.ndarray:
    """Stribeck + viscous friction for a joint that is sliding (w != 0)."""
    w = np.asarray(w, float)
    stribeck = p.tau_c + (p.tau_s - p.tau_c) * np.exp(-((w / p.w_s) ** 2))
    return np.sign(w) * stribeck + p.b_v * w


def compute_friction_estimate(w, p: MotorParams, w_guard: float, rest_value=0.0) -> np.ndarray:
    """Friction an estimator subtracts: the moving model above ``w_guard``, else ``rest_value``.

    At standstill the true friction is anywhere in [-tau_s, tau_s]; ``rest_value`` is the
    estimator's guess (0 = band centre, or +-tau_c for a known approach direction).
    """
    w = np.asarray(w, float)
    return np.where(np.abs(w) >= w_guard, compute_friction_moving(w, p), rest_value)


def compute_external_torque(duty, v_bus, w, tau_model, p: MotorParams, w_guard: float, rest_value=0.0):
    """tau_ext = motor torque - friction - (inertia + Coriolis + gravity) from the rigid-body model."""
    return (compute_motor_torque(duty, v_bus, w, p)
            - compute_friction_estimate(w, p, w_guard, rest_value) - np.asarray(tau_model))


def compute_servo_duty(e_steps, p_counts: float = 4.0, deadband_steps: int = 1, punch_counts: float = 12.0,
                       max_counts: float = 1000.0) -> np.ndarray:
    """STS3215 position loop, as recovered from the public data (see motor_id.py).

    Present_Load = sign(e) * (punch + P * |e|) for |e| > deadband, else 0, with e the
    position error in encoder steps (goal - present, in the servo's own sign). In NAD:
    P = 4 counts/step, punch 12 counts, deadband 1 step
    (|e| = 2 -> 20 counts, 3 -> 24, ...; 4 counts/step matches the LeRobot default P_Coefficient 32 / 8). Returns
    Present_Load counts; ``compute_duty`` turns them into duty.
    """
    e = np.asarray(e_steps, float)
    mag = np.where(np.abs(e) > deadband_steps, punch_counts + p_counts * np.abs(e), 0.0)
    return np.sign(e) * np.minimum(mag, max_counts)


def compute_tip_force_z(tau_ext, jac_z) -> np.ndarray:
    """Vertical tip force that best explains tau_ext = J_z^T f_z (least squares over joints).

    ``tau_ext`` (n, j) and ``jac_z`` (n, j): returns f_z (n,). Sign: f_z > 0 = upward force
    *on the arm* (e.g. a plate pushing back); a held mass gives f_z = -m g.
    """
    tau_ext, jac_z = np.atleast_2d(tau_ext), np.atleast_2d(jac_z)
    return np.sum(jac_z * tau_ext, axis=1) / np.maximum(np.sum(jac_z * jac_z, axis=1), 1e-12)


# ---------------------------------------------------------------- identification (pure)

def _lstsq(A, y):
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return coef


def fit_electrical(duty, v_bus, w, supply_current_a, min_duty: float = 0.08) -> dict:
    """R and k_e from u V = R i_m + k_e w, with i_m = sign(u) I_s / |u| (supply-side shunt).

    Only samples with |u| >= min_duty are used (I_s / |u| is ill-conditioned near 0). The
    register has no sign, so the fit assumes the motor is motoring (i_m has the sign of u);
    braking samples, where back-EMF exceeds u V, bias it slightly.
    """
    u, v, w, i_s = (np.asarray(x, float) for x in (duty, v_bus, w, supply_current_a))
    m = np.abs(u) >= min_duty
    i_m = np.sign(u[m]) * i_s[m] / np.abs(u[m])
    A = np.column_stack([i_m, w[m]])
    y = u[m] * v[m]
    r_ohm, k_e = _lstsq(A, y)
    res = y - A @ np.array([r_ohm, k_e])
    return {"r_ohm": float(r_ohm), "k_e": float(k_e), "n": int(m.sum()),
            "r2": float(1 - res.var() / max(y.var(), 1e-12))}


def compute_armature_current(duty, v_bus, w, r_ohm: float, k_e: float) -> np.ndarray:
    """i_m = (u V_bus - k_e w) / R."""
    return (np.asarray(duty) * np.asarray(v_bus) - k_e * np.asarray(w)) / r_ohm


def fit_mechanical(i_m, w, tau_load, w_fast: float) -> dict:
    """k_t, tau_c, b_v from samples sliding faster than ``w_fast`` (past the Stribeck dip).

    tau_load = k_t i_m - tau_c sgn(w) - b_v w. If b_v comes out negative it is refitted at 0.
    """
    i_m, w, tau = (np.asarray(x, float) for x in (i_m, w, tau_load))
    m = np.abs(w) >= w_fast
    A = np.column_stack([i_m[m], -np.sign(w[m]), -w[m]])
    k_t, tau_c, b_v = _lstsq(A, tau[m])
    if b_v < 0:
        k_t, tau_c = _lstsq(A[:, :2], tau[m])
        b_v = 0.0
    res = tau[m] - A @ np.array([k_t, tau_c, b_v])
    return {"k_t": float(k_t), "tau_c": float(tau_c), "b_v": float(b_v), "n": int(m.sum()),
            "rmse": float(np.sqrt(np.mean(res**2))), "r2": float(1 - res.var() / max(tau[m].var(), 1e-12))}


def fit_stribeck_velocity(i_m, w, tau_load, k_t, tau_c, tau_s, b_v, w_lo, w_hi, grid=None) -> dict:
    """1-D search for w_s on slowly sliding samples (w_lo <= |w| < w_hi)."""
    i_m, w, tau = (np.asarray(x, float) for x in (i_m, w, tau_load))
    m = (np.abs(w) >= w_lo) & (np.abs(w) < w_hi)
    grid = np.geomspace(0.005, 1.0, 41) if grid is None else grid

    def rmse(ws):
        p = MotorParams(a=0, b_e=0, tau_c=tau_c, tau_s=tau_s, w_s=ws, b_v=b_v)
        r = tau[m] - (k_t * i_m[m] - compute_friction_moving(w[m], p))
        return float(np.sqrt(np.mean(r**2)))

    errs = [rmse(g) for g in grid]
    k = int(np.argmin(errs))
    return {"w_s": float(grid[k]), "rmse": errs[k], "rmseCoulombOnly": rmse(1e-6), "n": int(m.sum())}


def fit_static_band(duty, v_bus, w, tau_load, a: float, w_rest: float, q: float = 0.95) -> dict:
    """Standstill: the residual a uV - tau_load is the friction the joint is holding.

    Its ``q`` quantile of |residual| estimates the breakaway torque tau_s; the median is
    the bias a band-centre estimator would carry.
    """
    u, v, w, tau = (np.asarray(x, float) for x in (duty, v_bus, w, tau_load))
    m = np.abs(w) < w_rest
    r = a * u[m] * v[m] - tau[m]
    return {"tau_s": float(np.quantile(np.abs(r), q)), "median": float(np.median(r)),
            "n": int(m.sum())}


def fit_proxy(load_counts, tau_load) -> dict:
    """Baseline: tau = c * Load + b, ignoring bus voltage, velocity and friction."""
    x, y = np.asarray(load_counts, float), np.asarray(tau_load, float)
    c, b = _lstsq(np.column_stack([x, np.ones_like(x)]), y)
    return {"c": float(c), "b": float(b)}


def assemble_params(elec: dict, mech: dict, tau_s: float, w_s: float) -> MotorParams:
    r, k_e, k_t = elec["r_ohm"], elec["k_e"], mech["k_t"]
    return MotorParams(a=k_t / r, b_e=k_t * k_e / r, tau_c=mech["tau_c"], tau_s=max(tau_s, mech["tau_c"]),
                       w_s=w_s, b_v=mech["b_v"], r_ohm=r, k_e=k_e)


def with_voltage_scale(p: MotorParams, scale: float) -> MotorParams:
    """Parameters an estimator would hold if it assumed V_bus fixed (gain absorbs V)."""
    return replace(p, a=p.a * scale)
