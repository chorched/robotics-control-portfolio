r"""Identify the STS3215 motor and gear friction from public SO-101 data, then test it.

Data: NAD ``data/so101`` (``go_up_and_stay_still`` and ``pick_and_place``, payloads
empty/200/300/400/500 g; 8 train / 1 validation / 1 test file each, ~62 Hz). Each CSV has
position, goal, signed Present_Load, Present_Current (magnitude), velocity and bus
voltage. While the payload is held, ``force_z`` = -m g (weight-derived label, no F/T
sensor on this rig).

Steps (all on the train split)::

    1. servo law      Present_Load vs goal - position             -> P, punch, deadband
    2. electrical     u V = R i_m + k_e w,  i_m = I_s / |u|        -> R, k_e
    3. load torque    tau_load = M qdd + bias - J^T f_ext          (MuJoCo inverse dynamics)
    4. mechanical     tau_load = k_t i_m - tau_c sgn w - b_v w      -> k_t, tau_c, b_v
    5. standstill     |k_t i_m - tau_load| quantile                 -> tau_s (friction band)
    6. Stribeck       slow sliding samples                         -> w_s

Test (validation + test splits): estimate the held weight from telemetry and compare with
m g. Estimators: ``proxy`` tau = c Load + b; ``proxy_v`` adds bus voltage; ``motor`` adds
back-EMF and moving friction (0 at rest); ``motor_side`` also uses the friction value
measured at rest after the arm last moved in the same direction (one-sided approach).

    python -m servo_compliance.motor_id --nad <NAD>/data/so101 --xml <NAD>/robot_so101/so101_new_calib.xml
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np

from . import motor as Mo

GRAVITY_JOINTS = [1, 2, 3]  # shoulder_lift, elbow_flex, wrist_flex: the ones a vertical force loads
JOINT_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
W_REST, W_FAST, W_SLOW = 0.02, 0.3, 0.02  # rad/s
TAU_GLITCH = 2.94  # N m: STS3215 stall torque; |tau_load| above it = differentiation glitch, dropped
SG_WIN = 15


# ---------------------------------------------------------------- I/O + inverse dynamics (doing)

def read_split(nad_dir: str, split: str) -> list[dict]:
    """Read every CSV of a split. Returns raw columns; no processing."""
    out = []
    for path in sorted(glob.glob(os.path.join(nad_dir, "*", "*", split, "*.csv"))):
        a = np.genfromtxt(path, delimiter=",", names=True, encoding="utf-8")
        col = lambda p: np.column_stack([a[f"{p}{i}"] for i in range(1, 7)]).astype(float)  # noqa: E731
        rel = os.path.relpath(path, nad_dir).replace(os.sep, "/")
        out.append(dict(name=rel, payload=rel.split("/")[1], t=a["timestamp"].astype(float), q=col("pos"),
                        goal=col("goal_pos"), load=col("load"), current=col("current"), vel=col("vel"),
                        volts=col("volts"), force_z=a["force_z"].astype(float)))
    return out


class RigidBody:
    """MuJoCo model used only as a calculator: gravity/inertia torques and tip Jacobian."""

    def __init__(self, xml: str) -> None:
        import mujoco

        self.mj = mujoco
        self.m = mujoco.MjModel.from_xml_path(xml)
        # rigid body only: joint damping and friction are what we identify, so they must not
        # already sit inside the inverse dynamics (armature = reflected rotor inertia stays)
        self.m.dof_damping[:] = 0.0
        self.m.dof_frictionloss[:] = 0.0
        self.d = mujoco.MjData(self.m)  # scratch buffer, overwritten on every call
        self.site = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")

    def inverse(self, q, qd, qdd, f_ext):
        """Per sample: (tau_load, J_z). tau_load = M qdd + bias - J^T f_ext."""
        m, d, mj = self.m, self.d, self.mj
        n = len(q)
        tau, jz = np.zeros((n, 6)), np.zeros((n, 6))
        jp = np.zeros((3, m.nv))
        for k in range(n):
            d.qpos[:6], d.qvel[:6], d.qacc[:6] = q[k], qd[k], qdd[k]
            mj.mj_inverse(m, d)
            mj.mj_jacSite(m, d, jp, None, self.site)
            tau[k] = d.qfrc_inverse[:6] - jp[:, :6].T @ f_ext[k]
            jz[k] = jp[2, :6]
        return tau, jz


# ---------------------------------------------------------------- feature building (pure apart from the model call)

def smooth_derivatives(t, q):
    from scipy.signal import savgol_filter

    dt = float(np.median(np.diff(t)))
    return (savgol_filter(q, SG_WIN, 2, axis=0), savgol_filter(q, SG_WIN, 2, deriv=1, delta=dt, axis=0),
            savgol_filter(q, SG_WIN, 2, deriv=2, delta=dt, axis=0))


def build_features(tr: dict, body: RigidBody) -> dict:
    qs, qd, qdd = smooth_derivatives(tr["t"], tr["q"])
    held = tr["force_z"] > -900
    f_ext = np.zeros((len(qs), 3))
    f_ext[held, 2] = tr["force_z"][held]
    tau, jz = body.inverse(qs, qd, qdd, f_ext)
    return dict(name=tr["name"], payload=tr["payload"], u=Mo.compute_duty(tr["load"]),
                load=tr["load"], v=Mo.compute_bus_voltage(tr["volts"]), w=qd,
                i_s=tr["current"] * Mo.CURRENT_LSB_A, tau=tau, jz=jz,
                tau_rb=tau + _weight_torque(jz, f_ext),  # rigid body only: the held weight removed again
                held=held, fz=np.where(held, tr["force_z"], 0.0),
                side=np.column_stack([last_motion_sign(qd[:, j]) for j in range(6)]),
                e_steps=np.round((tr["goal"] - tr["q"]) / Mo.RAD_PER_STEP))


def _weight_torque(jz, f_ext):
    """J_z^T f_z: the part of tau_load that the held weight contributes (added back = rigid body only)."""
    return jz * f_ext[:, 2:3]


def concat(feats: list[dict], key: str) -> np.ndarray:
    return np.concatenate([f[key] for f in feats])


# ---------------------------------------------------------------- identification (pure)

def identify_servo_law(e_steps, load) -> dict:
    """Most common |Load| for each |error| 0..8 steps, and the linear law through them."""
    out = {}
    for j in GRAVITY_JOINTS:
        e, L = np.abs(e_steps[:, j]).astype(int), np.abs(load[:, j]).astype(int)
        mode = {int(k): int(Counter(L[e == k]).most_common(1)[0][0]) for k in range(0, 9) if np.any(e == k)}
        ks = np.array([k for k in mode if k >= 2])
        slope, icpt = np.polyfit(ks, [mode[k] for k in ks], 1)
        out[JOINT_NAMES[j]] = {"modeLoadByErrorSteps": mode, "countsPerStep": float(slope),
                               "punchCounts": float(icpt), "deadbandSteps": int(max(k for k in mode if mode[k] == 0))}
    return out


def identify(feats: list[dict]) -> dict:
    u, v, w, i_s, tau, side, load = (concat(feats, k) for k in ("u", "v", "w", "i_s", "tau", "side", "load"))
    joints = {}
    for j in GRAVITY_JOINTS:
        ok = np.abs(tau[:, j]) < TAU_GLITCH
        uj, vj, wj, ij, tj, sj = u[ok, j], v[ok, j], w[ok, j], i_s[ok, j], tau[ok, j], side[ok, j]
        elec = Mo.fit_electrical(uj, vj, wj, ij)
        i_m = Mo.compute_armature_current(uj, vj, wj, elec["r_ohm"], elec["k_e"])
        mech = Mo.fit_mechanical(i_m, wj, tj, W_FAST)
        rest = np.abs(wj) < W_REST
        r_rest = mech["k_t"] * i_m - tj  # friction the joint holds (plus rigid-body model error)
        side_med = {str(s_): float(np.median(r_rest[rest & (sj == s_)])) for s_ in (1, -1)}
        # stiction = half the gap between the two approach directions (model error cancels in the gap)
        tau_s = max(0.5 * (side_med["1"] - side_med["-1"]), abs(mech["tau_c"]))
        strib = Mo.fit_stribeck_velocity(i_m, wj, tj, mech["k_t"], mech["tau_c"], tau_s, mech["b_v"], W_SLOW, W_FAST)
        p = Mo.assemble_params(elec, mech, tau_s, strib["w_s"])
        joints[JOINT_NAMES[j]] = {"params": p.to_dict(), "electrical": elec, "mechanical": mech, "stribeck": strib,
                                  "rest": {"n": int(rest.sum()), "median": float(np.median(r_rest[rest])),
                                           "q05": float(np.quantile(r_rest[rest], 0.05)),
                                           "q95": float(np.quantile(r_rest[rest], 0.95)),
                                           "bySide": side_med, "gapNm": side_med["1"] - side_med["-1"]},
                                  "proxy": Mo.fit_proxy(load[ok, j], tj),
                                  "proxyV": _fit_proxy_v(uj * vj, tj), "droppedGlitches": int((~ok).sum())}
    return joints


def _fit_proxy_v(uv, tau):
    c, b = np.linalg.lstsq(np.column_stack([uv, np.ones_like(uv)]), tau, rcond=None)[0]
    return {"c": float(c), "b": float(b)}


def last_motion_sign(w) -> np.ndarray:  # noqa: D401
    """Sign of the most recent sample with |w| >= W_FAST/3 (0 before any motion). Pure scan."""
    out = np.zeros(len(w))
    s = 0.0
    for k, x in enumerate(w):
        if abs(x) >= W_FAST / 3:
            s = float(np.sign(x))
        out[k] = s
    return out


# ---------------------------------------------------------------- evaluation (pure)

def estimate_weight(f: dict, joints: dict, method: str) -> np.ndarray:
    """Estimated vertical tip force f_z (N) for every sample of one trajectory."""
    tau_ext = np.zeros((len(f["u"]), len(GRAVITY_JOINTS)))
    for c, j in enumerate(GRAVITY_JOINTS):
        name = JOINT_NAMES[j]
        J = joints[name]
        p = Mo.MotorParams(**J["params"])
        tau_rb = f["tau_rb"][:, j]
        if method == "proxy":
            tau_m = J["proxy"]["c"] * f["load"][:, j] + J["proxy"]["b"]
        elif method == "proxy_v":
            tau_m = J["proxyV"]["c"] * f["u"][:, j] * f["v"][:, j] + J["proxyV"]["b"]
        else:
            rest_val = 0.0
            if method == "motor_side":
                sv, side = J["rest"]["bySide"], f["side"][:, j]
                rest_val = np.where(side > 0, sv["1"], np.where(side < 0, sv["-1"], 0.0))
            tau_m = (Mo.compute_motor_torque(f["u"][:, j], f["v"][:, j], f["w"][:, j], p)
                     - Mo.compute_friction_estimate(f["w"][:, j], p, W_REST, rest_val))
        tau_ext[:, c] = tau_m - tau_rb
    # tau_ext = -J_z^T f_z for a force f_z acting on the tip  (tau_load = tau_rb - J^T f)
    return -Mo.compute_tip_force_z(tau_ext, f["jz"][:, GRAVITY_JOINTS])


def evaluate(feats: list[dict], joints: dict) -> dict:
    """Held-weight error per task, split into standstill and moving samples."""
    methods = ["proxy", "proxy_v", "motor", "motor_side"]
    out = {}
    for task in sorted({f["name"].split("/")[0] for f in feats}):
        rows = {m: {"rest": [], "moving": [], "trialMean": []} for m in methods}
        for f in feats:
            if f["name"].split("/")[0] != task or not f["held"].any():
                continue
            speed = np.max(np.abs(f["w"][:, GRAVITY_JOINTS]), axis=1)[f["held"]]
            for m in methods:
                err = estimate_weight(f, joints, m)[f["held"]] - f["fz"][f["held"]]
                rows[m]["rest"].append(err[speed < W_REST])
                rows[m]["moving"].append(err[speed >= W_REST])
                rows[m]["trialMean"].append(float(np.mean(err)))
        out[task] = {}
        for m in methods:
            rest, mov = np.concatenate(rows[m]["rest"]), np.concatenate(rows[m]["moving"])
            out[task][m] = {"maeRestN": _mae(rest), "biasRestN": float(np.mean(rest)) if len(rest) else None,
                            "maeMovingN": _mae(mov), "biasMovingN": float(np.mean(mov)) if len(mov) else None,
                            "nRest": int(len(rest)), "nMoving": int(len(mov)),
                            "trialMeanErrorsN": [round(x, 3) for x in rows[m]["trialMean"]]}
    return out


def _mae(x) -> float | None:
    return float(np.mean(np.abs(x))) if len(x) else None


def plot_samples(feats: list[dict], joints: dict, joint: int = 1, n: int = 1500, seed: int = 0) -> dict:
    """A reproducible subsample for the figures (the raw data is not redistributed). Pure."""
    name = JOINT_NAMES[joint]
    p = Mo.MotorParams(**joints[name]["params"])
    u, v, w, i_s, tau, side = (concat(feats, k)[:, joint] for k in ("u", "v", "w", "i_s", "tau", "side"))
    m = (np.abs(u) >= 0.08) & (np.abs(tau) < TAU_GLITCH)
    idx = np.random.default_rng(seed).choice(np.flatnonzero(m), size=min(n, int(m.sum())), replace=False)
    i_m = np.sign(u[idx]) * i_s[idx] / np.abs(u[idx])
    rest = np.flatnonzero((np.abs(w) < W_REST) & (np.abs(tau) < TAU_GLITCH))
    i_rest = Mo.compute_armature_current(u[rest], v[rest], w[rest], p.r_ohm, p.k_e)
    r_rest = p.a * p.r_ohm * i_rest - tau[rest]
    return {"joint": name, "uV": (u[idx] * v[idx]).round(4).tolist(), "iM": i_m.round(4).tolist(),
            "w": w[idx].round(4).tolist(),
            "restResidual": {str(s_): r_rest[side[rest] == s_].round(3)[:: max(1, int((side[rest] == s_).sum()) // n)]
                             .tolist() for s_ in (1, -1)}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nad", required=True)
    ap.add_argument("--xml", required=True)
    ap.add_argument("--out", type=Path, default=Path("results/motor_id.json"))
    args = ap.parse_args()

    body = RigidBody(args.xml)
    train = [build_features(t, body) for t in read_split(args.nad, "train")]
    held_out = [build_features(t, body) for s in ("validation", "test") for t in read_split(args.nad, s)]
    law = identify_servo_law(concat(train, "e_steps"), concat(train, "load"))
    joints = identify(train)
    ev = evaluate(held_out, joints)
    plot = plot_samples(train, joints)
    vt = concat(train, "v")
    result = {"servoLaw": law, "joints": joints, "heldWeightEstimate": ev, "plotSamples": plot,
              "busVoltage": {"min": float(vt.min()), "p01": float(np.quantile(vt, 0.01)),
                             "median": float(np.median(vt)), "max": float(vt.max())},
              "files": {"train": len(train), "heldOut": len(held_out)}}
    for name, J in joints.items():
        p = J["params"]
        print(f"{name:13s} R={p['r_ohm']:.2f} ohm  k_e={p['k_e']:.2f}  k_t={J['mechanical']['k_t']:.2f}  "
              f"tau_c={p['tau_c']:.3f}  tau_s={p['tau_s']:.3f}  w_s={p['w_s']:.3f}  b_v={p['b_v']:.3f}")
    for task, rows in ev.items():
        for m, s in rows.items():
            print(f"{task:22s} {m:11s} rest MAE {s['maeRestN']:.2f} N (bias {s['biasRestN']:+.2f})  "
                  f"moving MAE {s['maeMovingN']:.2f} N (bias {s['biasMovingN']:+.2f})  n={s['nRest']}/{s['nMoving']}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
