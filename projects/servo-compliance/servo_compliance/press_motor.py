r"""Force control on an SO-101 whose servos are simulated as DC motors with gear friction.

``press.py`` drives MuJoCo position actuators (an ideal spring kp). Here every joint is a
torque actuator fed by a model of the STS3215 as it was identified from public data
(``motor_id.py``)::

    firmware  Load = sign(e) (punch + P |e|),  |e| > 1 step       (P = 4 counts/step, punch 12)
    motor     tau_m = a u V_bus - b_e w                           (a = k_t / R, b_e = k_t k_e / R)
    gears     MuJoCo frictionloss = tau_s (sticks at rest)  +  Stribeck relief while sliding

Three experiments, all simulation only:

``calibrate``  per joint, constant-velocity sweeps in free space (no contact), the way it
               would be done on the real arm. The recorded Load, bus voltage, current and
               position go through the same identification as the real data; gravity comes
               from the rigid-body model. Output: estimated a, b_e, tau_c, tau_s, a c*Load+b proxy,
               and the friction left at rest after moving up / down.
``press``      the closed-loop press of ``press.py`` (2 N on a 300 N/m plate, 50 Hz, one sample
               delay, g = 0.5) with four force estimators, at the calibration voltage and on a
               sagging 11 V supply:
                   proxy        tau = c Load + b                    (old approach)
                   motor        a u V - b_e w - friction(w), 0 at rest
                   motor_side   as motor, at rest uses the friction measured after the same
                                approach direction (the press always comes from above)
                   motor_dither as motor, plus a +-A square dither on the joint commands and a
                                two-sample average of the estimate
``bound``      steady-state check |f_ss - f_d| <= delta + |e_ss| and the friction-band
               prediction |e_ss| <= sum_j |J_zj| tau_s,j / ||J_z||^2.

    python -m servo_compliance.press_motor --xml <SO101>/so101_new_calib.xml --id results/motor_id.json
"""

from __future__ import annotations

import argparse
import json
from collections import deque
from pathlib import Path

import numpy as np

from . import motor as Mo
from . import motor_id as MI
from .admittance import dead_zone
from .press import (APPROACH_V, DELTA, DT, EPS, F_D, F_TOUCH, NARM, NSUB, Q_NOM, T_RUN, T_SS, 
                    TRAVEL_UP, PressSim, build_xml)

V_CAL = 12.2  # bus voltage during calibration (NAD median)
SWEEP_SPEEDS = (0.05, 0.1, 0.2, 0.4, 0.8)  # rad/s
SWEEP_SPAN = 0.6  # rad, travelled in SWEEP_STAIRS stairs with a hold on each
SWEEP_STAIRS = 6
HOLD_S = 0.6
TRAVEL_DOWN_M = 0.03  # deeper than press.py so a biased estimator shows as a wrong force, not a pinned reference
DITHER_JOINTS = (1, 2)
FS_HZ = 1.0 / DT


# ---------------------------------------------------------------- truth model (pure)

def truth_params(motor_id: dict) -> list[Mo.MotorParams]:
    """Joint-frame (positive) motor parameters for the 6 joints from the real-data fit.

    NAD reports Load and torque with opposite signs, so magnitudes are used. Joints that the
    data cannot identify (pan, roll, gripper) reuse the shoulder values; a negative Coulomb
    term (wrist, not identifiable) is replaced by half the stiction.
    """
    by = motor_id["joints"]
    out = []
    for name in MI.JOINT_NAMES:
        p = by.get(name, by["shoulder_lift"])["params"]
        tau_s = abs(p["tau_s"])
        tau_c = p["tau_c"] if p["tau_c"] > 0 else 0.5 * tau_s
        out.append(Mo.MotorParams(a=abs(p["a"]), b_e=abs(p["b_e"]), tau_c=min(tau_c, tau_s), tau_s=tau_s,
                                  w_s=p["w_s"], b_v=max(p["b_v"], 0.0), r_ohm=p["r_ohm"], k_e=abs(p["k_e"])))
    return out


def compute_firmware(goal, q, w, params: list[Mo.MotorParams], v_bus: float):
    """Load counts and motor torque for all joints. Pure."""
    e_steps = np.round((np.asarray(goal) - np.asarray(q)) / Mo.RAD_PER_STEP)
    load = Mo.compute_servo_duty(e_steps)
    u = Mo.compute_duty(load)
    a = np.array([p.a for p in params])
    b_e = np.array([p.b_e for p in params])
    return load, a * u * v_bus - b_e * np.asarray(w)


def compute_stribeck_relief(w, params: list[Mo.MotorParams]) -> np.ndarray:
    """Torque that lowers MuJoCo's constant frictionloss (= tau_s) to the Stribeck curve while sliding."""
    w = np.asarray(w, float)
    ts = np.array([p.tau_s for p in params])
    tc = np.array([p.tau_c for p in params])
    ws = np.array([p.w_s for p in params])
    bv = np.array([p.b_v for p in params])
    return np.sign(w) * (ts - tc) * (1.0 - np.exp(-((w / ws) ** 2))) - bv * w


def compute_supply_current(load, q_w, params, v_bus):
    """What Present_Current would read: |u| |i_m|, quantised to 6.5 mA. Pure."""
    u = Mo.compute_duty(load)
    i_m = np.array([(u[j] * v_bus - p.k_e * q_w[j]) / p.r_ohm for j, p in enumerate(params)])
    return np.round(np.abs(u) * np.abs(i_m) / Mo.CURRENT_LSB_A) * Mo.CURRENT_LSB_A


# ---------------------------------------------------------------- simulator (doing)

class MotorSim(PressSim):
    """PressSim with torque actuators driven by the firmware + motor model."""

    def __init__(self, xml_path: str, truth: list[Mo.MotorParams], v_bus: float) -> None:
        super().__init__(xml_path)
        m = self.m
        m.actuator_gainprm[:, 0] = 1.0
        m.actuator_biasprm[:, :3] = 0.0
        m.actuator_ctrlrange[:] = m.actuator_forcerange[:]
        m.dof_damping[:6] = 0.0  # all speed-dependent torque comes from back-EMF + friction below
        m.dof_frictionloss[:6] = [p.tau_s for p in truth]
        # stiff friction constraint: with MuJoCo's default soft one a held joint creeps ~0.01 rad
        # in 3 s instead of sticking, which would erase stiction from the experiment
        m.dof_solref[:6] = (0.0005, 1.0)
        m.dof_solimp[:6, :3] = (0.99, 0.999, 0.001)
        self.truth, self.v_bus = truth, v_bus
        self.goal = Q_NOM.copy()
        self.load = np.zeros(6)

    # SIDE EFFECT: writes ctrl / qfrc_applied and advances the physics by one step
    def physics_step(self) -> None:
        d = self.d
        goal6 = np.concatenate([self.goal, d.qpos[NARM:6]])
        self.load, tau = compute_firmware(goal6, d.qpos[:6], d.qvel[:6], self.truth, self.v_bus)
        d.ctrl[:6] = tau
        d.qfrc_applied[:6] = compute_stribeck_relief(d.qvel[:6], self.truth)
        self.mj.mj_step(self.m, d)

    def settle(self, t: float) -> None:  # SIDE EFFECT: advances the simulation
        self.goal = self.q_ref.copy()
        for _ in range(int(round(t / self.m.opt.timestep))):
            self.physics_step()

    def step(self, q_cmd) -> None:  # SIDE EFFECT: advances one control period
        self.goal = np.clip(q_cmd, self.lo, self.hi)
        for _ in range(NSUB):
            self.physics_step()

    def telemetry(self) -> dict:
        """Register readings at this instant (quantised like the real servo). Reads state only."""
        d = self.d
        return {"load": self.load[:NARM].copy(),
                "v": round(self.v_bus * 10.0) / 10.0,
                "q": np.round(d.qpos[:NARM] / Mo.RAD_PER_STEP) * Mo.RAD_PER_STEP,
                "i_s": compute_supply_current(self.load, d.qvel[:6], self.truth, self.v_bus)[:NARM]}


# ---------------------------------------------------------------- calibration experiment

def sweep_profile(q0: float, speed: float, stairs: int = 1) -> np.ndarray:
    """Goal trajectory for one joint at 50 Hz: up then down over SWEEP_SPAN in ``stairs`` steps,
    holding HOLD_S on each. stairs = 1 is a plain constant-velocity sweep (moving samples:
    back-EMF, Coulomb); many stairs give standstill samples over a wide gravity range,
    approached from both sides (proxy, stiction). Pure.
    """
    hold = lambda q: np.full(int(FS_HZ * HOLD_S), q)  # noqa: E731
    stair = SWEEP_SPAN / stairs
    ramp = np.arange(1, int(round(stair / speed * FS_HZ)) + 1) * speed / FS_HZ
    parts, q = [hold(q0)], q0
    for direction in (1, -1):
        for _ in range(stairs):
            parts += [q + direction * ramp, hold(q + direction * stair)]
            q += direction * stair
    return np.concatenate(parts)


def run_sweeps(xml_free: str, truth, v_bus: float, body: MI.RigidBody) -> list[dict]:
    """Record every sweep and turn it into the feature dicts that motor_id.identify expects."""
    feats = []
    for j in MI.GRAVITY_JOINTS:
        for speed, stairs in [(v, 1) for v in SWEEP_SPEEDS] + [(0.1, SWEEP_STAIRS)]:
            sim = MotorSim(xml_free, truth, v_bus)
            sim.settle(2.0)
            rec = {k: [] for k in ("load", "v", "q", "i_s")}
            for g in sweep_profile(Q_NOM[j], speed, stairs):
                cmd = Q_NOM.copy()
                cmd[j] = g
                sim.step(cmd)
                for k, x in sim.telemetry().items():
                    rec[k].append(x)
            feats.append(sweep_features({k: np.array(v) for k, v in rec.items()}, body))
    return feats


def sweep_features(rec: dict, body: MI.RigidBody) -> dict:
    n = len(rec["q"])
    t = np.arange(n) * DT
    q6 = np.column_stack([rec["q"], np.zeros(n)])
    qs, qd, qdd = MI.smooth_derivatives(t, q6)
    tau, jz = body.inverse(qs, qd, qdd, np.zeros((n, 3)))
    pad = lambda x: np.column_stack([x, np.zeros(n)])  # noqa: E731
    return dict(u=pad(Mo.compute_duty(rec["load"])), v=np.tile(np.asarray(rec["v"])[:, None], 6), w=qd,
                i_s=pad(rec["i_s"]), tau=tau, load=pad(rec["load"]),
                side=np.column_stack([MI.last_motion_sign(qd[:, k]) for k in range(6)]))


def with_proxies(est: dict, feats: list[dict], motor_id: dict) -> dict:
    """Attach the c*Load + b baselines. Returns a new dict.

    ``proxyStatic``: fitted on the standstill parts of the sweeps (hang the arm, regress).
    Here stiction (~0.5 N m) exceeds the gravity change over the sweep, the servo error sits
    in its 1-step deadband and Load mostly reads 0, so c comes out ~0: reported, not used.
    ``proxy`` (used): the previous project's way, fitted on real NAD trajectories against
    model torque (motor_id.json); NAD's Load sign is opposite to the joint frame, hence -c.
    """
    load, tau, w = (MI.concat(feats, k) for k in ("load", "tau", "w"))
    out = {k: dict(v) for k, v in est.items()}
    for j in MI.GRAVITY_JOINTS:
        name = MI.JOINT_NAMES[j]
        rest = np.abs(w[:, j]) < MI.W_REST
        out[name]["proxyStatic"] = Mo.fit_proxy(load[rest, j], tau[rest, j])
        real = motor_id["joints"][name]["proxy"]
        out[name]["proxy"] = {"c": -real["c"], "b": real["b"]}
    return out


def calibration_summary(est: dict, truth) -> dict:
    out = {}
    for j in MI.GRAVITY_JOINTS:
        name = MI.JOINT_NAMES[j]
        e, t = est[name]["params"], truth[j]
        out[name] = {k: {"true": float(getattr(t, k)), "est": float(e[k])} for k in ("a", "b_e", "tau_c", "tau_s")}
        out[name]["restBySide"] = est[name]["rest"]["bySide"]
        out[name]["proxy"] = est[name]["proxy"]
        out[name]["proxyStatic"] = est[name]["proxyStatic"]
    return out


# ---------------------------------------------------------------- force estimators (pure)

def estimate_tau_ext(method: str, tel: dict, w, grav, est: dict, side) -> np.ndarray:
    """External joint torque (arm joints) from one telemetry sample."""
    tau = np.zeros(NARM)
    for j in range(NARM):
        name = MI.JOINT_NAMES[j]
        if name not in est:  # pan / roll carry no vertical load here
            continue
        E = est[name]
        if method == "proxy":
            tau_m = E["proxy"]["c"] * tel["load"][j] + E["proxy"]["b"]
        else:
            p = Mo.MotorParams(**E["params"])
            rest = 0.0
            if method == "motor_side" and side[j] != 0:
                rest = E["rest"]["bySide"]["1" if side[j] > 0 else "-1"]
            tau_m = (Mo.compute_motor_torque(Mo.compute_duty(tel["load"][j]), tel["v"], w[j], p)
                     - Mo.compute_friction_estimate(w[j], p, MI.W_REST, rest))
        tau[j] = tau_m - grav[j]
    return tau


def compute_band_bound(J_z, est: dict) -> float:
    """Largest tip-force error the standstill friction band can cause (LS tip-force formula)."""
    ts = np.array([est[MI.JOINT_NAMES[j]]["params"]["tau_s"] if MI.JOINT_NAMES[j] in est else 0.0
                   for j in range(NARM)])
    return float(np.sum(np.abs(J_z) * ts) / max(float(J_z @ J_z), 1e-12))


# ---------------------------------------------------------------- closed-loop press (doing)

class MotorPressRig:
    def __init__(self, base_xml: str, ke: float, truth, v_bus: float) -> None:
        free = MotorSim(build_xml(base_xml, None), truth, v_bus)
        free.settle(4.0)
        self.p0 = free.ee()
        top = float(self.p0[2] - 0.008 - 0.0002)
        self.sim = MotorSim(build_xml(base_xml, ke, self.p0[:2], top), truth, v_bus)
        self.sim.settle(4.0)
        self.snap = self.sim.snapshot()

    def measure_keff(self) -> float:
        s = self.sim
        s.restore(self.snap)
        q = s.q_ref.copy()
        offs, fs = [], []
        for k in range(2, 9):
            p = self.p0.copy()
            p[2] -= 0.001 * k
            q = s.ik(p, q)
            s.q_ref = q.copy()
            s.settle(1.5)
            offs.append(0.001 * k)
            fs.append(s.f_true())
        return float(np.polyfit(offs, fs, 1)[0])

    def run(self, D_a: float, delay: int, method: str, est: dict, dither: float = 0.0, seed: int = 0) -> dict:
        s = self.sim
        s.restore(self.snap)
        rng = np.random.default_rng(seed)
        s.q_ref = s.q_ref + rng.normal(0.0, 0.002, NARM)  # where the joints stick differs per seed
        s.settle(1.0)
        buf: deque = deque(maxlen=delay + 1)
        f_hist: deque = deque(maxlen=2)
        q_cmd = s.q_ref.copy()
        p_ref = s.ee()
        z_lo, z_hi = self.p0[2] - TRAVEL_DOWN_M, self.p0[2] + TRAVEL_UP
        q_prev = s.telemetry()["q"]
        side = np.zeros(NARM)
        t_run, n_steps, k, n_pin = None, 0, 0, 0
        trace = []
        while True:
            tel = s.telemetry()
            w = (tel["q"] - q_prev) / DT
            q_prev = tel["q"]
            side = np.where(np.abs(w) >= MI.W_FAST / 3, np.sign(w), side)
            J, grav = s.jac_grav(tel["q"])
            tau_ext = estimate_tau_ext(method, tel, w, grav, est, side)
            f_hat = -np.linalg.solve(J @ J.T + EPS * np.eye(3), J @ tau_ext)[2]
            f_hist.append(f_hat)
            buf.append(float(np.mean(f_hist)) if dither > 0 else f_hat)
            f_seen = buf[0]
            if t_run is None:
                p_ref[2] -= APPROACH_V * DT
                if s.f_true() >= F_TOUCH:
                    t_run = 0.0
            else:
                p_ref[2] += (DT / D_a) * dead_zone(f_seen - F_D, DELTA)
            p_ref[2] = min(max(p_ref[2], z_lo), z_hi)
            n_pin += int(t_run is not None and (p_ref[2] <= z_lo + 1e-9 or p_ref[2] >= z_hi - 1e-9))
            q_cmd = s.ik(p_ref, q_cmd)
            cmd = q_cmd.copy()
            if dither > 0:
                cmd[list(DITHER_JOINTS)] += dither * (1 if k % 2 == 0 else -1)
            s.step(cmd)
            n_steps += 1
            k += 1
            if t_run is not None:
                trace.append((t_run, s.f_true(), f_seen))
                t_run += DT
                if t_run >= T_RUN - 1e-9:
                    break
            if n_steps > (T_RUN + 4.0) / DT:
                break
        tr = np.array(trace)
        win = tr[:, 0] >= T_RUN - T_SS
        f_ss = tr[win, 1]
        J_z = s.jac_grav(s.telemetry()["q"])[0][2]
        e_ss = float(np.mean(tr[win, 1] - tr[win, 2]))
        err = float(abs(f_ss.mean() - F_D))
        return {"ssErr": err, "ripple": float(np.std(f_ss)), "eSS": e_ss,
                "boundHolds": bool(err <= DELTA + abs(e_ss) + 1e-6), "pinnedFrac": n_pin / max(1, len(tr)),
                "bandBoundN": compute_band_bound(J_z, est), "trace": tr[::2].round(4).tolist()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--xml", required=True)
    ap.add_argument("--id", type=Path, default=Path("results/motor_id.json"))
    ap.add_argument("--ke", type=float, default=300.0)
    ap.add_argument("--g", type=float, default=0.5)
    ap.add_argument("--d", type=int, default=1)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--dither", type=float, nargs="*", default=[0.01, 0.03])
    ap.add_argument("--out", type=Path, default=Path("results/motor_press.json"))
    args = ap.parse_args()

    motor_id = json.loads(args.id.read_text())
    truth = truth_params(motor_id)
    xml_free = build_xml(args.xml, None)
    body = MI.RigidBody(xml_free)
    sweeps = run_sweeps(xml_free, truth, V_CAL, body)
    est = with_proxies(MI.identify(sweeps), sweeps, motor_id)
    result = {"truth": [p.to_dict() for p in truth], "calibration": calibration_summary(est, truth), "runs": []}
    for name, c in result["calibration"].items():
        print(name, {k: (round(v["true"], 3), round(v["est"], 3)) for k, v in c.items() if isinstance(v, dict)
                     and "true" in v})

    for v_bus in (V_CAL, 11.0):
        rig = MotorPressRig(args.xml, args.ke, truth, v_bus)
        k_eff = rig.measure_keff()
        D_a = k_eff * DT / args.g
        configs = [("proxy", 0.0), ("motor", 0.0), ("motor_side", 0.0)] + [("motor_dither", a) for a in args.dither]
        for method, amp in configs:
            runs = [rig.run(D_a, args.d, "motor" if method == "motor_dither" else method, est, amp, seed=s)
                    for s in range(args.seeds)]
            row = {"vBus": v_bus, "kEff": k_eff, "method": method, "dither": amp,
                   "ssErr": [r["ssErr"] for r in runs], "ripple": [r["ripple"] for r in runs],
                   "eSS": [r["eSS"] for r in runs], "boundHolds": [r["boundHolds"] for r in runs],
                   "bandBoundN": runs[0]["bandBoundN"], "pinnedFrac": [r["pinnedFrac"] for r in runs],
                   "trace": runs[0]["trace"]}
            result["runs"].append(row)
            print(f"V={v_bus:4.1f} k_eff={k_eff:5.0f} {method:12s} A={amp:.3f}  |f_ss-f_d| "
                  f"{np.mean(row['ssErr']):.3f} (max {np.max(row['ssErr']):.3f})  ripple {np.mean(row['ripple']):.3f}  "
                  f"|e_ss| {np.mean(np.abs(row['eSS'])):.3f}  bound {sum(row['boundHolds'])}/{len(runs)}  "
                  f"band {row['bandBoundN']:.2f} N  pinned {np.max(row['pinnedFrac']):.2f}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result))


if __name__ == "__main__":
    main()
