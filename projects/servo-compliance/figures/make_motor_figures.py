"""Figures for the motor-model extension (results/motor_id.json, results/motor_press.json).

    python figures/make_motor_figures.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT.parents[1] / "common"))
sys.path.insert(0, str(ROOT))
import viz_style as V  # noqa: E402
from servo_compliance import admittance as A  # noqa: E402

V.apply()
MID = json.loads((ROOT / "results" / "motor_id.json").read_text(encoding="utf-8"))
PRESS = json.loads((ROOT / "results" / "motor_press.json").read_text(encoding="utf-8"))


def motor_identification():
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.9))
    # (a) servo law
    ax = axes[0]
    law = MID["servoLaw"]["shoulder_lift"]["modeLoadByErrorSteps"]
    e = np.array(sorted(int(k) for k in law))
    L = np.array([law[str(k)] for k in e])
    ax.plot(e, L, "o", color=V.BLUE, ms=7, zorder=3, label="most common |Load| (NAD)")
    ee = np.linspace(2, 8, 10)
    ax.plot(ee, 12 + 4 * ee, color=V.ORANGE, lw=1.6, ls="--", label="12 + 4|e|")
    ax.axvspan(-0.3, 1.5, color=V.MUTED, alpha=0.12, lw=0)
    ax.text(0.6, 38, "deadband\n|e| ≤ 1", ha="center", fontsize=9, color=V.TEXT_2)
    ax.set_xlabel("position error |e| (encoder steps)")
    ax.set_ylabel("|Present_Load| (0.1 % duty)")
    ax.set_title("a · Servo firmware law")
    ax.legend(loc="lower right", fontsize=8.5)
    # (b) electrical fit
    ax = axes[1]
    ps = MID["plotSamples"]
    p = MID["joints"][ps["joint"]]["params"]
    uv, im, w = (np.array(ps[k]) for k in ("uV", "iM", "w"))
    pred = p["r_ohm"] * im + p["k_e"] * w
    ax.plot(pred, uv, ".", color=V.BLUE, ms=3, alpha=0.5)
    lim = [min(pred.min(), uv.min()), max(pred.max(), uv.max())]
    ax.plot(lim, lim, color=V.ORANGE, lw=1.4, ls="--")
    r2 = MID["joints"][ps["joint"]]["electrical"]["r2"]
    ax.set_xlabel("$R\\,i_m + k_e\\,\\omega$  (V)")
    ax.set_ylabel("$u\\,V_{bus}$  (V)")
    ax.set_title(f"b · Back-EMF fit, shoulder (R² {r2:.2f})")
    ax.text(0.04, 0.93, f"R = {p['r_ohm']:.2f} Ω\n$k_e$ = {abs(p['k_e']):.2f} V·s/rad", transform=ax.transAxes,
            va="top", fontsize=9, color=V.TEXT)
    # (c) friction hysteresis at rest
    ax = axes[2]
    rr = ps["restResidual"]
    bins = np.linspace(-1.5, 1.5, 41)
    ax.hist(rr["1"], bins=bins, color=V.BLUE, alpha=0.75, label="stopped after moving +", density=True)
    ax.hist(rr["-1"], bins=bins, color=V.ORANGE, alpha=0.6, label="stopped after moving −", density=True)
    side = MID["joints"][ps["joint"]]["rest"]["bySide"]
    for k, c in (("1", V.BLUE), ("-1", V.ORANGE)):
        ax.axvline(side[k], color=c, lw=1.6, ls="--")
    ax.set_xlabel("friction held at standstill (N·m)")
    ax.set_ylabel("density")
    ax.set_title("c · Stiction depends on approach side")
    ax.legend(loc="upper left", fontsize=8.5)
    fig.suptitle("STS3215 motor model identified from public SO-101 data (NAD, 80 train trajectories)",
                 x=0.02, ha="left", fontsize=12.5, weight="bold")
    V.caption(fig, "Real data, offline. Torque side uses the MuJoCo rigid-body model; no force sensor on this rig. "
                   "k_t from the torque fit ≈ k_e from the current fit (1.8–2.1), as an ideal DC motor requires.")
    fig.tight_layout()
    V.save(fig, HERE / "result_motor_id.png")


def press_comparison():
    runs = PRESS["runs"]
    labels = {"proxy": "c·Load + b", "motor": "motor model", "motor_side": "motor + one-sided",
              "motor_dither": "motor + dither"}
    keys = [(r["method"], r["dither"]) for r in runs if r["vBus"] == runs[0]["vBus"]]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.0), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    x = np.arange(len(keys))
    for off, v, c in ((-0.19, 12.2, V.BLUE), (0.19, 11.0, V.ORANGE)):
        rows = {(r["method"], r["dither"]): r for r in runs if r["vBus"] == v}
        mean = [np.mean(rows[k]["ssErr"]) for k in keys]
        hi = [np.max(rows[k]["ssErr"]) for k in keys]
        ax.bar(x + off, mean, width=0.36, color=c, label=f"V_bus = {v:.1f} V", zorder=2)
        ax.plot(x + off, hi, "_", color=V.TEXT, ms=14, mew=1.6, zorder=3)
    ax.axhline(0.1, color=V.MUTED, lw=1, ls=":")
    ax.text(len(keys) - 0.5, 0.12, "dead zone δ = 0.1 N", ha="right", fontsize=8.5, color=V.TEXT_2)
    ax.set_xticks(x, [labels[m] + (f"\nA = {a:.2f} rad" if a else "") for m, a in keys], fontsize=8.5)
    ax.set_ylabel("|f_ss − f_d| (N), mean of 5 seeds; − = max")
    ax.set_title("a · Steady-state error holding 2 N (calibrated at 12.2 V)")
    ax.legend(loc="upper right", fontsize=8.5)
    ax.grid(axis="x", visible=False)
    ax = axes[1]
    for k, c in ((("proxy", 0.0), V.ORANGE), (("motor", 0.0), V.BLUE)):
        r = next(r for r in runs if r["vBus"] == 12.2 and (r["method"], r["dither"]) == k)
        tr = np.array(r["trace"])
        ax.plot(tr[:, 0], tr[:, 1], color=c, lw=2, label=f"{labels[k[0]]}: true force")
        ax.plot(tr[:, 0], tr[:, 2], color=c, lw=1.2, ls="--", label=f"{labels[k[0]]}: its estimate")
    ax.axhline(2.0, color=V.MUTED, lw=1, ls=":")
    ax.set_xlabel("time after touch (s)")
    ax.set_ylabel("contact force (N)")
    ax.set_title("b · Seed 0 traces, 12.2 V")
    ax.legend(loc="lower right", fontsize=8)
    fig.suptitle("Holding 2 N on a 300 N/m plate with the motor-model SO-101 (MuJoCo, 50 Hz, d = 1, g = 0.5)",
                 x=0.02, ha="left", fontsize=12.5, weight="bold")
    V.caption(fig, "Simulation only. Truth = motor and friction identified from NAD; the estimators use parameters "
                   "re-identified from simulated free-space sweeps. The proxy is c·Load + b fitted on the real data.")
    fig.tight_layout()
    V.save(fig, HERE / "result_motor_press.png")


def phase_margin():
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    gs = np.linspace(0.01, 2.0, 400)
    for d, c in ((0, V.AQUA), (1, V.BLUE), (2, V.ORANGE)):
        pm = [A.phase_margin_deg(g, d) for g in gs]
        ax.plot(gs, pm, color=c, lw=2)
        ax.text(A.g_max(d) * 0.97, 4, f"d = {d}", color=V.TEXT, fontsize=9.5, ha="right")
    ax.axhline(45, color=V.MUTED, lw=1, ls=":")
    ax.axhline(0, color=V.TEXT_2, lw=1)
    ax.plot([0.5], [A.phase_margin_deg(0.5, 1)], "o", color=V.BLUE, ms=8, zorder=3)
    ax.annotate("g = 0.5, d = 1: PM 46.6°", (0.5, A.phase_margin_deg(0.5, 1)), (0.62, 24), fontsize=9,
                arrowprops=dict(arrowstyle="-", color=V.TEXT_2, lw=1))
    ax.set_ylim(-5, 92)
    ax.set_xlabel("loop gain $g = k_{eff}\\,\\Delta t / D_a$")
    ax.set_ylabel("phase margin (deg)")
    ax.set_title("Admittance loop $L(z) = g\\,z^{-d}/(z-1)$: PM = 90° − (d + ½)·θc", loc="left")
    V.caption(fig, "θc = 2 arcsin(g/2). PM reaches 0 exactly at the root-locus limit 2 sin(π/(2(2d+1))).")
    fig.tight_layout()
    V.save(fig, HERE / "result_phase_margin.png")


if __name__ == "__main__":
    motor_identification()
    press_comparison()
    phase_margin()
    print("figures written to", HERE)
