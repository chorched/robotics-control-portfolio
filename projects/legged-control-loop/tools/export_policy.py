"""Turn a network stored as npz (n, w0, b0, w1, b1, ...) into the YAML file and weight file read by the C++ loop.

python tools/export_policy.py NET.npz OUT_DIR NAME [--gait-clock STAND PERIOD]

Also writes NAME.fixture.bin with random observations and the expected outputs, for the test that compares both languages.
The defaults describe the flat-ground ANYmal C policies of this project (Isaac Lab joint order, PD 81.1 / 4.46).
"""
import argparse
from pathlib import Path

import numpy as np

TERMS = ["base_lin_vel", "base_ang_vel", "projected_gravity", "command", "joint_pos", "joint_vel", "last_action"]
DEFAULT_Q = [0, .4, -.8, 0, .4, -.8, 0, -.4, .8, 0, -.4, .8]  # LF, RF, LH, RH x HAA, HFE, KFE
# Isaac Lab groups by joint type, with the legs in the order LF, LH, RF, RH
JOINT_ORDER = [3 * leg + j for j in range(3) for leg in (0, 2, 1, 3)]


def forward(layers, x):
    for i, (w, b) in enumerate(layers):
        x = w @ x + b
        if i < len(layers) - 1:
            x = np.where(x > 0, x, np.expm1(np.minimum(x, 0)))
    return x


def write(layers, out, name, gait_clock=None, n_test=1000):
    """Side effect: writes three files into out."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    sizes = [layers[0][0].shape[1]] + [len(b) for _, b in layers]
    np.concatenate([np.concatenate([w.ravel(), b]) for w, b in layers]).astype("<f8").tofile(out / f"{name}.weights.bin")
    lines = [f"weights: {name}.weights.bin", f"layers: {sizes}", "period: 0.02  # [s]", f"default_q: {DEFAULT_Q}  # [rad]",
             f"kp: {[81.1] * 12}  # [N m/rad]", f"kd: {[4.46] * 12}  # [N m s/rad]", "action_scale: 0.5",
             f"joint_order: {JOINT_ORDER}", f"observation: [{', '.join(TERMS + (['gait_clock'] if gait_clock else []))}]"]
    if gait_clock:
        lines.append(f"gait_clock: {{stand: {gait_clock[0]}, period: {gait_clock[1]}}}  # [s]")
    (out / f"{name}.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    x = np.random.default_rng(0).normal(0, 1, (n_test, sizes[0]))
    y = np.array([forward(layers, v) for v in x])
    np.hstack([x, y]).astype("<f8").tofile(out / f"{name}.fixture.bin")


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("npz")
    a.add_argument("out")
    a.add_argument("name")
    a.add_argument("--gait-clock", nargs=2, type=float, metavar=("STAND", "PERIOD"))
    a = a.parse_args()
    z = np.load(a.npz)
    write([(z[f"w{i}"], z[f"b{i}"]) for i in range(int(z["n"]))], a.out, a.name, a.gait_clock)
