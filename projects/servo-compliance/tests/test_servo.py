import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from servo_compliance import admittance as A  # noqa: E402
from servo_compliance import sts3215  # noqa: E402
from servo_compliance.threshold_transfer import analyse, auroc  # noqa: E402


@pytest.mark.parametrize("d", [0, 1, 2, 3])
def test_closed_form_boundary_matches_roots(d):
    gm = A.g_max(d)
    assert A.spectral_radius(gm * 0.99, d) < 1 < A.spectral_radius(gm * 1.01, d)


def test_known_limits():
    assert A.g_max(0) == pytest.approx(2.0)
    assert A.g_max(1) == pytest.approx(1.0)
    assert A.g_max(2) == pytest.approx((5**0.5 - 1) / 2)


def test_press_stable_below_and_limit_cycles_above():
    calm = A.simulate_press(0.5, 1)["f"][-150:]
    wild = A.simulate_press(1.2, 1)["f"][-150:]
    assert abs(calm.mean() - 2.0) <= 0.1 + 1e-9 and calm.std() < 0.01
    assert wild.std() > 0.5


def test_current_is_sign_magnitude():
    raw = np.array([0x0000 | 10, 0x8000 | 10])
    assert np.allclose(sts3215.decode_current(raw), [0.065, -0.065])
    assert sts3215.unsigned_misread_current(raw)[1] > 200  # the unsigned read: > 200 A


def test_load_direction_bit():
    assert np.allclose(sts3215.decode_load([500, 0x400 | 500]), [0.5, -0.5])


def test_auroc():
    assert auroc(np.array([2.0, 3.0]), np.array([1.0])) == 1.0
    assert auroc(np.array([1.0]), np.array([1.0])) == 0.5


def test_threshold_transfer_reproduces_registered_gate():
    res = analyse(json.loads((ROOT / "results" / "load_scores.json").read_text()))
    assert res["gate"]["passing"] == 2 and res["gate"]["result"] == "FAIL"
    omx = res["directions"][0]
    assert omx["b4"]["recal"]["R2_k2"] == pytest.approx(0.938, abs=1e-3)


# ---------------------------------------------------------------- motor model and digital-control view
from servo_compliance import motor as Mo  # noqa: E402
from servo_compliance.motor_id import last_motion_sign  # noqa: E402


@pytest.mark.parametrize("d", [0, 1, 2])
def test_phase_margin_vanishes_at_root_locus_limit(d):
    assert A.phase_margin_deg(A.g_max(d), d) == pytest.approx(0.0, abs=1e-9)
    assert A.phase_margin_deg(0.9 * A.g_max(d), d) > 0


def test_practical_gain_means_45_degrees():
    assert A.phase_margin_deg(0.5, 1) == pytest.approx(46.6, abs=0.1)
    assert A.max_gain_for_phase_margin(45.0, 1) == pytest.approx(0.518, abs=1e-3)


def test_servo_law_matches_public_data():
    # NAD: |e| <= 1 step -> 0, then 20, 24, 28 ... counts
    assert np.allclose(Mo.compute_servo_duty([0, 1, -1, 2, 3, -4]), [0, 0, 0, 20, 24, -28])


def test_identification_recovers_synthetic_motor():
    rng = np.random.default_rng(0)
    n = 4000
    true = Mo.MotorParams(a=0.4, b_e=0.4 * 1.85, tau_c=0.3, tau_s=0.3, w_s=1e-3, b_v=0.05, r_ohm=4.4, k_e=1.85)
    w = rng.uniform(-1.5, 1.5, n)
    v = rng.uniform(11.5, 12.5, n)
    u = rng.uniform(-0.6, 0.6, n)
    i_m = (u * v - true.k_e * w) / true.r_ohm
    motoring = np.sign(i_m) == np.sign(u)  # the current register has no sign: fit assumes motoring
    u, v, w, i_m = u[motoring], v[motoring], w[motoring], i_m[motoring]
    tau_load = true.a * true.r_ohm * i_m - true.tau_c * np.sign(w) - true.b_v * w
    elec = Mo.fit_electrical(u, v, w, np.abs(u) * np.abs(i_m))
    assert elec["r_ohm"] == pytest.approx(4.4, rel=1e-6) and elec["k_e"] == pytest.approx(1.85, rel=1e-6)
    mech = Mo.fit_mechanical(i_m, w, tau_load, 0.3)
    p = Mo.assemble_params(elec, mech, 0.3, 1e-3)
    assert p.a == pytest.approx(0.4, rel=1e-6) and p.b_e == pytest.approx(0.74, rel=1e-6)
    assert p.tau_c == pytest.approx(0.3, rel=1e-6) and p.b_v == pytest.approx(0.05, rel=1e-6)


def test_friction_estimate_is_zero_at_rest_and_coulomb_when_sliding():
    p = Mo.MotorParams(a=0.4, b_e=0.7, tau_c=0.3, tau_s=0.5, w_s=0.05, b_v=0.0)
    f = Mo.compute_friction_estimate(np.array([0.0, 0.01, 1.0, -1.0]), p, w_guard=0.02)
    assert f[0] == 0 and f[1] == 0
    assert f[2] == pytest.approx(0.3, abs=1e-6) and f[3] == pytest.approx(-0.3, abs=1e-6)


def test_last_motion_sign_remembers_direction():
    assert last_motion_sign(np.array([0.0, 0.5, 0.0, 0.0, -0.5, 0.0])).tolist() == [0, 1, 1, 1, -1, -1]
