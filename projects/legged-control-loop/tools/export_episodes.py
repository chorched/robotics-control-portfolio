"""Random starts and pushes for the test episodes, as rows of 16 float64: joint offsets (12), velocity offset (2), side, push time.

python tools/export_episodes.py OUT.bin SEED N
"""
import sys

import numpy as np


def draw(seed, n):
    r = np.random.default_rng(seed)
    dq, dv = r.uniform(-0.05, 0.05, (n, 12)), r.uniform(-0.1, 0.1, (n, 2))
    side = r.choice([-1.0, 1.0], n)
    t_push = np.round(r.uniform(4, 6, n) / 0.02) * 0.02
    return np.column_stack([dq, dv, side, t_push])


if __name__ == "__main__":
    draw(int(sys.argv[2]), int(sys.argv[3])).astype("<f8").tofile(sys.argv[1])
