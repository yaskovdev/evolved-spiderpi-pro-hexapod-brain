#!/usr/bin/env python3
"""
The gyro's turn scale from a scale session (robot/overhead_parts.sh with turns only, e.g. L1,R1,L0.5,R0.5): for each
part, the camera's turn (the tag's heading standing after less standing before, robot/overhead_track.py, whole laps
taken from the summed yaw) against the gyro's summed yaw (overhead.log). Fits, over all parts,

    (summed - camera) / seconds = scale x rate + bias + drift x minutes

(rate = camera / seconds, signed; bias: the yaw rate's bias left after the robot's standing one, drift: how it wanders
as the robot warms, minutes from the first part's middle). A second fit adds odd x sign (a bias in the turn's sign):
turning at two rates is what parts it from the scale.

    python robot/scale_fit.py DIR [OUT.png]
"""
import os
import re
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RATE = 25  # the walk's control periods a second (gyro_session's parts)
STILL = 1.0  # seconds at each end of a film taken as standing


def track(folder, n):
    out = f"{folder}/track-{n}.csv"
    if not os.path.exists(out):
        start = open(f"{folder}/part-{n}.start").read().strip()
        subprocess.run([sys.executable, f"{HERE}/overhead_track.py", f"{folder}/part-{n}.mov", start, out], check=True)
    a = np.genfromtxt(out, delimiter=",", names=True)
    return a[a["found"] == 1]


def ends(a):
    """The tag's heading standing at the film's start and end (degrees, wrapped to the start's)."""
    first = a["heading"][a["t"] < a["t"][0] + STILL]
    last = a["heading"][a["t"] > a["t"][-1] - STILL]
    return np.median(first), np.median(last)


def parts(folder):
    log = open(f"{folder}/overhead.log").read()
    summed = [(m[0], float(m[1])) for m in re.findall(r"C (\d+[LR][\d.]+): summed (-?[\d.]+) deg", log)]
    z = np.load(f"{folder}/overhead.npz", allow_pickle=True)
    rows = []
    for name, s in summed:
        a = track(folder, int(re.match(r"\d+", name)[0]))
        if len(a) < 2:
            print(f"{name}: the tag is not seen")
            continue
        h0, h1 = ends(a)
        d = h1 - h0
        camera = d + 360.0 * round((s - d) / 360.0)
        rows.append((name, s, camera, len(z[name]) / RATE, z[name][:, 0].mean(), len(a)))
    return rows


def fit(rows, odd=False):
    """(scale, bias, drift[, odd]), their standard errors, each part's rate, minute and error (deg/s)."""
    s, camera, seconds, mid = (np.array([r[k] for r in rows]) for k in (1, 2, 3, 4))
    rate, minutes, y = camera / seconds, (mid - mid[0]) / 60, (s - camera) / seconds
    x = np.column_stack([rate, np.ones_like(rate), minutes] + ([np.sign(rate)] if odd else []))
    coef, *_ = np.linalg.lstsq(x, y, rcond=None)
    residual = y - x @ coef
    dof = max(len(y) - x.shape[1], 1)
    cov = np.linalg.inv(x.T @ x) * (residual @ residual) / dof
    return coef, np.sqrt(np.diag(cov)), rate, minutes, y


def main():
    folder = sys.argv[1]
    rows = parts(folder)
    for name, s, camera, seconds, _, seen in rows:
        print(f"{name:>6}: summed {s:8.1f}, camera {camera:8.1f}, {seconds:5.1f} s, rate {camera / seconds:6.1f} deg/s, "
              f"error {s - camera:5.1f} deg ({100 * (s - camera) / camera:+.2f} %), tag seen {seen}")
    coef, se, rate, minutes, y = fit(rows)
    print(f"scale {100 * coef[0]:+.3f} % ± {100 * se[0]:.3f}, bias {coef[1]:+.3f} ± {se[1]:.3f} deg/s, "
          f"drift {coef[2]:+.4f} ± {se[2]:.4f} deg/s a minute")
    c4, s4, *_ = fit(rows, odd=True)
    print(f"with odd: scale {100 * c4[0]:+.3f} % ± {100 * s4[0]:.3f}, odd {c4[3]:+.3f} ± {s4[3]:.3f} deg/s")
    if len(sys.argv) > 2:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
        colours = ["tab:blue" if r > 0 else "tab:red" for r in rate]
        left.scatter(rate, y - coef[1] - coef[2] * minutes, c=colours)
        grid = np.linspace(rate.min(), rate.max(), 100)
        left.plot(grid, coef[0] * grid, "k-", lw=1, label=f"scale {100 * coef[0]:+.2f} ± {100 * se[0]:.2f} %")
        left.set_xlabel("true turn rate (deg/s, left +)")
        left.set_ylabel("gyro error less the bias (deg/s)")
        left.legend()
        right.scatter(minutes, y - coef[0] * rate, c=colours)
        right.plot(minutes, coef[1] + coef[2] * minutes, "k-", lw=1,
                   label=f"bias {coef[1]:+.2f}, drift {coef[2]:+.3f} deg/s a minute")
        right.set_xlabel("minutes from the first part")
        right.set_ylabel("gyro error less the scale (deg/s)")
        right.legend()
        for ax in (left, right):
            ax.axhline(0, color="grey", lw=0.5)
        fig.tight_layout()
        fig.savefig(sys.argv[2], dpi=120)


if __name__ == "__main__":
    main()
