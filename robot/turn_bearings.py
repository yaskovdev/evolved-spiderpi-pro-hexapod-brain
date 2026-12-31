"""Exp363. Compare bearings at each complete 5 Hz cut, not just at the end of a turn.

    python -m robot.turn_bearings runs/exp307 runs/exp363
"""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import wasserstein_distance

from robot import echo_clock, return_body, settle_trial, turn_inputs
from robot.mat_replay import write
from spider import step_guard, world2d

FIRST = 3630000
HALF = 8.


def predictions(seed, turn, ticks):
    room = return_body.Room(dict(dx=3., dy=0., heading=0.), seed, "clear", "ordinary")
    robot = return_body.Body(room, 5)
    if return_body.HZ != echo_clock.HZ:
        raise ValueError("different gait clocks")
    readings = []
    for k in range(ticks[-1]):
        if k % echo_clock.EVERY == 0:
            robot.echo()  # Like return_walk.drive, refresh the sensor state before the next command.
        readings.append(robot.walk((turn, 0., 0.)))
    if robot.touch.any() or robot.belly.any():
        raise ValueError("contact on clear floor")
    yaw = np.unwrap([settle_trial.heading(q) for q in robot.frames], period=360.)
    t = ticks / return_body.HZ
    rate = np.degrees(turn * step_guard.TURN)
    lag = rate + np.degrees(abs(turn) * world2d.REAL_TURN_SKEW)
    return dict(still=np.zeros_like(t), rate=t * rate, lag=np.maximum(0., t - world2d.REAL_LAG) * lag,
                body=yaw[ticks] - yaw[0], sensor=np.degrees(np.cumsum(readings)[ticks - 1]))


def score(ticks, reference, estimate, *, shifted=False):
    error = abs(estimate - reference)
    good = np.isfinite(reference)
    if not good.any() or not np.isfinite(estimate).all():
        raise ValueError("no reference or incomplete prediction")
    # Do not span a missing fix. A shifted camera series has no measured zero at its shifted origin.
    delta = np.diff(reference, prepend=np.nan if shifted else 0.)
    valid = np.isfinite(delta)
    steps = np.diff(estimate, prepend=0.)
    w1 = wasserstein_distance(delta[valid], steps[valid]) if valid.any() else np.nan
    missed = ticks[error > HALF]
    one = error[ticks == echo_clock.HZ]
    return dict(n=good.sum(), mae=error[good].mean(), within=(error[good] <= HALF).mean(),
                one=one[0] if len(one) else np.nan, final=error[-1], largest=error[good].max(),
                first=missed[0] / echo_clock.HZ if len(missed) else None, increments=valid.sum(), w1=w1)


def summary(rows):
    cells = defaultdict(list)
    for r in rows:
        cells[r["group"], r["reference"], r["model"]].append(r)
    for (group, ref, name), batch in cells.items():
        values = {}
        for k in ("mae", "within", "one", "final", "w1"):
            v = [r[k] for r in batch if np.isfinite(r[k])]
            values[k] = np.mean(v) if v else np.nan
            values[k + "_turns"] = len(v)
        misses = [r["first"] for r in batch if r["first"] is not None]
        yield dict(group=group, reference=ref, model=name, turns=len(batch), cuts=sum(r["n"] for r in batch),
                   **values, largest=max(r["largest"] for r in batch), missed=len(misses),
                   earliest=min(misses, default=None))


def measure(source, out):
    scale = list(turn_inputs.scale(out / "scale.npz"))
    ranges = list(turn_inputs.ranges(source))
    turns, cuts = [], []
    for group, bank, first in (("scale", scale, FIRST), ("range", ranges, FIRST + len(scale))):
        for seed, (name, command, k, refs) in enumerate(bank, first):
            key = dict(group=group, turn=name, seed=seed, command=command)
            models = predictions(seed, command, k)
            series = {**refs, **models}
            cuts.extend(dict(**key, tick=tick, **{a: data[i] for a, data in series.items()})
                        for i, tick in enumerate(k))
            for label, real in refs.items():
                if label.endswith("_dt"):
                    continue
                compare = models if label == "gyro" else dict(**models, gyro=refs["gyro"])
                for model, estimate in compare.items():
                    result = score(k, real, estimate, shifted=label in ("early", "late"))
                    turns.append(dict(**key, reference=label, model=model, **result))
            turns.append(dict(**key, reference="body", model="sensor", **score(k, models["body"], models["sensor"])))
    table = list(summary(turns))
    columns = dict.fromkeys(c for r in cuts for c in r)
    write(out / "cuts.tsv", [{col: r.get(col) for col in columns} for r in cuts])
    write(out / "turns.tsv", turns)
    write(out / "summary.tsv", table)
    for r in table:
        if r["reference"] in ("gyro", "body"):
            print(r["group"], r["reference"], r["model"], *(round(r[k], 3) for k in ("mae", "within", "largest")))
    for label in ("phone", "early", "late"):
        error = np.abs([r[label] - r["gyro"] for r in cuts if r["group"] == "scale" and np.isfinite(r[label])])
        print(label, len(error), "gyro median and p90", np.percentile(error, [50, 90]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    measure(args.source, args.out)
