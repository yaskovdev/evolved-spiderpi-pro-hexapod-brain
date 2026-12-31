"""Exp388. Predict travel after the scan on saved commands, without closing the loop."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

from robot import leg_trial, mirror_trial, stance_trial, stride_model

ESTIMATES = ("old", *stride_model.FITS)


def integrate(actions, signal, begin, weights):
    """Apply the translation lag at the two 100 ms substeps of every sounder interval."""
    from robot import echo_clock, return_walk
    from spider import world2d

    cut = echo_clock.EVERY
    hz = echo_clock.HZ
    n = len(signal) - 1
    if begin % cut or cut / hz != 2 * world2d.DT or not cut * n <= len(actions) < cut * (n + 1):
        raise ValueError("unexpected gait or sounder clock")
    cmd = actions[:cut * n:cut, :3]
    if not np.array_equal(np.repeat(cmd, cut, axis=0), actions[:cut * n, :3]):
        raise ValueError("command changed between soundings")
    u, v = cmd[:, 1:].T
    ahead, back, side = return_walk.SPEEDS
    target = np.column_stack((u * np.where(u > 0., ahead, back), side * v))
    if weights is not None:
        i = begin // cut
        target[i:] = stride_model.inputs(cmd[i:]) @ weights
    rate = world2d.DT / world2d.LAG
    speed = lfilter([rate], [1., rate - 1.], np.repeat(target, 2, axis=0), axis=0)
    yaw = signal[:, 2]
    mid = yaw[:-1, None] + np.diff(yaw)[:, None] * [.25, .75]
    step = (speed[:, 0] + 1j * speed[:, 1]) * np.exp(1j * mid.ravel()) * world2d.DT
    return np.r_[0j, np.cumsum(step)[1::2]]


def samples(row, trace, begin):
    from robot import region_report, return_body

    touched = np.flatnonzero(trace["touch"])
    limit = touched[0] if len(touched) else np.inf
    if row["disc_tick"]:
        limit = min(limit, int(row["disc_tick"]))
    ticks = np.arange(begin + return_body.HZ, len(trace["action"]) + 1, return_body.HZ)
    return ticks[ticks * region_report.STEPS < limit]


def measure(row, trace, models):
    from robot import echo_clock, settle_trial

    q, actions, signal = (trace[k] for k in ("q", "action", "signal"))
    begin = np.flatnonzero(actions[:, 3])[-1] + 1 if row["bend"] else len(actions)
    ticks = samples(row, trace, begin)
    times = ticks // echo_clock.EVERY
    start = begin // echo_clock.EVERY
    actual = (q[ticks, 0] - q[begin, 0]) + 1j * (q[ticks, 1] - q[begin, 1])
    facing = np.radians(settle_trial.heading(q[begin]))
    true_delta = actual * np.exp(-1j * facing)
    record = dict(condition=row["condition"], layout=row["layout"], seed=row["seed"], gait=row["arm"],
                  departure=begin if row["bend"] else None, seconds=len(times))
    for name in ESTIMATES:
        path = integrate(actions, signal, begin, models.get(name))
        if name == "old":
            np.testing.assert_allclose(path, signal[:, 0] + 1j * signal[:, 1], atol=1e-12, rtol=0.)
        delta = (path[times] - path[start]) * np.exp(-1j * signal[start, 2])
        record[name] = np.mean(abs(delta - true_delta) ** 2) if len(times) else None
    return record


def check(job):
    directory, calibration, pilot, key, rows = job
    leg_trial.controller(directory)
    models = stride_model.load(calibration)
    records = []
    for arm, row in rows.items():
        folder = stance_trial.reference(directory, pilot) if arm == "spinhold" else previous(directory, pilot)
        with np.load(folder / mirror_trial.filename(key)) as z:
            trace = {k: z[f"{arm}_{k}"] for k in ("q", "action", "signal", "touch")}
        records.append(measure(row, trace, models[arm]))
    return records


def previous(directory, pilot):
    return directory.parent / ("exp387-pilot" if pilot else "exp387")


def main(directory, out, workers, pilot):
    leg_trial.controller(directory)
    from robot.mat_replay import write

    calibration = directory.parent / "exp387-bench/bench.tsv"
    models = stride_model.load(calibration)
    original, narrow = stance_trial.index(directory, previous(directory, pilot), pilot)
    out.mkdir(exist_ok=False, parents=True)
    jobs = [(directory, calibration, pilot, k, dict(spinhold=g["spinhold"], in20=narrow[k]["in20"]))
            for k, g in original.items()]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        records = [r for batch in pool.map(check, jobs) for r in batch]
    write(out / "travel.tsv", records)
    np.savez(out / "fits.npz", **{f"{g}_{k}": v for g, group in models.items() for k, v in group.items()})
    for arm in models:
        selected = [r for r in records if r["gait"] == arm and r["seconds"]]
        print(arm, len(selected), "of", len(original), "walks with pre-contact seconds", sum(r["seconds"] for r in selected))
        for name in ESTIMATES:
            print(name, "RMS mm", 1000 * np.sqrt(np.mean([r[name] for r in selected])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    main(args.directory, args.out, args.workers, args.pilot)
