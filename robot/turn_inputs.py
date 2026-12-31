"""Exp363. Retain relative clocks and angles, not pictures, positions or the recording dates.

    python -m robot.turn_inputs runs/scale1 runs/exp363/scale.npz
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

from robot import echo_clock, guard_report

PARTS = ("0L1", "1R1", "2L0.5", "3R0.5", "4L1", "5R1", "6L0.5", "7R0.5")
TICKS = 5 * echo_clock.HZ


def extract(folder, target):
    sums = re.findall(r"C (\d+[LR][\d.]+): summed (-?[\d.]+) deg", (folder / "overhead.log").read_text())
    if tuple(r[0] for r in sums) != PARTS:
        raise ValueError("unexpected scale script")
    data = {}
    with np.load(folder / "overhead.npz") as z:
        result = json.loads(str(z["result"]))
        data["bias"] = result["bias"][2]
        data["laps"] = result["laps"]
        still = z["still"]
        np.testing.assert_allclose(data["bias"], still[still[:, 0] < still[0, 0] + 60, 6].mean(),
                                   rtol=0., atol=1e-12)
        for i, (name, logged) in enumerate(sums):
            samples = z[name][:, [0, 6]]
            track = np.loadtxt(folder / f"track-{i}.csv", delimiter=",", skiprows=1, ndmin=2)
            track = track[track[:, 1] == 1][:, [0, 4]]
            track[:, 0] -= samples[0, 0]
            samples[:, 0] -= samples[0, 0]
            data[name] = samples
            data[name + "_phone"] = track[(track[:, 0] >= -.6) & (track[:, 0] <= 5.2)]
            data[name + "_sum"] = float(logged)
            data[name + "_exact"] = result[name + "_summed_deg"]
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, **data)


def ticks(n):
    return np.arange(echo_clock.EVERY, min(n, TICKS) + 1, echo_clock.EVERY)


def phone(track, times, shift):
    t, angle = track.T
    if not np.isfinite(track).all() or not np.all(np.diff(t) > 0.):
        raise ValueError("unordered camera fixes")
    before = angle[(t >= -.5) & (t <= -.1)]
    if not len(before):
        raise ValueError("no standing reference")
    delta = t[None, :] - (times[:, None] + shift)
    j = np.abs(delta).argmin(axis=1)
    dt = delta[np.arange(len(j)), j]
    change = angle[j] - np.median(before)
    return np.where(np.abs(dt) <= .060, change, np.nan), dt


def scale(path):
    with np.load(path) as z:
        for name in PARTS:
            t, rate = z[name].T
            rate = rate - z["bias"]
            if (len(t) <= TICKS or t[0] or not np.all(np.diff(t) > 0.) or not np.isfinite(rate).all()
                    or np.max(np.diff(t[:TICKS + 1])) > .06):
                raise ValueError("invalid gyro clock")
            elapsed = np.r_[0., np.cumsum(rate[1:] * np.diff(t))]
            if (abs(elapsed[-1] - z[name + "_exact"]) > 1e-8
                    or abs(elapsed[-1] - z[name + "_sum"]) > .06):
                raise ValueError("different five-lap sum")
            sign = 1 if name[1] == "L" else -1
            command = sign * float(name[2:])
            # gyro_session.turns chooses the command before integrating this tick's gyro.
            before = np.r_[0., elapsed[:TICKS - 1]]
            if not np.all(360. * z["laps"] - sign * before >= 30. * abs(command)):
                raise ValueError("turn already slowing")
            k = ticks(len(t))
            refs = dict(gyro=np.cumsum(rate)[k - 1] / (echo_clock.HZ * echo_clock.SCALE),
                        elapsed=elapsed[k] / echo_clock.SCALE)
            for label, shift in (("phone", 0.), ("early", -.1), ("late", .1)):
                refs[label], refs[label + "_dt"] = phone(z[name + "_phone"], k / echo_clock.HZ, shift)
            yield name, command, k, refs


def ranges(source):
    rows = guard_report.read(source / "ticks.tsv")
    if len(rows) != 261 or len(echo_clock.TURNS) != 8:
        raise ValueError("incomplete turn bank")
    for path in echo_clock.TURNS:
        with np.load(path) as z:
            log = json.loads(str(z["meta"]))["log"]
        table, yaw, command = echo_clock.samples(log)
        old = [r for r in rows if r["turn"] == path.stem]
        np.testing.assert_array_equal(table["tick"], [int(r["tick"]) for r in old])
        np.testing.assert_array_equal(table["angle"], [float(r["angle"]) for r in old])
        k = ticks(len(log))
        delta = k / (echo_clock.HZ * echo_clock.SCALE)
        yield path.stem, command, k, dict(gyro=yaw[k], plus=yaw[k] - delta, minus=yaw[k] + delta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    extract(args.folder, args.target)
    for name, command, k, refs in scale(args.target):
        print(name, command, len(k), np.isfinite(refs["phone"]).sum(), "tag matches")
