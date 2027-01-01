"""Exp370. Extract staggered pulse readings locally and fit on repositioning walks only."""
import argparse
import json
from pathlib import Path

import numpy as np

from robot import joint_travel as travel, motion_inputs, motion_replay
from robot.mat_replay import write


def extract(directory, inputs, out):
    paths = sorted(directory.glob("reset*"))
    if len(paths) != 14 or {f.stem for f in inputs.glob("reset*.npz")} != {p.name for p in paths}:
        raise ValueError("different reset recordings")
    readings = {}
    for folder in paths:
        body = json.loads((folder / "body/body-walk-1.json").read_text())
        inputs309 = motion_inputs.inputs(body, None)
        with np.load(inputs / f"{folder.name}.npz") as old:
            for key in ("command", "demand", "yaw_rate"):
                np.testing.assert_array_equal(inputs309[key], old[key])
        readings[folder.name] = np.array([r[1] for r in body["log"]], dtype=np.int16)
        travel.alternated(readings[folder.name])
    np.savez_compressed(out / "resets.npz", **readings)


def equations(values, windows):
    prior, terms = travel.design(*travel.arrays(values))
    yield from residuals(prior, terms, windows)


def residuals(prior, terms, windows):
    for start, a, b, fixes in windows:
        axes = travel.rotation(-np.radians(prior[a, 2]))
        actual = motion_replay.local(fixes[:, 1:])[-1, :2]
        base = axes @ (prior[b, :2] - prior[a, :2])
        x = {k: axes @ t[a:b].sum(axis=0) for k, t in terms.items()}
        row = dict(start=start, a=a, b=b, first=fixes[0, 0], last=fixes[-1, 0],
                   x=actual[0], y=actual[1], base_x=base[0], base_y=base[1])
        yield row, x, actual - base


def solve(matrices, names):
    y = np.concatenate([error / scale for _, error, scale in matrices])
    weights = {}
    for name in names:
        x = np.vstack([terms[name] / scale for terms, _, scale in matrices])
        ridge = .05 * np.eye(x.shape[1])
        weights[name] = np.linalg.lstsq(np.vstack((x, ridge)), np.r_[y, np.zeros(len(ridge))], rcond=None)[0]
    return weights


def fit(inputs, out):
    rows, counts, matrices = [], [], []
    with np.load(out / "resets.npz") as reads:
        if len(reads.files) != 14 or set(reads.files) != {f.stem for f in inputs.glob("reset*.npz")}:
            raise ValueError("expected only the 14 reset histories")
        for name in sorted(reads.files):
            with np.load(inputs / f"{name}.npz") as old:
                values = dict(old, read=reads[name])
            n = len(values["command"])
            windows = list(travel.intervals(values["track"], n))
            counts.append(dict(walk=name, ticks=n, fixes=len(values["track"]), intervals=len(windows)))
            for r, terms, y in equations(values, windows):
                rows.append(dict(walk=name, **r))
                matrices.append((terms, y, np.sqrt(len(windows))))
    weights = solve(matrices, travel.FITS)
    for name in weights:
        print(name, weights[name].reshape(2, -1))
    print(len(rows), "intervals in", sum(r["intervals"] > 0 for r in counts), "reset walks")
    write(out / "coverage.tsv", counts)
    write(out / "training.tsv", rows)
    with (out / "weights.npz").open("xb") as f:
        np.savez(f, **weights)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, help="exp309/inputs")
    parser.add_argument("out", type=Path)
    parser.add_argument("--extract", type=Path, help="private exp297 folder with reset captures")
    args = parser.parse_args()
    if (args.out / "weights.npz").exists():
        parser.error("keep the frozen fit, use a different output directory")
    args.out.mkdir(exist_ok=True, parents=True)
    if args.extract:
        extract(args.extract, args.inputs, args.out)
    fit(args.inputs, args.out)
