"""Exp439. Estimate travel on old approaches, holding out both walks from each start."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from robot import acceleration_travel as travel, blind_reference, guard_report, joint_fit, joint_report
from robot import joint_travel, motion_inputs, motion_replay, paired_report
from robot.mat_replay import write


def extract(root, path):
    """Keep only relative, horizontal accelerometer readings from the private reset recordings."""
    samples = {}
    with np.load(root / "exp370/resets.npz") as reads:
        for name in reads.files:
            body = json.loads((root / "exp297" / name / "body/body-walk-1.json").read_text())
            measured = motion_inputs.inputs(body, None)
            with np.load(root / "exp309/inputs" / f"{name}.npz") as old:
                for key in ("command", "demand", "yaw_rate"):
                    np.testing.assert_array_equal(measured[key], old[key])
            np.testing.assert_array_equal([r[1] for r in body["log"]], reads[name])
            samples[name] = travel.horizontal(body["log"])
    with path.open("xb") as f:
        np.savez_compressed(f, **samples)


def load(root, samples):
    approaches, resets, equations = {}, {}, {}
    with np.load(samples) as acceleration, np.load(root / "exp370/resets.npz") as reads:
        if set(acceleration.files) != set(reads.files):
            raise ValueError("mismatched reset histories")
        for group, walk, _, _, values in motion_replay.recordings(root / "exp297", root / "exp309"):
            if group == "approach":
                body, log = paired_report.decisions(root / "exp297" / walk)
                values["read"] = np.array([r[1] for r in body["log"]])
                imu = travel.horizontal(body["log"])
            else:
                values["read"], imu = reads[walk], acceleration[walk]
                resets[walk] = len(imu)
            inputs = (*joint_travel.arrays(values), imu)
            if group == "approach":
                approaches[walk] = inputs, values["track"], body, log
            windows = joint_travel.intervals(values["track"], len(imu))
            equations[walk] = list(joint_fit.residuals(*travel.design(*inputs), windows))
    if sum(resets.values()) != 2817 or sum(len(r[0][0]) for r in approaches.values()) != 3188:
        raise ValueError("unexpected recording length")
    return approaches, resets, equations


def check_prefix(inputs, weights, paths):
    n = len(inputs[0])
    for tick in (1, 24, 25, 26, n // 2, n - 1):
        short = travel.predict(*(x[:tick] for x in inputs), weights)
        for k in travel.METHODS:
            np.testing.assert_allclose(short[k], paths[k][:tick + 1], rtol=0., atol=1e-13)
    if paths["still"].any():
        raise ValueError("moving standing control")


def reference(root, name, rows, keys, fields):
    def key(r):
        return tuple(str(r[k]) for k in keys)

    old = {key(r): r for r in guard_report.read(root / "exp370" / f"{name}.tsv")}
    for row in rows:
        if row.get("method") not in travel.EXTRA:
            ref = old.pop(key(row))
            np.testing.assert_allclose([row[k] for k in fields], [float(ref[k]) for k in fields],
                                       atol=1e-10, rtol=0., err_msg=str(key(row)))
    if old:
        raise ValueError(f"unmatched exp370 {name} rows")


def summaries(walks):
    keys = ("duration", "shift", "height", "common")
    groups = defaultdict(list)
    for r in walks:
        groups[tuple(r[k] for k in keys)].append(r)
    for key, group in groups.items():
        yield dict(zip(keys, key), walks=len(group), n=sum(r["n"] for r in group),
                   better=sum(r["along"] < r["pace"] for r in group),
                   **{k: np.mean([r[k] for r in group]) for k in travel.METHODS})


def goals(rows):
    for height in blind_reference.HEIGHTS:
        group = [r for r in rows if r["height"] == height]
        pace = {r["walk"]: r["cm"] for r in group if r["method"] == "pace"}
        for method in (*travel.METHODS, "last", "client"):
            part = [r for r in group if r["method"] == method]
            if len(part) != 8 or len(pace) != 8 or {r["walk"] for r in part} != pace.keys():
                raise ValueError("unbalanced blind decisions")
            yield dict(height=height, method=method, n=len(part), median_cm=np.median([r["cm"] for r in part]),
                       better=sum(r["cm"] < pace[r["walk"]] for r in part), true=sum(r["actual_cm"] >= 0 for r in part),
                       tp=sum(r["tp"] for r in part), fp=sum(r["fp"] for r in part))


def report(root, out, samples):
    approaches, resets, equations = load(root, samples)
    selected = [r for r in guard_report.read(root / "exp333/selected.tsv")
                if r["clock"] == "middle" and not float(r["shift"])]
    training = [dict(walk=name, **r) for name in sorted(resets) for r, _, _ in equations[name]]
    reference(root, "training", training, ("walk", "start", "a", "b"), ("first", "last", "x", "y", "base_x", "base_y"))
    if len(training) != 91 or sum(len(equations[name]) for name in approaches) != 81:
        raise ValueError("different one-second training intervals")
    splits, coefficients = [], []
    tables = defaultdict(lambda: defaultdict(list))
    for source, fold, train, test in travel.folds(approaches, resets):
        folder = out / source
        folder.mkdir(exist_ok=True)
        for name in (*train, *test):
            splits.append(dict(source=source, fold=fold, walk=name, train=int(name in train),
                               ticks=resets[name] if name in resets else len(approaches[name][0][0]),
                               windows=len(equations[name])))
        weights = travel.fit(equations, train)
        if source == "resets":
            with np.load(root / "exp370/weights.npz") as old:
                for k in joint_travel.FITS:
                    np.testing.assert_allclose(weights[k], old[k], atol=1e-12, rtol=0.)
        for method, vector in weights.items():
            for i, w in enumerate(vector):
                coefficients.append(dict(source=source, fold=fold, method=method, index=i, weight=w))
        for walk in test:
            inputs, track, body, log = approaches[walk]
            paths = travel.predict(*inputs, weights)
            check_prefix(inputs, weights, paths)
            tables[source]["intervals"].extend(joint_report.windows(walk, track, paths))
            tables[source]["blind"].extend(joint_report.blind(root / "exp297" / walk, body, log, paths, selected))
            np.savez_compressed(folder / f"{walk}.npz", **paths)
    for source, results in tables.items():
        intervals, blind = results["intervals"], results["blind"]
        joint_report.reference(intervals, root)
        if source == "resets":
            reference(root, "intervals", intervals,
                      ("walk", "duration", "start", "a", "b", "shift", "height", "method"),
                      ("first", "last", "x", "y", "target_x", "target_y", "cm"))
            reference(root, "blind", blind, ("walk", "height", "index", "anchor", "a", "b", "method"),
                      ("x", "y", "actual_x", "actual_y", "cm", "overlap_cm", "call"))
        results["walks"] = list(joint_report.aggregate(intervals, travel.METHODS))
        results["summary"] = list(summaries(results["walks"]))
        results["goals"] = list(goals(blind))
        for name, rows in results.items():
            write(out / source / f"{name}.tsv", rows)
        for r in results["summary"]:
            if not r["common"] and not r["shift"]:
                print(source, r["duration"], "s", r["height"], r["walks"], "walks", r["n"], "intervals",
                      *(f"{k} {r[k]:.4f}" for k in travel.METHODS))
    write(out / "splits.tsv", splits)
    write(out / "weights.tsv", coefficients)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="directory with exp297, exp309, exp333 and exp370")
    parser.add_argument("out", type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--extract", action="store_true", help="read private exp297 reset logs once")
    source.add_argument("--samples", type=Path, help="the published reset acceleration archive")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    if args.extract:
        args.samples = args.out / "accelerations.npz"
        extract(args.root, args.samples)
    report(args.root, args.out, args.samples)
