"""Exp455. Compare command copies on the public exp297, 309, 333, 366 and 370 records."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from robot import guard_report, joint_report, motion_replay, paired_report, recorded_copy
from robot.mat_replay import write

METHODS = recorded_copy.METHODS


def reference(root, name, rows, keys, fields):
    def key(r):
        return tuple(str(r[k]) for k in keys) + (r["method"],)

    old = {}
    for r in guard_report.read(root / "exp370" / f"{name}.tsv"):
        if r["method"] in ("elapsed", "still"):
            if r["method"] == "elapsed":
                r["method"] = "gait"
            if key(r) in old:
                raise ValueError(f"duplicate reference {key(r)}")
            old[key(r)] = r
    for r in rows:
        if r["method"] in ("gait", "still"):
            ref = old.pop(key(r))
            np.testing.assert_allclose([r[k] for k in fields], [float(ref[k]) for k in fields],
                                       rtol=0., atol=1e-10, err_msg=str(key(r)))
    if old:
        raise ValueError(f"unmatched {name}: {len(old)}")


def motion(rows):
    for subset in ("all", "changed"):
        samples = [r for r in rows if subset == "all" or r["changed"]]
        for walk in joint_report.aggregate(samples, METHODS):
            if not walk["common"]:
                yield dict(subset=subset, **walk)


def summary(walks):
    groups = defaultdict(list)
    for r in walks:
        groups[r["subset"], r["duration"], r["shift"], r["height"]].append(r)
    for (subset, duration, shift, height), group in groups.items():
        yield dict(subset=subset, duration=duration, shift=shift, height=height, walks=len(group),
                   n=sum(r["n"] for r in group), better=sum(r["copy"] < r["intent"] for r in group),
                   worse=sum(r["copy"] > r["intent"] for r in group),
                   **{k: np.mean([r[k] for r in group]) for k in METHODS})


def goals(rows):
    groups = defaultdict(list)
    for r in rows:
        for subset in ("all", r["walk"][0]):
            groups[subset, r["height"]].append(r)
    for (subset, height), group in groups.items():
        baseline = {r["walk"]: r for r in group if r["method"] == "intent"}
        for name in (*METHODS, "last", "client"):
            part = [r for r in group if r["method"] == name]
            if len(part) != len(baseline) or {r["walk"] for r in part} != baseline.keys():
                raise ValueError("different decision sets")
            yield dict(subset=subset, height=height, method=name, n=len(part),
                       median_cm=np.median([r["cm"] for r in part]),
                       better=sum(r["cm"] < baseline[r["walk"]]["cm"] for r in part),
                       worse=sum(r["cm"] > baseline[r["walk"]]["cm"] for r in part),
                       true=sum(r["actual_cm"] >= 0 for r in part), tp=sum(r["tp"] for r in part),
                       fp=sum(r["fp"] for r in part),
                       lost=sum(r["tp"] < baseline[r["walk"]]["tp"] for r in part),
                       added=sum(r["fp"] > baseline[r["walk"]]["fp"] for r in part))


def report(root, out):
    tape = guard_report.read(root / "exp366/commands.tsv")
    steps = guard_report.read(root / "exp297/steps.tsv")
    cuts = [r for r in guard_report.read(root / "exp333/selected.tsv")
            if r["clock"] == "middle" and not float(r["shift"])]
    decisions, motions, targets, coverage = [], [], [], []
    for kind, walk, _, _, values in motion_replay.recordings(root / "exp297", root / "exp309"):
        if kind != "approach":
            continue
        folder = root / "exp297" / walk
        body, log = paired_report.decisions(folder)
        rows = list(recorded_copy.orders(walk, body, log, [r for r in tape if r["walk"] == walk],
                                         [r for r in steps if r["walk"] == walk]))
        paths, changed = recorded_copy.paths(rows, values)
        decisions.extend(rows)
        for r in joint_report.windows(walk, values["track"], paths):
            motions.append(dict(r, changed=int(changed[r["a"]:r["b"]].sum())))
        for r in joint_report.blind(folder, body, log, paths, cuts):
            count = sum(s["changed"] for s in rows if r["a"] <= s["ack"] < r["b"])
            targets.append(dict(r, overrides=count, changed=int(changed[r["a"]:r["b"]].sum())))
        coverage.append(dict(walk=walk, ticks=len(changed), decisions=len(rows),
                             overrides=sum(r["changed"] for r in rows), changed=int(changed.sum())))
        np.savez_compressed(out / f"{walk}.npz", **paths)

    if (len(decisions) != len(tape) or len(steps) != 64 or len(coverage) != 12 or
            sum(r["ticks"] for r in coverage) != 3188 or sum(r["changed"] for r in decisions) != 25 or
            Counter(r["status"] for r in decisions) != dict(switch=106, same=13, rest=2)):
        raise ValueError("incomplete real command histories")
    reference(root, "intervals", motions, ("walk", "duration", "start", "shift", "height", "a", "b"),
              ("first", "last", "x", "y", "target_x", "target_y", "cm"))
    reference(root, "blind", targets, ("walk", "height", "index", "anchor", "a", "b"),
              ("x", "y", "actual_x", "actual_y", "cm", "overlap_cm", "actual_cm", "call"))
    chosen = [r for r in targets if r["method"] == "copy" and np.isinf(r["height"])]
    if (len(chosen) != 8 or sum(r["overrides"] for r in chosen) != 18 or
            {r["walk"] for r in chosen if r["changed"]} != {"b1", "b2", "b5", "b6"}):
        raise ValueError("different blind comparisons")
    walks = list(motion(motions))
    totals = list(summary(walks))
    if [r["n"] for r in totals if r["subset"] == "all" and not r["shift"] and np.isinf(r["height"])] != [81, 11]:
        raise ValueError("wrong interval counts")
    for name, data in (("decisions", decisions), ("coverage", coverage), ("intervals", motions),
                       ("walks", walks), ("summary", totals), ("blind", targets), ("goals", list(goals(targets)))):
        write(out / f"{name}.tsv", data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    report(args.root, args.out)
