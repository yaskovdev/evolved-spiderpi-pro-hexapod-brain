"""Exp387. Compare both gaits with each control, retaining even searches with no departure."""
import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path

from robot import decoy_report, flank_report, frozen_sweep_report, leg_trial, stance_trial as trial

ARMS = (*trial.CONTROLS, *trial.INSETS)
PARTS = ("foot", "tibia", "femur", "coxa", "claw", "other")
METRICS = (*flank_report.METRICS, "first_lower", "first_scan", "fall", "seconds", *PARTS)


def score(row):
    r = flank_report.score(row)
    part = row["part"].rsplit("_", 1)[-1]
    if part and part not in PARTS:
        part = "other"
    if bool(part) != bool(int(row["touch"])):
        raise ValueError("inconsistent first contact")
    r.update({p: int(part == p) for p in PARTS}, fall=int(row["stop"] == "fall"))
    return r


def collect(directory, out, pilot):
    from robot import return_body

    original, groups = trial.index(directory, out, pilot)
    frozen_sweep_report.join(trial.reference(directory, pilot), original, extras=())
    frozen_sweep_report.join(out, groups, extras=())
    sets = defaultdict(list)
    for key, batch in groups.items():
        condition, layout, _ = key
        room, stream = layout.split("-")
        name = condition.split("-")[-1] + "-" + stream
        g = {a: score(original[key][a]) for a in trial.CONTROLS}
        for a, row in batch.items():
            event = row["audit"]
            change = "" if event["departure"] == event["ticks"] else event["departure"]
            if change != row["change"] or int(event["ticks"]) != round(return_body.HZ * float(row["seconds"])):
                raise ValueError("different stance and departure clocks")
            g[a] = score(row)
        sets[name, room].append(g)
        if room != "open":
            sets[name, "busy"].append(g)
    return sets


def flows(batch, arm):
    counts = defaultdict(int)
    for g in batch:
        a, b = g["spinhold"], g[arm]
        decoy_report.transitions(counts, a, b)
        counts["new_lower"] += not int(a["touch"]) and int(b["first_lower"])
        counts["lost_lower"] += int(a["first_lower"]) and not int(b["touch"])
        counts["changed"] += bool(b["change"])
        for k in ("joint_clips", "pulse_clips"):
            counts[k] += int(b[k])
    return counts


def report(directory, out, pilot):
    leg_trial.controller(directory)
    from robot import width_pair_report
    from robot.mat_replay import write

    sets = collect(directory, out, pilot)
    totals, transitions = [], []
    for (name, layout), batch in sets.items():
        for arm in ARMS:
            scores = {k: sum(float(g[arm][k]) for g in batch) for k in METRICS}
            totals.append(dict(condition=name, layout=layout, n=len(batch), arm=arm, **scores))
            if arm in trial.INSETS:
                transitions.append(dict(condition=name, layout=layout, arm=arm, **flows(batch, arm)))
            if layout == "busy" and arm in ("spinhold", *trial.INSETS):
                print(name, arm, *(int(scores[k]) for k in METRICS[:5]), round(scores["contact_s"], 3))
    contrasts = tuple(product(trial.INSETS, trial.CONTROLS))
    intervals = width_pair_report.intervals(sets, seed=387, contrasts=contrasts, metrics=METRICS)
    write(out / "summary.tsv", totals)
    write(out / "flows.tsv", transitions)
    write(out / "intervals.tsv", list(intervals))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    report(args.directory, args.out, args.pilot)
