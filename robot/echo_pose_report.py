"""Exp382. Compare decisions on matched echoes and on matched poses, keeping every start."""
import argparse
from collections import defaultdict
from pathlib import Path

from robot import delivery_report, echo_pose_audit as audit, echo_pose_trial as trial, frozen_sweep_report, leg_trial

ARMS = (*trial.CONTROLS, *trial.ROUTES)
METRICS = (*frozen_sweep_report.METRICS, "near", "timeout")


def collect(directory, out, split):
    from robot import echo_pose, guard_report, region_report

    groups, original = audit.index(directory, out, split)
    audit.verify_choices(groups, guard_report.read(out / "choices.tsv"))
    changes = guard_report.read(out / "changes.tsv")
    switched = {(region_report.key(r), r["cell"], r["arm"], r["base"]): r for r in changes}
    if len(switched) != len(changes):
        raise ValueError("duplicate comparison")
    sets = defaultdict(list)
    for cell in echo_pose.CELLS:
        frozen_sweep_report.join(out / cell, {k: g[cell] for k, g in groups.items()}, extras=())
    for key, batch in groups.items():
        mode, shape = (name.split("-")[-1] for name in key[:2])
        block = dict(region=batch["all"]["region"])
        for cell, group in batch.items():
            group.update({a: original[key][a] for a in trial.CONTROLS})
            for a, row in group.items():
                block[cell + "-" + a] = dict(row, near=int(row["stop"] == "near"),
                                             timeout=int(row["stop"] == "timeout"))
        for cell, other in audit.PAIRS:
            for arm in trial.ROUTES:
                block[cell + "-" + arm][other] = switched.pop((key, cell, arm, other))
        for cell in batch:
            block[cell + "-rank"]["spinhold"] = switched.pop((key, cell, "rank", "spinhold"))
        for setting in ((mode, "both+mixed") if mode in ("both", "mixed") else (mode,)):
            for family in (shape, "all"):
                sets[setting, family].append(block)
    if switched:
        raise ValueError("extra comparison")
    return sets


def contrasts(cells):
    pairs = [(f"{x}-{a}", f"{y}-{a}", y) for x, y in audit.PAIRS for a in trial.ROUTES]
    for cell in cells:
        pairs.extend((cell + "-rank", cell + "-" + base, base if base == "spinhold" else None)
                     for base in ARMS if base != "rank")
    return pairs


def report(directory, out, split):
    leg_trial.controller(directory)
    from robot import echo_pose, width_pair_report
    from robot.mat_replay import write

    sets = collect(directory, out, split)
    pairs = contrasts(echo_pose.CELLS)
    scores, flows = [], []
    for (mode, shape), batch in sets.items():
        for cell in echo_pose.CELLS:
            for arm in ARMS:
                rows = [g[cell + "-" + arm] for g in batch]
                score = {m: sum(float(r[m]) for r in rows) for m in METRICS}
                scores.append(dict(condition=mode, layout=shape, cell=cell, arm=arm, n=len(batch), **score))
                if mode == "both+mixed" and shape == "all" and arm in trial.ROUTES:
                    print(cell, arm, *(int(score[m]) for m in METRICS[:5]))
        for arm, base, switch in pairs:
            counts = delivery_report.transitions(batch, arm, base)
            changes = dict.fromkeys(("goal", "path", "moved"))
            if switch:
                events = [g[arm][switch] for g in batch]
                changes.update(goal=sum(int(x["goal"]) for x in events), path=sum(int(x["path"]) for x in events),
                               moved=sum(bool(x["tick"]) for x in events))
            flows.append(dict(condition=mode, layout=shape, arm=arm, base=base, **counts, **changes))
    intervals = width_pair_report.intervals(sets, seed=382, contrasts=[(a, b) for a, b, _ in pairs], metrics=METRICS)
    write(out / "summary.tsv", scores)
    write(out / "flows.tsv", flows)
    write(out / "intervals.tsv", list(intervals))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    report(args.directory, args.out, "pilot" if args.pilot else "test")
