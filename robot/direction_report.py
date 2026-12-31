"""Exp393. Pair executions within each room and account for what an avoided contact becomes."""
import argparse
from collections import defaultdict
from pathlib import Path

from robot import delivery_report, direction_audit, direction_trial as trial, frozen_sweep_report, leg_trial

CONTRASTS = [("floor", b) for b in trial.ARMS[:-1]] + [("limit", "spinhold")]


def collect(out, groups):
    from robot import guard_report, region_report

    records = guard_report.read(out / "audit.tsv")
    index = {(region_report.key(r), int(r["deadline"]), r["arm"]): r for r in records}
    if len(records) != len(index):
        raise ValueError("duplicate check")
    sets = defaultdict(list)
    for key, batch in groups.items():
        mode, room = key[0].split("-")[-1], key[1].split("-")[2]
        for s, rows in batch.items():
            for arm, row in rows.items():
                r = index.pop((key, s, arm))
                if any(row[k] != r[k] for k in ("touch", "hit", "clean", "stop", "pending")):
                    raise ValueError("outcome disagrees with the audited motion")
                load = int(r["walking_ms"]) + int(r["lowering_ms"]) > 0
                if int(row["hit"]) and not load or arm == "still" and (int(row["touch"]) or load):
                    raise ValueError("invalid physical score")
                row.update(any_load=int(load), any_clean=int(load and not int(row["touch"])),
                           changed=int(bool(r["change"])), moving=int(r["moving"] or 0), limited=int(r["limited"] or 0))
            sets[mode, f"{room}-{s}"].append(rows)
    if index:
        raise ValueError("unexpected checks")
    return sets


def spared(group, base, arm):
    before, after = group[base], group[arm]
    if int(before["touch"]) and not int(after["touch"]):
        return "hit" if int(after["hit"]) else after["stop"]
    return ""


def report(out, groups):
    from robot import bend_report, width_pair_report
    from robot.mat_replay import write

    sets = collect(out, groups)
    summary, pairs = bend_report.summarize(sets, trial.ARMS)
    for r in summary:
        rows = [g[r["arm"]] for g in sets[r["condition"], r["layout"]]]
        for k in ("any_load", "any_clean", "pending", "changed", "moving", "limited"):
            r[k] = sum(int(z[k]) for z in rows)
        if r["arm"] in ("spinhold", "limit", "floor"):
            print(*(r[k] for k in ("condition", "layout", "arm", "n", "touch", "hit", "clean", "any_load", "changed")))
    transitions = []
    for (c, layout), batch in sets.items():
        for arm, base in CONTRASTS:
            delta = delivery_report.transitions(batch, arm, base)
            saved = [spared(g, base, arm) for g in batch]
            for reason in ("hit", "rest", "near", "timeout", "fall"):
                delta[f"to_{reason}"] = saved.count(reason)
            transitions.append(dict(condition=c, layout=layout, arm=arm, base=base, **delta))
    intervals = width_pair_report.intervals(sets, seed=393, contrasts=CONTRASTS, metrics=frozen_sweep_report.METRICS)
    for name, rows in (("summary", summary), ("pairs", pairs), ("transitions", transitions),
                       ("intervals", list(intervals))):
        write(out / f"{name}.tsv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    leg_trial.controller(args.directory)
    batches = direction_audit.groups(args.out, args.pilot)
    if args.audit:
        direction_audit.audit(args.directory, args.out, batches, args.workers, args.pilot)
    report(args.out, batches)
