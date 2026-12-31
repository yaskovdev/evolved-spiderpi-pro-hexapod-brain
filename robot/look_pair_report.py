"""Exp395. Pair physical outcomes, including the cost of turning after the first report."""
import argparse
from collections import defaultdict
from pathlib import Path

from robot import delivery_report, direction_audit, frozen_sweep_report, leg_trial
from robot import look_pair_audit, look_pair_trial as trial

CONTRASTS = [("repeat", b) for b in trial.ARMS[:-1]] + [("fresh", "spinhold")]
METRICS = ("confirmed", *frozen_sweep_report.METRICS)


def collect(out, groups):
    from robot import guard_report, region_report

    records = guard_report.read(out / "audit.tsv")
    index = {(region_report.key(r), int(r["deadline"]), r["arm"]): r for r in records}
    if len(records) != len(index):
        raise ValueError("duplicate checks")
    sets = defaultdict(list)
    for key, batch in groups.items():
        camera, _, mode = key[0].split("-")
        for s, group in batch.items():
            for a, row in group.items():
                r = index.pop((key, s, a))
                if any(r[k] != row[k] for k in ("touch", "hit", "clean", "stop", "pending")):
                    raise ValueError("score disagrees with the audit")
                load = int(r["walking_ms"]) + int(r["lowering_ms"]) > 0
                if int(row["hit"]) and not load or a == "still" and (load or int(row["touch"])):
                    raise ValueError("invalid load or standing outcome")
                confirmed = bool(row["mark_tick"])
                if confirmed != int(row["confirmed"]):
                    raise ValueError("mark clock does not match confirmation")
                row.update(any_load=int(load), any_clean=int(load and not int(row["touch"])),
                           triggered=int(bool(row["trigger_tick"])), changed=int(bool(r["change"])),
                           direct=int(bool(r["direct_change"])), forecasts=int(r["forecasts"]),
                           confirmed_miss=int(confirmed and not int(row["hit"])),
                           confirmed_timeout=int(confirmed and row["stop"] == "timeout"))
            sets[camera, f"{mode}-{s}"].append(group)
    if index:
        raise ValueError("unexpected checks")
    return sets


def transitions(batch, arm, base):
    result = delivery_report.transitions(batch, arm, base)
    pairs = [(g[base], g[arm]) for g in batch]
    gained = [r for old, r in pairs if r["mark_tick"] and not old["mark_tick"]]
    lost = [old for old, r in pairs if old["mark_tick"] and not r["mark_tick"]]
    both = [(old, r) for old, r in pairs if old["mark_tick"] and r["mark_tick"]]
    result.update(gained_confirmed=len(gained), lost_confirmed=len(lost), shared_confirmed=len(both),
                  earlier=sum(int(r["mark_tick"]) < int(old["mark_tick"]) for old, r in both),
                  later=sum(int(r["mark_tick"]) > int(old["mark_tick"]) for old, r in both))
    for k in ("touch", "hit", "clean", "any_load"):
        result["new_mark_" + k] = sum(int(r[k]) for r in gained)
        result["lost_mark_" + k] = sum(int(r[k]) for r in lost)
        result["shared_gain_" + k] = sum(int(r[k]) > int(old[k]) for old, r in both)
        result["shared_loss_" + k] = sum(int(r[k]) < int(old[k]) for old, r in both)
    return result


def report(out, groups):
    from robot import bend_report, width_pair_report
    from robot.mat_replay import write

    sets = collect(out, groups)
    summary, pairs = bend_report.summarize(sets, trial.ARMS)
    for r in summary:
        rows = [g[r["arm"]] for g in sets[r["condition"], r["layout"]]]
        for k in ("any_load", "any_clean", "triggered", "changed", "direct", "forecasts", "confirmed_miss",
                  "confirmed_timeout"):
            r[k] = sum(z[k] for z in rows)
        if r["condition"] == "view" and r["arm"] in (*trial.EXTRA, "spinhold", "joint"):
            print(*(r[k] for k in ("layout", "arm", "n", *METRICS[:-2], "changed", "direct")))
    changes = [dict(condition=c, layout=l, arm=a, base=b, **transitions(batch, a, b))
               for (c, l), batch in sets.items() for a, b in CONTRASTS]
    intervals = width_pair_report.intervals(sets, seed=395, contrasts=CONTRASTS, metrics=METRICS)
    for name, rows in (("summary", summary), ("pairs", pairs), ("transitions", changes),
                       ("intervals", list(intervals))):
        write(out / f"{name}.tsv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--audit", action="store_true")
    source.add_argument("--compact", action="store_true", help="run, audit all, keep only View histories")
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    leg_trial.controller(args.directory)
    if args.compact:
        look_pair_audit.run(args.directory, args.out, args.workers, args.pilot)
    batches = direction_audit.groups(args.out, args.pilot, study=trial)
    if args.audit:
        look_pair_audit.audit(args.directory, args.out, batches, args.workers, args.pilot)
    report(args.out, batches)
