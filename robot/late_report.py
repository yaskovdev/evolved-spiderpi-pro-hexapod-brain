"""Exp367. Paired changes over all starts, including cases with no opportunity to intervene."""
import argparse
from collections import defaultdict
from pathlib import Path

from robot import delivery_report, frozen_sweep_report, late_audit, late_command, late_trial as trial, leg_trial

CONTROLS = tuple(p for p in delivery_report.CONTROLS if p[0] in trial.ARMS)
CONTRASTS = [(f"{c}-{a}", f"{c}-{b}") for c in late_command.CLOCKS for a, b in CONTROLS]
CONTRASTS += [(f"{new}-{a}", f"{base}-{a}") for base, new in late_audit.PAIRS for a in trial.ARMS[1:]]


def collect(groups, out):
    from robot import guard_report, region_report

    records = guard_report.read(out / "audit.tsv")
    pairs = guard_report.read(out / "changes.tsv")
    data = {(region_report.key(r), r["clock"], r["arm"]): r for r in records}
    changes = {(region_report.key(r), r["base"], r["clock"], r["arm"]): r for r in pairs}
    if len(data) != len(records) or len(changes) != len(pairs):
        raise ValueError("duplicate motion or pair")
    for key, group in groups.items():
        for clock, rows in group.items():
            for arm, r in rows.items():
                check = data.pop((key, clock, arm))
                if any(r[k] != check[k] for k in ("pending", "event", "stop")):
                    raise ValueError("different clock result")
                load = int(check["walking_ms"]) + int(check["lowering_ms"]) > 0
                if int(r["hit"]) and not load or arm == "still" and (load or int(r["touch"])):
                    raise ValueError("impossible physical outcome")
                r.update(any_load=int(load), any_clean=int(load and not int(r["touch"])), changed=0)
            rows.setdefault("still", group["now"]["still"])
        for base, clock in late_audit.PAIRS:
            for arm in trial.ARMS[1:]:
                r = changes.pop((key, base, clock, arm))
                if r["event"] != group[clock][arm]["event"]:
                    raise ValueError("different intervention")
                if base == "hold":
                    group[clock][arm]["changed"] = int(bool(r["change"]))
    if data or changes:
        raise ValueError("extra motions or pairs")


def summarize(groups, out):
    from robot import bend_report, width_pair_report
    from robot.mat_replay import write

    sets, paired = defaultdict(list), defaultdict(list)
    for (condition, layout, _), group in groups.items():
        room, mode = layout.split("-")[2], condition.split("-")[-1]
        block = {f"{c}-{a}": r for c, g in group.items() for a, r in g.items()}
        block["region"] = group["now"]["region"]
        for setting in (mode, "both+mixed") if mode in ("both", "mixed") else (mode,):
            paired[setting, room].append(block)
            for c, g in group.items():
                sets[setting, f"{room}-{c}"].append(g)
    summary, pairs = bend_report.summarize(sets, trial.ARMS)
    for r in summary:
        rows = [g[r["arm"]] for g in sets[r["condition"], r["layout"]]]
        r.update(events=sum(bool(x["event"]) for x in rows), changed_vs_hold=sum(x["changed"] for x in rows),
                 **{k: sum(int(x[k]) for x in rows) for k in ("pending", "any_load", "any_clean")})
    metrics = frozen_sweep_report.METRICS
    intervals = width_pair_report.intervals(paired, seed=367, contrasts=CONTRASTS, metrics=metrics)
    changes = [dict(condition=c, room=room, arm=a, base=b, **delivery_report.transitions(batch, a, b))
               for (c, room), batch in paired.items() for a, b in CONTRASTS]
    for name, rows in (("summary", summary), ("pairs", pairs), ("transitions", changes),
                       ("intervals", list(intervals))):
        write(out / f"{name}.tsv", rows)
    for r in summary:
        if r["condition"] == "both+mixed" and r["arm"] in ("region", "spinhold"):
            print(r["layout"], r["arm"], *(r[k] for k in metrics))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    leg_trial.controller(args.directory)
    batches = late_audit.index(args.out, args.pilot)
    if args.audit:
        late_audit.audit(args.directory, args.out, batches, args.workers, args.pilot)
    collect(batches, args.out)
    summarize(batches, args.out)
