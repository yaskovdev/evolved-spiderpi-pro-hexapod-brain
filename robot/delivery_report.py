"""Exp364. Keep every matched start, including forced lowering and no departure."""
import argparse
from collections import defaultdict
from pathlib import Path

from robot import delivery_audit, delivery_trial as trial, frozen_sweep_report as prior, leg_trial

CONTROLS = (("spinhold", "still"), ("spinhold", "stock"), ("spinhold", "slow"), ("spinhold", "region"),
            ("spinhold", "joint"), ("joint", "region"), ("lookplan", "spinhold"), ("lookplan", "region"))
CONTRASTS = [(f"{cell}-{a}", f"{cell}-{b}") for cell in trial.CELLS for a, b in CONTROLS]
CONTRASTS += [(f"{y}-{a}", f"{x}-{a}") for x, y in trial.PAIRS
              for a in (trial.ARMS if (x, y) == (trial.LONG, "pilot-all") else trial.ROUTES)]


def collect(out, groups):
    from robot import guard_report, region_report

    rows = guard_report.read(out / "audit.tsv")
    events = {(region_report.key(r), r["cell"], r["arm"]): r for r in rows}
    if len(events) != len(rows):
        raise ValueError("duplicate audited motion")
    for key, batch in groups.items():
        for cell, group in batch.items():
            for arm, row in group.items():
                event = events.pop((key, cell, arm))
                any_load = int(event["walking_ms"]) + int(event["lowering_ms"]) > 0
                if int(row["hit"]) and not any_load or arm == "still" and (any_load or int(row["touch"])):
                    raise ValueError("impossible load or standing outcome")
                row.update(any_load=int(any_load), any_clean=int(any_load and not int(row["touch"])))
            group.setdefault("lookplan", group["spinhold"])
            if cell.endswith("-last"):
                for arm in trial.CONTROLS:
                    group[arm] = batch[cell.replace("last", "all")][arm]
    if events:
        raise ValueError("extra audited motion")


def switches(out, groups):
    from robot import guard_report, region_report

    motions = guard_report.read(out / "switches.tsv")
    index = {(region_report.key(r), r["base"], r["cell"], r["arm"]): r for r in motions}
    if len(index) != len(motions):
        raise ValueError("duplicate motion comparison")
    for key, batch in groups.items():
        for base, cell in trial.PAIRS:
            for arm in trial.ARMS if (base, cell) == (trial.LONG, "pilot-all") else trial.ROUTES:
                event = index.pop((key, base, cell, arm))
                a, b = batch[base][arm], batch[cell][arm]
                if trial.CELLS[base] == trial.CELLS[cell]:
                    if event["change"]:
                        if not event["choice"] or int(event["choice"]) > int(event["change"]):
                            raise ValueError("unexplained movement")
                    elif any(a[k] != b[k] for k in prior.METRICS):
                        raise ValueError("different outcome without changed movement")
                elif int(event["complete"]) != (a["seconds"] == b["seconds"]) or int(b["hit"]) > int(a["hit"]):
                    raise ValueError("wrong clock comparison")
    if index:
        raise ValueError("extra motion comparison")


def transitions(batch, arm, base):
    pairs = [(g[base], g[arm]) for g in batch]
    counts = {}
    for k in prior.METRICS[:-1]:
        counts["gained_" + k] = sum(int(b[k]) > int(a[k]) for a, b in pairs)
        counts["lost_" + k] = sum(int(b[k]) < int(a[k]) for a, b in pairs)
    safe = [(a, b) for a, b in pairs if not int(a["touch"]) and not int(a["hit"])]
    return dict(n=len(pairs), **counts, retained=sum(int(a["hit"]) and int(b["hit"]) for a, b in pairs),
                safe_miss=len(safe), unsafe=sum(int(b["touch"]) for _, b in safe),
                unsafe_stop=sum(int(b["touch"]) for a, b in safe if a["stop"] in ("near", "decline", "timeout")),
                rescued=sum(int(b["clean"]) for _, b in safe))


def summarize(out, groups):
    from robot import bend_report, width_pair_report
    from robot.mat_replay import write

    sets, paired = defaultdict(list), defaultdict(list)
    for (condition, layout, _), batch in groups.items():
        room, mode = layout.split("-")[2], condition.split("-")[-1]
        block = {f"{cell}-{a}": r for cell, g in batch.items() for a, r in g.items()}
        block["region"] = batch[trial.LONG]["region"]
        for setting in (mode, "both+mixed") if mode in ("both", "mixed") else (mode,):
            paired[setting, room].append(block)
            for cell, group in batch.items():
                sets[setting, f"{room}-{cell}"].append(group)
    summary, pairs = bend_report.summarize(sets, trial.ARMS)
    for r in summary:
        rows = [g[r["arm"]] for g in sets[r["condition"], r["layout"]]]
        r.update(any_load=sum(x["any_load"] for x in rows), any_clean=sum(x["any_clean"] for x in rows),
                 replanned=sum(bool(x["new_goal"]) for x in rows), used=sum(int(x["used"] or 0) for x in rows))
    intervals = width_pair_report.intervals(paired, seed=364, contrasts=CONTRASTS, metrics=prior.METRICS)
    changes = [dict(condition=c, room=room, base=b, arm=a, **transitions(batch, a, b))
               for (c, room), batch in paired.items() for a, b in CONTRASTS]
    for name, rows in (("summary", summary), ("pairs", pairs), ("transitions", changes),
                       ("intervals", list(intervals))):
        write(out / f"{name}.tsv", rows)
    for r in summary:
        if r["condition"] == "both+mixed" and r["arm"] in ("region", "spinhold", "lookplan"):
            print(r["layout"], r["arm"], *(r[k] for k in prior.METRICS))


def report(directory, out, audit, workers, pilot):
    leg_trial.controller(directory)
    groups = delivery_audit.index(directory, out, trial.pilots() if pilot else trial.keys())
    if audit:
        delivery_audit.audit(directory, out, groups, workers)
    collect(out, groups)
    switches(out, groups)
    summarize(out, groups)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297, alongside exp358")
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    report(args.directory, args.out, args.audit, args.workers, args.pilot)
