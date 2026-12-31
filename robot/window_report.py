"""Exp369. Separate delayed stops changing a score from contact on the uninterrupted approach."""
import argparse
from pathlib import Path

from robot import leg_trial, watch_report, watch_trial, window_audit, window_trial


def collect(out, batches):
    from robot import guard_report

    checks = guard_report.read(out / "audit.tsv")
    index = {(int(r["seed"]), r["delay"], r["arm"]): r for r in checks}
    if len(index) != len(checks):
        raise ValueError("duplicate physical outcome")
    for seed, batch in batches.items():
        for delay, group in batch.items():
            for arm, row in group.items():
                check = index.pop((seed, str(delay), arm))
                if any(row[k] != check[k] for k in ("stop", "walk", "pending", "touch", "hit", "clean")):
                    raise ValueError("different score from audit")
                load = int(int(check["walking_ms"]) + int(check["lowering_ms"]) > 0)
                if int(row["hit"]) > load or arm == "still" and (load or int(row["touch"])):
                    raise ValueError("impossible load or contact")
                row.update(any_load=load, any_clean=int(load and not int(row["touch"])),
                           forced_load=int(load and row["stop"] != "rest"))
    if index:
        raise ValueError("extra audited motions")


def transitions(batch):
    for delay in window_trial.DELAYS:
        for arm in watch_trial.ARMS:
            before, after = batch[0][arm], batch[delay][arm]
            yield dict(seed=after["seed"], walk=after["walk"], arm=arm, delay=delay,
                       immediate=before["stop"], later=after["stop"], **watch_report.changes(before, after),
                       forced_load=after["forced_load"] - before["forced_load"],
                       first_lower=int(after["first_lower"]) - int(before["first_lower"]))


def report(out, batches):
    from robot import bend_report, guard_report
    from robot.mat_replay import write

    collect(out, batches)
    sets = {("current", str(t)): [batch[t] for batch in batches.values()]
            for t in ("patch", 0, *window_trial.DELAYS)}
    summary, _ = bend_report.summarize(sets, watch_trial.ARMS)
    for r in summary:
        group = sets[r["condition"], r["layout"]]
        r.update(**{k: sum(t[r["arm"]][k] for t in group) for k in ("any_load", "any_clean", "forced_load")})
        print(*(r[k] for k in ("layout", "arm", "edge", "touch", "hit", "clean", "any_load", "forced_load")))
    write(out / "summary.tsv", summary)
    write(out / "changes.tsv", [r for batch in batches.values() for r in transitions(batch)])
    rows = guard_report.read(out / "opportunities.tsv")
    counts = []
    for arm in (*watch_trial.ARMS, "moving"):
        group = [r for r in rows if (r["arm"] != "still" if arm == "moving" else r["arm"] == arm)]
        total = {k: sum(int(r[k]) for r in group) for k in ("exit", "shared", "contact", "timely")}
        counts.append(dict(arm=arm, n=len(group), **total,
                           missed=total["contact"] - total["timely"], other_exits=total["exit"] - total["timely"]))
    write(out / "proxy.tsv", counts)
    print(counts[-1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("prior", type=Path, help="exp368")
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    leg_trial.controller(args.directory)
    groups = window_audit.groups(args.prior, args.out, args.pilot)
    if args.audit:
        window_audit.audit(args.directory, args.prior, args.out, groups, args.workers)
    report(args.out, groups)
