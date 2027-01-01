"""Exp368. Keep a counterfactual on the same start distinct from an A/B pair after repositioning."""
import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path

from scipy.stats import binomtest

from robot import delivery_report, leg_trial, watch_audit, watch_trial as trial

BASES = ("stock", "slow", "region")
METRICS = ("touch", "hit", "clean", "any_load", "any_clean")


def collect(out, batches):
    from robot import speed_loop_report

    checks = speed_loop_report.indexed(out / "audit.tsv")
    sets = defaultdict(list)
    for seed, batch in batches.items():
        for setting, rows in batch.items():
            sets[setting].append(rows)
            for arm, r in rows.items():
                check = checks.pop((r["condition"], r["layout"], seed, arm))
                if any(check[k] != r[k] for k in ("stop", "walk", "pending", "touch", "hit", "clean")):
                    raise ValueError("score does not match audit")
                load = int(check["walking_ms"]) + int(check["lowering_ms"]) > 0
                if (int(r["hit"]) and not load) or (arm == "still" and (load or int(r["touch"]))):
                    raise ValueError("inconsistent contact or standing result")
                r.update(any_load=int(load), any_clean=int(load and not int(r["touch"])))
    if checks:
        raise ValueError("extra audit rows")
    return sets


def changes(a, b):
    delta = {k: (int(b[k]) - int(a[k])) * (-1 if k == "touch" else 1) for k in METRICS}
    delta["both"] = int(delta["touch"] == delta["hit"] == 1) - int(delta["touch"] == delta["hit"] == -1)
    return delta


def reposition(batch, base):
    starts = defaultdict(list)
    for group in batch:
        walk = group[base]["walk"]
        if group["spinhold"]["walk"] != walk:
            raise ValueError("unpaired placement")
        starts[walk].append(group)
    if (set(starts) != {f"{s}{i}" for s in "ab" for i in range(1, 7)}
            or any(len(rows) != trial.apartment_trial.REPEATS for rows in starts.values())):
        raise ValueError("expected four runs at each end of six pairs")
    for pair in range(1, 7):
        a, b = (starts[f"{side}{pair}"] for side in "ab")
        draws = [changes(x[base], y["spinhold"]) for u, v in ((a, b), (b, a)) for x, y in product(u, v)]
        for metric in draws[0]:
            delta = [r[metric] for r in draws]
            yield dict(base=base, pair=pair, metric=metric, n=len(delta), wins=delta.count(1), losses=delta.count(-1))


def attainable(rows):
    for metric in (*METRICS, "both"):
        subset = [r for r in rows if r["metric"] == metric]
        possible = sum(r["wins"] > 0 for r in subset)
        forced = sum(r["losses"] == r["n"] for r in subset)
        best = binomtest(possible, possible, .5).pvalue if possible else 1.
        yield dict(metric=metric, possible=possible, adverse=sum(r["losses"] > 0 for r in subset), forced_losses=forced,
                   average_wins=sum(r["wins"] / r["n"] for r in subset),
                   average_losses=sum(r["losses"] / r["n"] for r in subset),
                   optimistic_two_sided=best if metric != "both" else None)


def exits(batches):
    for seed, batch in batches.items():
        for clock, arm in product(trial.CLOCKS, trial.ARMS):
            a, b = (batch[clock, w][arm] for w in ("patch", "pilot"))
            yield dict(seed=seed, walk=a["walk"], clock=clock, arm=arm, patch=a["stop"], pilot=b["stop"],
                       cut_s=float(a["seconds"]) - float(b["seconds"]), **changes(a, b),
                       hit_to_forced=int(int(a["hit"]) and b["stop"] == "edge" and float(b["loaded"]) >= .5),
                       hit_to_any=int(int(a["hit"]) and b["stop"] == "edge" and b["any_load"]),
                       new_lower=int(not int(a["touch"]) and int(b["first_lower"])))


def report(out, batches, pilot):
    from robot import bend_report
    from robot.mat_replay import write

    sets = collect(out, batches)
    summary, pairs = bend_report.summarize(sets, trial.ARMS)
    for r in summary:
        rows = [g[r["arm"]] for g in sets[r["condition"], r["layout"]]]
        r.update(**{k: sum(int(x[k]) for x in rows) for k in ("any_load", "any_clean", "pending")})
        print(*(r[k] for k in ("condition", "layout", "arm", *METRICS, "contact_s", "edge")))
    transitions, placements, bounds = [], [], []
    for (clock, watch), batch in sets.items():
        for base in trial.ARMS[:-1]:
            transitions.append(dict(clock=clock, watch=watch, base=base,
                                    **delivery_report.transitions(batch, "spinhold", base)))
            if not pilot and base in BASES:
                rows = list(reposition(batch, base))
                placements.extend(dict(clock=clock, watch=watch, **r) for r in rows)
                bounds.extend(dict(clock=clock, watch=watch, base=base, **r) for r in attainable(rows))
    for name, rows in (("summary", summary), ("pairs", pairs), ("transitions", transitions),
                       ("exits", list(exits(batches))), ("placements", placements), ("bounds", bounds)):
        if rows:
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
    groups = watch_audit.groups(args.out, args.pilot)
    if args.audit:
        watch_audit.audit(args.directory, args.out, groups, args.workers)
    report(args.out, groups, args.pilot)
