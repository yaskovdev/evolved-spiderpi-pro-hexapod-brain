"""Exp391. Contrast matched starts with two different attempts at the same placement."""
import argparse
from collections import defaultdict
from itertools import permutations
from pathlib import Path

from robot import leg_trial, placement_audit, placement_trial as trial, watch_report


def reposition(batch, base):
    cells = defaultdict(list)
    for g in batch:
        seed = int(g[base]["seed"])
        if seed != int(g["spinhold"]["seed"]):
            raise ValueError("unpaired starts")
        cells[trial.cell(seed)].append(g)
    for cell, group in cells.items():
        if len(group) != trial.REPEATS or len({g[base]["seed"] for g in group}) != trial.REPEATS:
            raise ValueError("missing or repeated noise draws")
        changes = [watch_report.changes(x[base], y["spinhold"]) for x, y in permutations(group, 2)]
        for metric in changes[0]:
            values = [r[metric] for r in changes]
            yield dict(cell=cell, base=base, metric=metric, n=len(values),
                       wins=values.count(1), losses=values.count(-1))


def opportunities(placements):
    for metric in (*watch_report.METRICS, "both"):
        rows = [r for r in placements if r["metric"] == metric]
        wins = sum(r["wins"] / r["n"] for r in rows) * 12 / len(rows)
        losses = sum(r["losses"] / r["n"] for r in rows) * 12 / len(rows)
        yield dict(metric=metric, cells=len(rows), possible=sum(r["wins"] > 0 for r in rows),
                   adverse=sum(r["losses"] > 0 for r in rows), wins12=wins, losses12=losses, net12=wins - losses)


def report(out, batches, pilot):
    from robot import bend_report, delivery_report
    from robot.mat_replay import write

    by_watch = watch_report.collect(out, batches)
    sets = {(disc, w): [g for g in batch if disc == "all" or g["stock"]["walk"] == disc]
            for w, batch in by_watch.items() for disc in ("all", *trial.DISCS)}
    summary, pairs = bend_report.summarize(sets, trial.ARMS)
    for r in summary:
        rows = [g[r["arm"]] for g in sets[r["condition"], r["layout"]]]
        r.update(**{k: sum(int(s[k]) for s in rows) for k in ("any_load", "any_clean", "pending")},
                 claw=sum(s["part"] == "claw" for s in rows),
                 claw_lower=sum(s["part"] == "claw" and int(s["first_lower"]) for s in rows),
                 edge_lower=sum(s["stop"] == "edge" and int(s["first_lower"]) for s in rows))
        if r["condition"] == "all":
            print(*(r[k] for k in ("layout", "arm", "n", "touch", "hit", "clean", "any_load", "edge")))
    transitions, placements, bounds = [], [], []
    for (disc, w), batch in sets.items():
        for base in trial.ARMS[:-1]:
            delta = delivery_report.transitions(batch, "spinhold", base)
            transitions.append(dict(disc=disc, watch=w, base=base, **delta))
            if not pilot:
                rows = list(reposition(batch, base))
                if disc == "all":
                    placements.extend(dict(watch=w, **r) for r in rows)
                bounds.extend(dict(disc=disc, watch=w, base=base, **r) for r in opportunities(rows))
    effects = []
    for seed, batch in batches.items():
        for arm, ref in batch["pilot"].items():
            for w in ("short", "patch"):
                other = batch[w][arm]
                effects.append(dict(seed=seed, arm=arm, watch=w, before=ref["stop"], after=other["stop"],
                                    **watch_report.changes(ref, other), part=ref["part"], other_part=other["part"]))
    for name, rows in (("summary", summary), ("pairs", pairs), ("transitions", transitions), ("effects", effects),
                       ("placements", placements), ("bounds", bounds)):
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
    draws = placement_audit.groups(args.out, args.pilot)
    if args.audit:
        from robot.mat_replay import write

        write(args.out / "clearances.tsv", list(placement_audit.clearances(args.directory)))
        placement_audit.audit(args.directory, args.out, draws, args.workers)
    report(args.out, draws, args.pilot)
