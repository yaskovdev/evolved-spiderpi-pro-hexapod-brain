"""Exp436. Distinguish extra approaches from extra search on the very same starts."""
import argparse
from collections import defaultdict
from itertools import combinations, product
from pathlib import Path

import numpy as np

from robot import leg_trial, phase_trial as trial, placement_trial as grid


def load(directory, folder, pilot):
    leg_trial.controller(directory)
    from robot import guard_report

    seeds = grid.PILOT if pilot else grid.SEEDS
    cases = trial.collect(directory, guard_report.read(folder / "motions.tsv"), seeds)
    for group in cases.values():
        for row in group.values():
            load = int(row["walking_ms"]) + int(row["lowering_ms"]) > 0
            row.update(any_load=int(load), any_clean=int(load and not int(row["touch"])))
    return cases


def phase(row):
    from robot.echo_clock import HZ

    if not row["mark_tick"]:
        return "none"
    return "early" if int(row["mark_tick"]) <= 14 * HZ else "late"


def totals(rows):
    from robot import leg_report

    result = leg_report.totals(rows)
    result.update(contact_s=sum(float(r["contact_s"]) for r in rows),
                  edge=sum(r["stop"] == "edge" for r in rows),
                  forced_on=sum(r["stop"] != "rest" and float(r["loaded"]) >= .5 for r in rows),
                  **{k: sum(int(r[k]) for r in rows) for k in ("any_load", "any_clean", "pending")})
    return result


def comparisons():
    for budget in trial.BUDGETS:
        for arm in grid.ARMS:
            if arm != "spinhold":
                yield (budget, arm), (budget, "spinhold")
    for arm in grid.ARMS:
        for a, b in combinations(trial.BUDGETS, 2):
            yield (a, arm), (b, arm)


def intervals(batch, a, b, weights, *, extra=()):
    from robot import client_report

    def values(r):
        return [*client_report.values(r), float(r["seconds"]), *(float(r[k]) for k in extra)]

    metrics = (*client_report.METRICS, "seconds", *extra)
    delta = np.zeros((len(grid.CELLS), len(metrics)))
    for g in batch:
        delta[int(g[a]["cell"])] += np.subtract(values(g[b]), values(g[a]))
    lo, hi = np.percentile(weights @ delta, [2.5, 97.5], axis=0)
    for i, value in enumerate(delta.sum(axis=0)):
        yield dict(metric=metrics[i], net=value, low=lo[i], high=hi[i])


def report(directory, folder, pilot):
    cases = load(directory, folder, pilot)
    from robot import delivery_report
    from robot.mat_replay import write

    seeds = grid.PILOT if pilot else grid.SEEDS
    tables = defaultdict(list)
    if not pilot:
        n = len(grid.CELLS)
        weights = np.random.default_rng(436).multinomial(n, np.full(n, 1 / n), size=10000).astype(float)
    for setting, watch in product(trial.SETTINGS, trial.client.WATCHES):
        batch = []
        for seed in seeds:
            rows = {}
            for arm in grid.ARMS:
                group = cases[seed, setting, watch, arm]
                for budget, row in group.items():
                    rows[budget, arm] = row
                short, finish = group["short"], group["finish"]
                tables["assignments"].append(dict(setting=setting, layout=watch, seed=seed, arm=arm,
                                                  phase=phase(short), source=finish["budget"], digest=finish["digest"]))
            batch.append(rows)
        for disc in ("all", *grid.DISCS):
            info = dict(setting=setting, layout=watch, disc=disc)
            subset = [g for g in batch if disc == "all" or g["short", "still"]["walk"] == disc]
            for budget, arm in product(trial.BUDGETS, grid.ARMS):
                selected = [g[budget, arm] for g in subset]
                summary = totals(selected)
                tables["summary"].append(dict(**info, budget=budget, arm=arm, **summary))
                if arm == "spinhold" and disc == "all":
                    print(setting, watch, budget, *(summary[k] for k in ("touch", "hit", "clean", "any_load",
                                                                        "contact_s", "seconds")))
                split = defaultdict(list)
                for g in subset:
                    old = g["short", arm]
                    if old["stop"] == "timeout":
                        split[phase(old), old["pending"]].append(g[budget, arm])
                for (stage, queued), group in sorted(split.items()):
                    tables["timeouts"].append(dict(**info, budget=budget, arm=arm, phase=stage,
                                                   queued=queued, **totals(group)))
            for a, b in comparisons():
                pair = dict(**info, base="-".join(a), arm="-".join(b))
                tables["transitions"].append(dict(**pair, **delivery_report.transitions(subset, b, a)))
                if not pilot and disc == "all":
                    tables["intervals"].extend(dict(**pair, **r) for r in intervals(subset, a, b, weights))
    for name, rows in tables.items():
        write(folder / f"{name}.tsv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    report(args.directory, args.folder, args.pilot)
