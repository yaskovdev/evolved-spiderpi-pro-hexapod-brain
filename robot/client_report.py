"""Exp401. Pair reports on the same draw and resample the placement, not the individual walk."""
import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np

from robot import bend_report, client_trial as trial, delivery_report, guard_report, leg_report
from robot import placement_report, placement_trial as grid, watch_report
from robot.mat_replay import write

SETTINGS = tuple("-".join(cell) for cell in trial.CELLS)
STOPS = ("timeout", "edge", "near")
METRICS = (*watch_report.METRICS, "contact_s", *STOPS)


def collect(out, pilot):
    seeds = grid.PILOT if pilot else grid.SEEDS
    scores = guard_report.read(out / "returns.tsv")
    audit = guard_report.read(out / "audit.tsv")
    groups = defaultdict(list)
    starts = {}
    expected = product(seeds, SETTINGS, trial.WATCHES, grid.ARMS)
    for key, row, check in zip(expected, scores, audit, strict=True):
        seed, setting, watch, arm = key
        cell = grid.cell(seed)
        if ((int(row["seed"]), row["setting"], row["layout"], row["arm"]) != key
                or row["condition"] != grid.CONDITION or row["walk"] != grid.CELLS[cell][0]
                or int(check["cell"]) != cell or row["stop"] not in (*leg_report.STOPS, "edge")
                or (row["stop"] == "still") != (arm == "still")
                or any(row[k] != check[k] for k in row.keys() & check.keys())):
            raise ValueError(f"unmatched walk {key}")
        start = tuple(row[k] for k in ("heading", "distance", "offset", "hidden", "ghost", "masked"))
        if starts.setdefault(seed, start) != start:
            raise ValueError("changed start")
        load = int(check["walking_ms"]) + int(check["lowering_ms"]) > 0
        if int(row["hit"]) > load or arm == "still" and (load or int(row["touch"])):
            raise ValueError("impossible hit or active standing control")
        row.update(any_load=int(load), any_clean=int(load and not int(row["touch"])))
        batch = groups[setting, watch]
        if arm == "still":
            batch.append({})
        batch[-1][arm] = row
    return groups


def transitions(batch, base):
    counts = delivery_report.transitions(batch, "spinhold", base)
    clean = [g["spinhold"] for g in batch if int(g[base]["clean"])]
    return dict(**counts, clean_start=len(clean), clean_to_touch=sum(int(r["touch"]) for r in clean),
                clean_to_miss=sum(not int(r["touch"]) and not int(r["hit"]) for r in clean))


def values(r):
    return [float(r[k]) if k not in STOPS else int(r["stop"] == k) for k in METRICS]


def intervals(groups):
    n = len(grid.CELLS)
    weights = np.random.default_rng(401).multinomial(n, np.full(n, 1. / n), size=10000).astype(float)
    for watch, base in product(trial.WATCHES, grid.ARMS[:-1]):
        contrasts = {}
        for name in SETTINGS:
            delta = np.zeros((n, len(METRICS)))
            for g in groups[name, watch]:
                cell = grid.cell(int(g[base]["seed"]))
                delta[cell] += np.subtract(values(g["spinhold"]), values(g[base]))
            contrasts[name] = delta
        # Observed joint difference less the additive prediction, for the same four draws in each cell.
        contrasts["interaction"] = (contrasts["old-block"] - contrasts["old-native"]
                                    - contrasts["last-block"] + contrasts["last-native"])
        for name, delta in contrasts.items():
            low, high = np.percentile(weights @ delta, [2.5, 97.5], axis=0)
            for i, total in enumerate(delta.sum(axis=0)):
                yield dict(setting=name, watch=watch, base=base, metric=METRICS[i], cells=n, net=total,
                           low=low[i], high=high[i])


def report(out, pilot):
    groups = collect(out, pilot)
    tables = defaultdict(list)
    for (name, watch), batch in groups.items():
        subsets = {(disc, watch): [g for g in batch if disc == "all" or g["still"]["walk"] == disc]
                   for disc in ("all", *grid.DISCS)}
        summary, pairs = bend_report.summarize(subsets, grid.ARMS)
        for r in summary:
            rows = [g[r["arm"]] for g in subsets[r["condition"], watch]]
            r.update(**{k: sum(int(s[k]) for s in rows) for k in ("any_load", "any_clean", "pending")})
            if r["condition"] == "all":
                print(name, watch, *(r[k] for k in ("arm", "touch", "hit", "clean", "any_load", "contact_s")))
        for table, data in (("summary", summary), ("pairs", pairs)):
            tables[table].extend(dict(setting=name, **r) for r in data)
        for (disc, _), subset in subsets.items():
            for base in grid.ARMS[:-1]:
                info = dict(setting=name, watch=watch, disc=disc, base=base)
                tables["transitions"].append(dict(**info, **transitions(subset, base)))
                if not pilot:
                    rows = list(placement_report.reposition(subset, base))
                    if disc == "all":
                        tables["placements"].extend(dict(setting=name, watch=watch, **r) for r in rows)
                    tables["bounds"].extend(dict(**info, **r) for r in placement_report.opportunities(rows))
    if not pilot:
        tables["intervals"] = list(intervals(groups))
    for name, data in tables.items():
        write(out / f"{name}.tsv", data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    report(args.out, args.pilot)
