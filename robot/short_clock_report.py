"""Exp435. Compare clocks on the same starts, keeping whole placement cells together."""
import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np

from robot import leg_trial, placement_trial as grid, short_clock_trial as trial

CONTRASTS = (("f64-64", "f24-64"), ("f64-24", "f24-24"), ("f64-64", "f64-24"),
             ("f24-64", "f24-24"), ("f64-64", "f24-24"))


def collect(directory, folder, lock, pilot):
    from robot import guard_report, leg_report, short_clock

    seeds = grid.PILOT if pilot else grid.SEEDS
    rows = guard_report.read(folder / "motions.tsv")
    trial.verify(directory, rows, seeds)
    cases = trial.groups(rows, trial.floor(lock))
    histories = {}
    starts = {}
    for (setting, watch, seed), group in cases.items():
        ref = group["spinhold"]
        for arm, r in group.items():
            start = tuple(r[k] for k in ("walk", "distance", "heading", "offset", "hidden", "ghost", "masked"))
            if (starts.setdefault(seed, start) != start or int(r["cell"]) != grid.cell(seed)
                    or r["walk"] != grid.CELLS[grid.cell(seed)][0] or r["condition"] != grid.CONDITION
                    or r["stop"] not in (*leg_report.STOPS, "edge") or (r["stop"] == "still") != (arm == "still")):
                raise ValueError("wrong placement or stop")
            load = int(r["walking_ms"]) + int(r["lowering_ms"]) > 0
            if int(r["hit"]) > load or arm == "still" and (load or int(r["touch"])):
                raise ValueError("hit without load or active standing control")
            r.update(any_load=int(load), any_clean=int(load and not int(r["touch"])))
            if arm in grid.ARMS:
                continue
            if (any(r[k] != ref[k] for k in ("mark_tick", "trigger_tick", "goal", "used", "scan_s"))
                    or bool(r["bend"]) != bool(ref["bend"])):
                raise ValueError("changed acquisition or sweep")
            if r["menu"]:
                answer = r["source"], r["request"], r["path"]
                if histories.setdefault((arm, r["menu"]), answer) != answer:
                    raise ValueError("different decisions on the same menu")
            if (not r["path"] or r["path"] == "spinhold") and r["digest"] != ref["digest"]:
                raise ValueError("changed walk despite keeping SpinHold")
        if not all(arm in group for arm in short_clock.SWITCHES):
            raise ValueError("missing switch")
    return cases


def path(row):
    from robot import early_routes

    if not row["bend"]:
        return None
    first = float(row["bend"])
    return early_routes.PATHS.get(row["path"], (first, first / 2))


def changes(batch, base, arm):
    for g in batch:
        a, b = g[base], g[arm]
        yield dict(request=int(a["request"] != b["request"]), route=int(a["path"] != b["path"]),
                   offsets=int(path(a) != path(b)), commands=int(a["executed"] != b["executed"]))


def differences(batch, base, arm, weights):
    from robot import client_report

    delta = np.zeros((len(grid.CELLS), len(client_report.METRICS)))
    for g in batch:
        delta[int(g[arm]["cell"])] += np.subtract(client_report.values(g[arm]), client_report.values(g[base]))
    low, high = np.percentile(weights @ delta, [2.5, 97.5], axis=0)
    for i, name in enumerate(client_report.METRICS):
        yield dict(base=base, arm=arm, metric=name, cells=len(weights[0]), net=delta[:, i].sum(),
                   low=low[i], high=high[i])


def report(directory, folder, lock, pilot):
    leg_trial.controller(directory)
    from robot import bend_report, delivery_report, short_clock
    from robot.mat_replay import write

    cases = collect(directory, folder, lock, pilot)
    arms = (*grid.ARMS, *short_clock.PLANNERS, *short_clock.SWITCHES)
    seeds = grid.PILOT if pilot else grid.SEEDS
    tables = defaultdict(list)
    if not pilot:
        n = len(grid.CELLS)
        weights = np.random.default_rng(435).multinomial(n, np.full(n, 1. / n), size=10000).astype(float)
    primary = short_clock.PRIMARY
    for setting, watch in product(trial.SETTINGS, trial.client.WATCHES):
        batch = [cases[setting, watch, seed] for seed in seeds]
        subsets = {(disc, watch): [g for g in batch if disc == "all" or g["still"]["walk"] == disc]
                   for disc in ("all", *grid.DISCS)}
        summary, pairs = bend_report.summarize(subsets, arms)
        for r in summary:
            arm = r["arm"]
            subset = subsets[r["condition"], watch]
            rows = [g[arm] for g in subset]
            r.update(**{k: sum(int(s[k]) for s in rows) for k in ("any_load", "any_clean", "pending")},
                     handovers=sum(s["source"].startswith("solo") for s in rows) if arm in short_clock.SWITCHES else "",
                     commands=sum(c["commands"] for c in changes(subset, "spinhold", arm)))
            if r["condition"] == "all" and arm == primary:
                print(setting, watch, arm, *(r[k] for k in ("n", "touch", "hit", "clean", "any_load", "contact_s")))
        for table, data in (("summary", summary), ("pairs", pairs)):
            tables[table].extend(dict(setting=setting, **r) for r in data)
        for g in batch:
            for arm in short_clock.SWITCHES:
                row = g[arm]
                tables["assignments"].append({k: row[k] for k in
                                              ("seed", "setting", "layout", "arm", "source", "request", "path",
                                               "digest", "executed")})
        for (disc, _), subset in subsets.items():
            info = dict(setting=setting, watch=watch, disc=disc)
            for base, arm in CONTRASTS:
                delta = list(changes(subset, base, arm))
                tables["clocks"].append(dict(**info, base=base, arm=arm, n=len(subset),
                                             **{k: sum(d[k] for d in delta) for k in delta[0]}))
            comparisons = dict.fromkeys([*((base, primary) for base in arms if base != primary), *CONTRASTS])
            for base, arm in comparisons:
                tables["transitions"].append(dict(**info, base=base, arm=arm,
                                                  **delivery_report.transitions(subset, arm, base)))
                if disc == "all" and not pilot:
                    tables["intervals"].extend(dict(**info, **r) for r in differences(subset, base, arm, weights))
    for name, rows in tables.items():
        write(folder / f"{name}.tsv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    report(args.directory, args.folder, args.lock, args.pilot)
