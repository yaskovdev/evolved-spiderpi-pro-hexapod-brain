"""Exp456. Retain every unaltered walk and count calls that never reached the legs."""
import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np

from robot import command_feedback, feedback_trial as trial, phase_report, placement_trial as grid
from robot import tentative_rest as rest

RULES = ("copy", *rest.RULES)


def key(r):
    return int(r["seed"]), r["layout"], r["delays"], r["arm"]


def collect(folder, seeds):
    from robot import echo_clock, guard_report

    calls = {}
    for r in guard_report.read(folder / "opportunities.tsv"):
        k = key(r)
        if float(r["chance"]) >= .5:
            calls.setdefault((*k, "once"), r)
            if float(r["age"]) <= 10.:
                calls.setdefault((*k, "ten"), r)
        if float(r["sheet"]) >= .5:
            calls.setdefault((*k, "sheet"), r)
    groups = {k: {} for k in product(seeds, trial.client.WATCHES, command_feedback.DELAYS)}
    for r in guard_report.read(folder / "motions.tsv"):
        seed, watch, delay, arm = k = key(r)
        group = groups[seed, watch, delay]
        name = r["rule"]
        call = calls.pop((*k, name), None)
        load = int(r["walking_ms"]) + int(r["lowering_ms"]) > 0
        hit = r["stop"] == "rest" and float(r["loaded"]) >= .5
        if (int(r["cell"]) != trial.cell(seed) or (arm, name) in group or int(r["hit"]) != hit or hit > load
                or int(r["clean"]) != (hit and not int(r["touch"]))
                or arm == "still" and (int(r["touch"]) or load or call)
                or bool(r["call"]) != bool(call)):
            raise ValueError(f"inconsistent ending {k} {name}")
        if call and (int(r["call"]) != float(call["time"]) * echo_clock.HZ
                     or int(call["index"]) + 1 != int(r["decisions"]) or int(r["seen"]) != 1
                     or int(r["confirmed"]) or (r["stop"] == "rest") == bool(int(r["pending"]))):
            raise ValueError(f"not the first provisional call {k} {name}")
        group[arm, name] = dict(r, any_load=int(load), any_clean=int(load and not int(r["touch"])))
    if calls:
        raise ValueError("missing stopping branches")
    for g in groups.values():
        if g.keys() != set(product(grid.ARMS, RULES)):
            raise ValueError("incomplete matched group")
        for arm in grid.ARMS:
            by_call = {}
            for name in RULES:
                r = g[arm, name]
                if by_call.setdefault(r["call"], r["digest"]) != r["digest"]:
                    raise ValueError("one request gave two outcomes")
    return groups


def contrasts():
    for arm in grid.ARMS[1:]:
        for name in rest.RULES:
            yield (arm, "copy"), (arm, name)
        yield (arm, "ten"), (arm, "once")
    for arm in grid.ARMS:
        if arm != "region":
            yield (arm, "copy"), ("region", "once")


def report(directory, archive, folder, pilot):
    trial.calibrated(directory)
    from robot import delivery_report
    from robot.mat_replay import write

    seeds = trial.COPY_PILOT if pilot else trial.COPY_SEEDS
    groups = collect(folder, seeds)
    n = len(grid.CELLS)
    weights = np.random.default_rng(456).multinomial(n, np.full(n, 1 / n), size=10000).astype(float)
    tables = defaultdict(list)
    tables["recorded"] = list(rest.recorded(directory, archive))
    for watch, delay, disc in product(trial.client.WATCHES, command_feedback.DELAYS, ("all", *grid.DISCS)):
        label = dict(layout=watch, delays=delay, disc=disc)
        batch = [groups[s, watch, delay] for s in seeds if disc == "all" or grid.CELLS[trial.cell(s)][0] == disc]
        for arm, name in product(grid.ARMS, RULES):
            rows = [g[arm, name] for g in batch]
            calls = [r for r in rows if r["call"]]
            delivered = [r for r in calls if r["stop"] == "rest"]
            hits = sum(int(r["hit"]) for r in delivered)
            tables["summary"].append(dict(**label, arm=arm, rule=name, **phase_report.totals(rows),
                                          calls=len(calls), delivered=len(delivered), hits_on_call=hits,
                                          misses_on_call=len(delivered) - hits))
        for a, b in contrasts():
            pair = dict(**label, base="-".join(a), arm="-".join(b))
            changes = delivery_report.transitions(batch, b, a)
            changes.update(changed=sum(g[a]["physical"] != g[b]["physical"] for g in batch))
            tables["changes"].append(dict(**pair, **changes))
            if disc == "all" and not pilot:
                tables["intervals"].extend(dict(**pair, **r) for r in phase_report.intervals(batch, a, b, weights))
    for name, table in tables.items():
        write(folder / f"{name}.tsv", table)
        print(name, len(table))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("archive", type=Path, help="exp333")
    parser.add_argument("folder", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    report(args.directory, args.archive, args.folder, args.pilot)
