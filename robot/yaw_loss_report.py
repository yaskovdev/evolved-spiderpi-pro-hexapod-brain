"""Exp437. Count restorations and reversals in the same placement, not only in the mean."""
import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np

from robot import leg_trial, phase_report, placement_trial as grid, yaw_loss_trial as trial


def collect(records, seeds):
    from robot import echo_clock, leg_report, yaw_loss

    arms = (*grid.ARMS, *yaw_loss.EXTRA)
    cases = {(s, w): {} for s, w in product(seeds, trial.client.WATCHES)}
    starts = {}
    for r in records:
        s, w, mode, a = int(r["seed"]), r["layout"], r["mode"], r["arm"]
        group = cases[s, w]
        load = int(r["walking_ms"]) + int(r["lowering_ms"]) > 0
        first = int(r["first_lost"] or 0)
        mark, ticks = int(r["mark_tick"] or 0), int(r["ticks"])
        start = tuple(r[k] for k in ("heading", "distance", "offset", "hidden", "ghost", "masked"))
        if ((mode, a) in group or int(r["cell"]) != trial.cell(s) or r["walk"] != grid.CELLS[trial.cell(s)][0]
                or starts.setdefault(s, start) != start or not 0 <= mark <= ticks <= trial.SECONDS * echo_clock.HZ
                or bool(mark) != bool(int(r["confirmed"])) or first > ticks or first % echo_clock.HZ
                or r["stop"] in ("timeout", "still") and ticks != trial.SECONDS * echo_clock.HZ
                or r["condition"] != grid.CONDITION or r["stop"] not in (*leg_report.STOPS, "edge")
                or (r["stop"] == "still") != (a == "still") or a == "still" and (load or int(r["touch"]))
                or int(r["hit"]) > load or int(r["hit"]) != (r["stop"] == "rest" and float(r["loaded"]) >= .5)
                or int(r["clean"]) != (int(r["hit"]) and not int(r["touch"]))
                or not 0 <= int(r["lost_before"]) <= int(r["lost"]) == int(r["usable"]) - int(r["seen"])
                or bool(first) != bool(int(r["lost"])) or first and (first <= echo_clock.HZ or mode == "base")
                or r["first_changed"] and (not first or int(r["first_changed"]) < first)
                or a in ("spinhold", *yaw_loss.EXTRA) and int(r["moved_before"])
                or len(r["digest"]) != 64 or len(r["history_sha256"]) != 64):
            raise ValueError(f"inconsistent motion {s} {w} {mode} {a}")
        group[mode, a] = dict(r, any_load=int(load), any_clean=int(load and not int(r["touch"])))
    for group in cases.values():
        if group.keys() != set(product(yaw_loss.MODES, arms)):
            raise ValueError("incomplete matched start")
        for (mode, a), r in group.items():
            if not int(r["lost"]) and r["history_sha256"] != group["base", a]["history_sha256"]:
                raise ValueError("different motion without a lost report")
    return cases


def comparisons():
    from robot import yaw_loss

    for m in yaw_loss.MODES:
        for b in (*grid.ARMS, "glide"):
            yield (m, b), (m, "pause")
        for b in grid.ARMS[:-1]:
            yield (m, b), (m, "spinhold")
        if m != "base":
            for a in (*grid.ARMS, *yaw_loss.EXTRA):
                yield ("base", a), (m, a)


def report(directory, out, shards, pilot):
    leg_trial.controller(directory)
    from robot import delivery_report, guard_report, yaw_loss
    from robot.mat_replay import write

    seeds = trial.PILOT if pilot else trial.SEEDS
    records = [r for shard in shards for r in guard_report.read(shard / "motions.tsv")]
    cases = collect(records, seeds)
    tables = defaultdict(list)
    if not pilot:
        n = len(grid.CELLS)
        weights = np.random.default_rng(437).multinomial(n, np.full(n, 1 / n), size=10000).astype(float)
    for w, disc in product(trial.client.WATCHES, ("all", *grid.DISCS)):
        info = dict(layout=w, disc=disc)
        batch = [cases[s, w] for s in seeds if disc == "all" or grid.CELLS[trial.cell(s)][0] == disc]
        for mode, arm in product(yaw_loss.MODES, (*grid.ARMS, *yaw_loss.EXTRA)):
            rows = [g[mode, arm] for g in batch]
            total = phase_report.totals(rows)
            counts = ("decisions", "usable", "lost", "lost_before", "seen", "turns", "holds")
            total.update({k: sum(int(r[k]) for r in rows) for k in counts})
            total.update({k: sum(bool(r[k]) for r in rows) for k in ("first_lost", "first_changed", "vs_spin")})
            tables["summary"].append(dict(**info, mode=mode, arm=arm, **total))
            if disc == "all" and arm in ("spinhold", *yaw_loss.EXTRA):
                print(w, mode, arm, *(total[k] for k in ("confirmed", "touch", "hit", "clean", "any_load")))
        for a, b in comparisons():
            pair = dict(**info, base="-".join(a), arm="-".join(b))
            moves = delivery_report.transitions(batch, b, a)
            found = [int(g[b]["confirmed"]) - int(g[a]["confirmed"]) for g in batch]
            moves.update(gained_confirmed=found.count(1), lost_confirmed=found.count(-1))
            tables["transitions"].append(dict(**pair, **moves))
            if not pilot and disc == "all":
                tables["intervals"].extend(dict(**pair, **r) for r in
                                           phase_report.intervals(batch, a, b, weights, extra=("confirmed", "lost")))
    out.mkdir(parents=True, exist_ok=True)
    write(out / "motions.tsv", records)
    for name, rows in tables.items():
        write(out / f"{name}.tsv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--shards", type=Path, nargs="+", required=True)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    report(args.directory, args.out, args.shards, args.pilot)
