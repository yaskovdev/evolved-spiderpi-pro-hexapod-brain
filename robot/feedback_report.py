"""Exp438 and exp454. Compare travel on a fixed path separately from paired online outcomes."""
import argparse
from collections import defaultdict
from itertools import combinations, product
from pathlib import Path

import numpy as np

from robot import command_feedback as feedback, feedback_trial as trial, leg_trial, phase_report, placement_trial as grid


def collect(rows, seeds):
    from robot import echo_clock, leg_report

    estimates = trial.estimates(seeds[0])
    groups = {key: {} for key in product(seeds, trial.client.WATCHES, feedback.DELAYS)}
    starts = {}
    for r in rows:
        seed, arm, estimate = int(r["seed"]), r["arm"], r["estimate"]
        key = seed, r["layout"], r["delays"]
        g = groups[key]
        start = tuple(r[k] for k in ("walk", "heading", "distance", "offset", "masked", "ghost", "hidden"))
        stop, ticks = r["stop"], int(r["ticks"])
        load = int(r["walking_ms"]) + int(r["lowering_ms"]) > 0
        hit = stop == "rest" and float(r["loaded"]) >= .5
        if ((estimate, arm) in g or r["condition"] != grid.CONDITION or int(r["cell"]) != trial.cell(seed)
                or r["walk"] != grid.CELLS[trial.cell(seed)][0] or starts.setdefault(seed, start) != start
                or stop not in (*leg_report.STOPS, "edge") or (stop == "still") != (arm == "still")
                or not 0 <= ticks <= trial.SECONDS * echo_clock.HZ
                or stop in ("still", "timeout") and ticks != trial.SECONDS * echo_clock.HZ
                or bool(r["event"]) and (r["delays"] != "hold" or int(r["event"]) > ticks)
                or arm == "still" and (load or int(r["touch"])) or hit > load or int(r["hit"]) != hit
                or int(r["clean"]) != (hit and not int(r["touch"]))
                or bool(int(r["samples"])) != bool(r["rms_cm"]) or bool(r["rms_cm"]) == bool(r["excluded"])
                or r["rms_cm"] and not 0 <= float(r["rms_cm"]) < np.inf
                or len(r["physical"]) != 64 or len(r["digest"]) != 64):
            raise ValueError(f"inconsistent motion: {key} {estimate} {arm}")
        if "copy" in estimates and (bool(r["origin_cm"]) != bool(r["rms_cm"])
                                    or r["origin_cm"] and not 0 <= float(r["origin_cm"]) < np.inf):
            raise ValueError("unpaired origin error")
        g[estimate, arm] = dict(r, any_load=int(load), any_clean=int(load and not int(r["touch"])))
    for g in groups.values():
        if g.keys() != set(product(estimates, grid.ARMS)):
            raise ValueError("incomplete set of clocks or controllers")
        for (estimate, arm), r in g.items():
            ref = g[estimates[0], arm]
            if (any(r[k] != ref[k] for k in ("samples", "excluded"))
                    or estimate == "intent" and arm == "stock" and r["digest"] != ref["digest"]
                    or bool(r["first_move"]) != (r["physical"] != ref["physical"])
                    or r["first_move"] and (not r["first_request"] or int(r["first_request"]) > int(r["first_move"]))):
                raise ValueError("unpaired path or motion change")
    return groups


def comparisons(estimates):
    for e, arm in product(estimates, grid.ARMS[:-1]):
        yield (e, arm), (e, "spinhold")
    order = (*estimates[1:], estimates[0])
    for a, b in combinations(order, 2):
        for arm in grid.ARMS:
            yield (a, arm), (b, arm)


def travel(batch, a, b, weights, field="rms_cm"):
    # Keep all cells in the resample, including the cells with no pre-contact sample.
    cells = np.zeros((len(grid.CELLS), 3))
    for g in batch:
        if g[a][field]:
            cells[int(g[a]["cell"])] += 1, float(g[a][field]), float(g[b][field])
    n, x, y = cells.sum(axis=0)
    if not n:
        return None
    row = dict(n=int(n), base_cm=x / n, arm_cm=y / n, delta_cm=(y - x) / n, reduction=1 - y / x if x else None)
    if weights is not None:
        counts, left, right = (weights @ cells).T
        keep = counts > 0
        low, high = np.percentile((right[keep] - left[keep]) / counts[keep], [2.5, 97.5])
        row.update(low_cm=low, high_cm=high, resamples=int(keep.sum()))
    return row


def report(directory, out, shards, pilot, *, copy=False):
    leg_trial.controller(directory)
    from robot import delivery_report, guard_report
    from robot.mat_replay import write

    pilots, main = (trial.COPY_PILOT, trial.COPY_SEEDS) if copy else (trial.PILOT, trial.SEEDS)
    seeds = pilots if pilot else main
    estimates = trial.estimates(seeds[0])
    rows = [r for shard in shards for r in guard_report.read(shard / "motions.tsv")]
    groups = collect(rows, seeds)
    tables = defaultdict(list)
    weights = None
    if not pilot:
        n = len(grid.CELLS)
        rng = np.random.default_rng(454 if copy else 438)
        weights = rng.multinomial(n, np.full(n, 1 / n), size=10000).astype(float)
    for w, delays, disc in product(trial.client.WATCHES, feedback.DELAYS, ("all", *grid.DISCS)):
        info = dict(layout=w, delays=delays, disc=disc)
        batch = [groups[s, w, delays] for s in seeds if disc == "all" or grid.CELLS[trial.cell(s)][0] == disc]
        for e, arm in product(estimates, grid.ARMS):
            chosen = [g[e, arm] for g in batch]
            total = phase_report.totals(chosen)
            for field in ("event", "first_request", "first_move"):
                total[field] = sum(bool(r[field]) for r in chosen)
            for reason in ("no_translation", "no_sample"):
                total[reason] = sum(r["excluded"] == reason for r in chosen)
            errors = [float(r["rms_cm"]) for r in chosen if r["rms_cm"]]
            total.update(travel_n=len(errors), mean_cm=np.mean(errors) if errors else None)
            if copy:
                origin = [float(r["origin_cm"]) for r in chosen if r["origin_cm"]]
                total.update(origin_cm=np.mean(origin) if origin else None)
            tables["summary"].append(dict(**info, estimate=e, arm=arm, **total))
            if disc == "all" and arm == "spinhold":
                print(w, delays, e, *(total[k] for k in ("touch", "hit", "clean", "any_load", "mean_cm")))
        for a, b in comparisons(estimates):
            pair = dict(**info, base="-".join(a), arm="-".join(b))
            moves = delivery_report.transitions(batch, b, a)
            moves.update(changed=sum(g[a]["physical"] != g[b]["physical"] for g in batch))
            tables["transitions"].append(dict(**pair, **moves))
            if disc == "all" and not pilot:
                tables["intervals"].extend(dict(**pair, **r) for r in phase_report.intervals(batch, a, b, weights))
            if a[1] == b[1]:
                path = travel(batch, a, b, weights if disc == "all" else None)
                if path:
                    tables["travel"].append(dict(**pair, **path))
                    if copy:
                        origin = travel(batch, a, b, weights if disc == "all" else None, "origin_cm")
                        tables["origin"].append(dict(**pair, **origin))
    out.mkdir(exist_ok=True, parents=True)
    write(out / "motions.tsv", rows)
    for name, table in tables.items():
        write(out / f"{name}.tsv", table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--shards", type=Path, nargs="+", required=True)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--copy", action="store_true", help="exp454: score command sources, not clocks")
    args = parser.parse_args()
    report(args.directory, args.out, args.shards, args.pilot, copy=args.copy)
