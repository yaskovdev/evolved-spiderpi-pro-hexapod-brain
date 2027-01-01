"""Exp458. Keep the complete matched population at both deadlines, including failed searches."""
import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np

from robot import command_feedback, feedback_trial as base, finish_step_trial as trial, phase_report, phase_trial
from robot import placement_trial as grid

BUDGETS = ("short", "finish")


def collect(source, out, seeds):
    from robot import echo_clock, guard_report, leg_report

    old = trial.baseline(source, seeds)
    groups = {k: {} for k in product(seeds, base.client.WATCHES, command_feedback.DELAYS)}
    for r in guard_report.read(out / "motions.tsv"):
        s, watch, delay, arm = int(r["seed"]), r["layout"], r["delays"], r["arm"]
        group = groups[s, watch, delay]
        budget = r["budget"]
        if budget not in BUDGETS or arm not in trial.ARMS or (budget, arm) in group:
            raise ValueError("unexpected or duplicate motion")
        group[budget, arm] = r
        limit = (trial.SHORT if budget == "short" else trial.FINISH) * echo_clock.HZ
        mark, ticks, stop = int(r["mark_tick"] or 0), int(r["ticks"]), r["stop"]
        load = int(r["walking_ms"]) + int(r["lowering_ms"]) > 0
        touch = bool(r["first_s"])
        hit = stop == "rest" and float(r["loaded"]) >= .5
        if (int(r["cell"]) != base.cell(s) or r["walk"] != grid.CELLS[base.cell(s)][0]
                or r["condition"] != grid.CONDITION or stop not in (*leg_report.STOPS, "edge")
                or not 0 <= mark <= min(ticks, trial.SHORT * echo_clock.HZ) or ticks > limit
                or stop in ("still", "timeout") and ticks != limit or bool(mark) != int(r["confirmed"])
                or (arm == "still") != (stop == "still") or arm == "still" and (touch or load)
                or touch != bool(r["obstacle"]) or touch != (float(r["contact_s"]) > 0.)
                or touch != int(r["touch"]) or hit != int(r["hit"]) or hit and not load
                or (hit and not touch) != int(r["clean"]) or load != int(r["any_load"])
                or (load and not touch) != int(r["any_clean"]) or len(r["digest"]) != 64
                or len(r["physical"]) != 64 or bool(r["original"]) != (budget == "finish")):
            raise ValueError(f"inconsistent score: {s} {watch} {delay} {arm}")
        if budget == "short" and arm in trial.CONTROLS:
            ref = old[s].pop((delay, watch, arm))
            if any(r[k] != ref[k] for k in r.keys() & ref.keys() - {"first_move"}):
                raise ValueError("changed exp457 control")
    if any(old.values()):
        raise ValueError("missing exp457 control")
    for group in groups.values():
        for arm in trial.ARMS:
            short = group["short", arm]
            if phase_trial.source(short) == "long":
                finish = group["finish", arm]
                if (finish["original"] != short["digest"] or finish["mark_tick"] != short["mark_tick"]
                        or int(finish["ticks"]) < int(short["ticks"])):
                    raise ValueError("incorrect extension")
            elif ("finish", arm) in group:
                raise ValueError("extended an unconfirmed or completed walk")
            else:
                group["finish", arm] = short
        wait, step = group["short", "wait"], group["short", "step"]
        for key in ("checks", "opportunity", "side", "left_gap", "right_gap", "first_move"):
            if wait[key] != step[key]:
                raise ValueError("different search openings")
        if (int(wait["moved_before"]) or int(wait["orders"]) or int(step["orders"]) not in range(3)
                or bool(step["end_tick"]) != int(step["moved_before"])
                or step["end_tick"] and float(step["lateral_cm"]) * int(step["side"]) <= 0.):
            raise ValueError("incorrect or reversed step")
        for r in (wait, step):
            if bool(r["first_move"]) != (r["physical"] != group["short", "spinhold"]["physical"]):
                raise ValueError("unexplained movement")
    return groups


def comparisons():
    for arm in trial.ARMS:
        yield ("short", arm), ("finish", arm)
    for budget in BUDGETS:
        for arm in trial.ARMS[:-1]:
            yield (budget, arm), (budget, "step")
        for arm in ("pause", "age", "pair", "wait"):
            yield (budget, "spinhold"), (budget, arm)
        yield (budget, "pause"), (budget, "pair")


def subsets(g):
    spin, pair = g["short", "spinhold"], g["short", "pair"]
    step = g["short", "step"]
    yield "all"
    if spin["reason"] == "place":
        yield "near_limit"
    if not spin["mark_tick"] and pair["mark_tick"]:
        yield "new_pair"
    if int(step["checks"]):
        yield "blank_turn"
        yield "offered" if step["opportunity"] else "veto"


def report(directory, source, out, pilot):
    base.calibrated(directory)
    from robot import delivery_report
    from robot.mat_replay import write

    seeds = base.COPY_PILOT if pilot else base.COPY_SEEDS
    groups = collect(source, out, seeds)
    tables = defaultdict(list)
    n = len(grid.CELLS)
    weights = np.random.default_rng(458).multinomial(n, np.full(n, 1. / n), size=10000).astype(float)
    for watch, delay in product(base.client.WATCHES, command_feedback.DELAYS):
        batch = [groups[s, watch, delay] for s in seeds]
        splits = defaultdict(list)
        for g in batch:
            for name in subsets(g):
                splits[name].append(g)
        for disc in grid.DISCS:
            splits[disc] = [g for g in batch if g["short", "still"]["walk"] == disc]
        for name, selected in splits.items():
            info = dict(layout=watch, delays=delay, subset=name)
            for budget, arm in product(BUDGETS, trial.ARMS):
                rows = [g[budget, arm] for g in selected]
                stats = phase_report.totals(rows)
                stats.update(extended=sum(bool(r["original"]) for r in rows),
                             **{k: sum(int(r[k]) for r in rows)
                                for k in ("moved_before", "touched_before", "during", "frame_pair", "raw_pair")})
                tables["summary"].append(dict(**info, budget=budget, arm=arm, **stats))
            for a, b in comparisons():
                pair = dict(**info, base="-".join(a), arm="-".join(b))
                events = delivery_report.transitions(selected, b, a)
                events["changed"] = sum(g[a]["physical"] != g[b]["physical"] for g in selected)
                for field in ("confirmed", "frame_pair", "raw_pair"):
                    events["gained_" + field] = sum(int(g[b][field]) > int(g[a][field]) for g in selected)
                    events["lost_" + field] = sum(int(g[b][field]) < int(g[a][field]) for g in selected)
                tables["transitions"].append(dict(**pair, **events))
                if not pilot and name == "all":
                    metrics = phase_report.intervals(selected, a, b, weights, extra=("confirmed", "frame_pair", "raw_pair"))
                    tables["intervals"].extend(dict(**pair, **r) for r in metrics)
    for name, rows in tables.items():
        write(out / f"{name}.tsv", rows)
    print(len(groups), "groups,", len(groups) * len(trial.CONTROLS), "controls matched,",
          sum(bool(r["original"]) for g in groups.values() for r in g.values()), "extensions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    report(args.directory, args.source, args.out, args.pilot)
