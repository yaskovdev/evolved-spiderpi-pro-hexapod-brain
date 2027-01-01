"""Exp459. Count matched outcomes and resample whole rooms, keeping both moves together."""
import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np

from robot import chair_trial as trial

COUNTS = ("touch", "hit", "clean", "any_load", "any_clean")
METRICS = (*COUNTS, "contact_s")
POLICIES = tuple((e, a) for e, arms in trial.VARIANTS.items() for a in arms)


def collect(directory, shards, seeds, *, validate=trial.check, joint_variants=()):
    from robot import chair_room, echo_clock, guard_report, leg_report

    batches = {s: [] for s in seeds}
    for shard in shards:
        for r in guard_report.read(shard / "motions.tsv"):
            batches[int(r["seed"])].append(r)
    groups = {}
    for seed, rows in batches.items():
        groups[seed] = validate(rows, seed)
        tape = trial.clocks(directory, seed)
        layouts = {}
        start = chair_room.Furniture(seed, "open").start
        for name in chair_room.LAYOUTS:
            f = chair_room.Furniture(seed, name)
            straight, bypass = f.gaps()
            if f.start != start or (straight >= chair_room.RADIUS) != (name == "open"):
                raise ValueError("changed start or unexpected straight-line clearance")
            layouts[name] = trial.inputs(f, seed, name, tape), straight, bypass
        for r in rows:
            name, stream, delay, e, a, budget = (r[k] for k in ("layout", "stream", "delays",
                                                                "estimate", "arm", "budget"))
            stop = r["stop"]
            ticks, mark = int(r["ticks"]), int(r["mark_tick"] or 0)
            limit = (trial.deadline.SHORT if budget == "short" else trial.deadline.FINISH) * echo_clock.HZ
            load = int(r["walking_ms"]) + int(r["lowering_ms"]) > 0
            hit = stop == "rest" and float(r["loaded"]) >= .5
            touch = bool(r["first_s"])
            ref = groups[seed][name, stream, delay, "copy", "joint" if a in joint_variants else a][budget]
            hashes, straight, bypass = layouts[name]
            counts = touch, hit, hit and not touch, load, load and not touch
            if ((r["layout_hash"], r["noise_hash"]) != hashes or abs(float(r["straight"]) - straight) > 1e-12
                    or abs(float(r["bypass"]) - bypass) > 1e-12
                    or r["walk"] != start["walk"] or float(r["distance"]) != start["dx"]
                    or float(r["heading"]) != np.radians(start["heading"]) or r["condition"] != trial.grid.CONDITION
                    or stop not in (*leg_report.STOPS, "edge") or (a == "still") != (stop == "still")
                    or not 0 <= mark <= min(ticks, trial.deadline.SHORT * echo_clock.HZ) or ticks > limit
                    or stop in ("still", "timeout") and ticks != limit or bool(mark) != int(r["confirmed"])
                    or bool(r["event"]) and (delay != "hold" or int(r["event"]) > ticks)
                    or a == "still" and (load or touch) or touch != bool(r["obstacle"])
                    or touch != (float(r["contact_s"]) > 0.) or hit and not load
                    or tuple(int(r[k]) for k in COUNTS) != counts
                    or len(r["digest"]) != 64 or len(r["physical"]) != 64
                    or bool(r["first_move"]) != (r["physical"] != ref["physical"])
                    or bool(r["first_request"]) != bool(r["first_due"])
                    or r["first_move"] and not int(r["first_request"]) <= int(r["first_due"]) <= int(r["first_move"])):
                raise ValueError(f"unmatched score: {seed} {name} {stream} {delay} {e} {a} {budget}")
    return groups


def bootstrap(seeds, seed=459):
    rng = np.random.default_rng(seed)
    weights = np.zeros((10000, len(seeds)))
    for side in (0, 1):
        mask = np.asarray(seeds) % 2 == side
        n = mask.sum()
        weights[:, mask] = rng.multinomial(n, np.full(n, 1. / n), size=len(weights))
    return weights


def comparisons():
    for a in ("joint", "spinhold"):
        for other in ("still", "stock", "slow", "region"):
            yield ("copy", other), ("copy", a)
        for estimate in ("prior", "intent"):
            yield (estimate, a), ("copy", a)
    yield ("copy", "joint"), ("copy", "spinhold")


def totals(rows):
    from robot import phase_report

    t = phase_report.totals(rows)
    t.update(extended=sum(bool(r["original"]) for r in rows),
             changed=sum(bool(r["first_move"]) for r in rows))
    return t


def sides(left, right):
    a = np.array([int(r["clean"]) for r in left], bool)
    b = np.array([int(r["clean"]) for r in right], bool)
    return np.column_stack((a & b, ~a & ~b)).astype(int)


def intervals(info, names, delta, weights):
    lo, hi = np.percentile(weights @ delta, [2.5, 97.5], axis=0)
    for i, name in enumerate(names):
        yield dict(info, metric=name, net=delta[:, i].sum(), low=lo[i], high=hi[i])


def contrast(tables, info, before, after, weights, extra=()):
    from robot import delivery_report

    batch = [{"a": a, "b": b} for a, b in zip(before, after, strict=True)]
    moves = delivery_report.transitions(batch, "b", "a")
    for key in extra:
        moves["gained_" + key] = sum(int(g["b"][key]) > int(g["a"][key]) for g in batch)
        moves["lost_" + key] = sum(int(g["b"][key]) < int(g["a"][key]) for g in batch)
    rec = dict(info, **moves,
               changed=sum(g["a"]["physical"] != g["b"]["physical"] for g in batch),
               clean_to_touch=sum(int(g["a"]["clean"]) and int(g["b"]["touch"]) for g in batch),
               touch_to_clean=sum(int(g["a"]["touch"]) and int(g["b"]["clean"]) for g in batch))
    tables["transitions"].append(rec)
    if weights is not None:
        metrics = (*METRICS, *extra)
        delta = np.array([[float(b[k]) - float(a[k]) for k in metrics]
                          for a, b in zip(before, after, strict=True)])
        # Rows are ordered by layout, then by seed. Both moved sides belong to the same draw.
        delta = delta.reshape(-1, weights.shape[1], len(metrics)).sum(axis=0)
        tables["intervals"].extend(intervals(info, metrics, delta, weights))


def summarize(tables, groups, seeds, weights, stream, delay, budget, facing, *,
              policies=POLICIES, contrasts=comparisons, extra=()):
    from robot import chair_room

    info = dict(stream=stream, delays=delay, budget=budget, facing=facing)
    panels, joint = {}, {}
    for policy in policies:
        frames = {layout: [groups[s][layout, stream, delay, *policy][budget] for s in seeds]
                  for layout in chair_room.LAYOUTS}
        frames["moved"] = frames["left"] + frames["right"]
        panels[policy] = frames
        label = "-".join(policy)
        for layout, rows in frames.items():
            counts = {k: sum(int(r[k]) for r in rows) for k in extra}
            tables["summary"].append(dict(info, layout=layout, policy=label, **totals(rows), **counts))
        joint[policy] = sides(frames["left"], frames["right"])
        both, neither = joint[policy].sum(axis=0)
        tables["pairs"].append(dict(info, policy=label, n=len(seeds), both=both, neither=neither,
                                    one=len(seeds) - both - neither))
        for moved in ("left", "right"):
            key = dict(info, layout=moved, base="open-" + label, policy=label)
            contrast(tables, key, frames["open"], frames[moved], weights, extra)
    for a, b in contrasts():
        pair = dict(info, base="-".join(a), policy="-".join(b))
        for layout in panels[a]:
            contrast(tables, dict(pair, layout=layout), panels[a][layout], panels[b][layout], weights, extra)
        if weights is not None:
            tables["intervals"].extend(intervals(dict(pair, layout="pairs"), ("both", "neither"),
                                                 joint[b] - joint[a], weights))


def export(out, groups, seeds, weights, *, delays=trial.command_feedback.DELAYS, **options):
    from robot.mat_replay import write

    tables = defaultdict(list)
    for stream, delay, budget in product(trial.STREAMS, delays, trial.BUDGETS):
        for facing, subset in (("all", seeds), ("ahead", seeds[::2]), ("away", seeds[1::2])):
            summarize(tables, groups, subset, weights if facing == "all" else None, stream, delay, budget, facing,
                      **options)
    out.mkdir(exist_ok=True, parents=True)
    rows = [r for group in groups.values() for pair in group.values() for key, r in pair.items() if key == r["budget"]]
    write(out / "motions.tsv", rows)
    for name, records in tables.items():
        write(out / f"{name}.tsv", records)
    print(len(groups), "triples,", len(rows), "walks including extensions")
    for r in tables["summary"]:
        if (r["layout"], r["stream"], r["delays"], r["budget"], r["facing"]) == (
                "moved", "block", "ordinary", "finish", "all"):
            print(r["policy"], *(f"{k}={r[k]}" for k in (*METRICS, *options.get("extra", ()))))


def report(directory, out, shards, pilot):
    trial.base.calibrated(directory)
    seeds = trial.PILOT if pilot else trial.SEEDS
    groups = collect(directory, shards, seeds)
    export(out, groups, seeds, None if pilot else bootstrap(seeds))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("shards", type=Path, nargs="+")
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    report(args.directory, args.out, args.shards, args.pilot)
