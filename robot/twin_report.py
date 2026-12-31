"""Exp399. Choose on the recorded measurements before opening either test ledger."""
import argparse
from collections import defaultdict
from functools import partial
import math
from operator import getitem
from pathlib import Path

from robot import clutter_film, clutter_report, early_report, flank_report, frozen_sweep_report, leg_trial
from robot import rank_choices, rank_report, rank_trial, shared_trial, twin_fit

BASES = (*shared_trial.early_trial.prior.CONTROLS, *shared_trial.gate.WIDE)
ARMS = (*BASES, *twin_fit.METHODS)
CONTRASTS = [("twin", base) for base in ARMS if base != "twin"]


def summarize(out, name, sets, metrics, *, arms=ARMS, seed=399, contrasts=CONTRASTS, show=twin_fit.STUDENTS):
    from robot import width_pair_report
    from robot.mat_replay import write

    totals = list(flank_report.totals(sets, metrics, arms=arms))
    changes = list(width_pair_report.intervals(sets, seed=seed, contrasts=contrasts, metrics=metrics))
    write(out / f"{name}.tsv", totals)
    write(out / f"{name}-intervals.tsv", changes)
    for r in totals:
        if r["layout"] in ("busy", "all", "paired") and r["arm"] in ("spinhold", "cross", *show):
            print(r["condition"], r["layout"], r["arm"], *(int(r[k]) for k in metrics[:5]))


def controls(path, sets, metrics, methods):
    from robot import guard_report

    controls = (*BASES, "rank") if "rank" in methods else BASES
    expected = {(*key, arm) for key in sets for arm in controls}
    for r in guard_report.read(path):
        key = r["condition"], r["layout"]
        if key not in sets or r["arm"] not in controls:
            continue
        expected.remove((*key, r["arm"]))
        batch = sets[key]
        if len(batch) != int(r["n"]):
            raise ValueError("changed control population")
        for k in metrics:
            value = sum(float(g[r["arm"]][k]) for g in batch)
            if not math.isclose(float(r[k]), value, rel_tol=0., abs_tol=1e-9):
                raise ValueError(f"changed control: {key} {r['arm']} {k}")
    if expected:
        raise ValueError("missing controls")


def gate_groups(source, histories, decisions, *, pilot=False, methods=twin_fit.METHODS):
    groups = early_report.index(source, schedule=partial(shared_trial.keys, pilot), draw=shared_trial.gate.draw)
    frozen_sweep_report.join(source, groups, extras=shared_trial.gate.WIDE)
    rank_report.assign(groups, decisions, methods=methods)
    _, sets, paired, details = flank_report.paired_sets(groups, histories, (*BASES, *methods), methods, getitem)
    controls(source / "summary.tsv", sets, flank_report.METRICS, methods)
    return groups, sets, paired, details


def repeat_keys(decisions, count=8):
    """Exercise different seeds, giving changed choices priority, never selecting by outcome."""
    seen = set()
    for key, row in sorted(decisions.items(), key=lambda item: item[1]["twin"] == "spinhold"):
        if key[2] in seen:
            continue
        yield key
        seen.add(key[2])
        if len(seen) == count:
            return
    raise ValueError("not enough different gate draws")


def exercise(directory, out, histories, decisions, groups, model, *, method="twin", keys=None, checked=True,
             sides=False, draw=shared_trial.gate.draw):
    from robot import rank_routes

    scene = partial(shared_trial.gate.scene, directory=directory, sample=draw)
    walk = partial(shared_trial.walk, draw=draw)
    for key in repeat_keys(decisions) if keys is None else keys:
        digest = groups[key]["spinhold"]["audit"]["motion_sha256"]
        clutter_film.restore(directory, out, key, digest, walk=walk)
        inputs = rank_routes.replay(histories[key], sides=sides).inputs
        choice = decisions[key][method]
        changed = rank_choices.online(directory, out, key, model, choice, inputs, make_scene=scene,
                                      checked=checked, sides=sides)
        if changed != bool(groups[key][method]["audit"]["change_tick"]):
            raise ValueError("changed command in replay")
        yield dict(condition=key[0], layout=key[1], seed=key[2], arm=choice,
                   changed=int(changed), motion_sha256=digest)


def gates(directory, source, out, histories, decisions, predictor, online):
    from robot.mat_replay import write

    groups, sets, paired, details = gate_groups(source, histories, decisions)
    if online:
        write(out / "online.tsv", list(exercise(directory, out, histories, decisions, groups, predictor)))
    flows = []
    for (condition, layout), batch in sets.items():
        for arm, base in CONTRASTS:
            counts = flank_report.flows(batch, arm, base)
            flows.append(dict(condition=condition, layout=layout, arm=arm, base=base,
                              choices=sum(g[arm]["arm"] != g[base]["arm"] for g in batch), **counts))
    write(out / "flows.tsv", flows)
    write(out / "flanks.tsv", details)
    summarize(out, "summary", sets, flank_report.METRICS)
    summarize(out, "joint", paired, flank_report.PAIRED)


def transfer_sets(source, decisions, *, methods=twin_fit.METHODS, extras=shared_trial.gate.WIDE):
    groups = rank_trial.index(source, "test")
    frozen_sweep_report.join(source, groups, extras=extras)
    rank_report.assign(groups, decisions, methods=methods)
    sets = defaultdict(list)
    for (condition, layout, _), group in groups.items():
        for shape in ("all", layout.split("-")[-1]):
            sets[condition.split("-")[-1], shape].append(group)
    controls(source.parent / "test-summary.tsv", sets, frozen_sweep_report.METRICS, methods)
    return sets


def transfer(source, out, decisions):
    sets = transfer_sets(source, decisions)
    summarize(out, "transfer", sets, frozen_sweep_report.METRICS)


def main(directory, out, replay, online):
    leg_trial.controller(directory)
    root = directory.parent
    models = twin_fit.predictors(root, out)
    for name, source in (("gate", root / "exp397"), ("old", root / "exp360/test")):
        histories, choices = clutter_report.choices(directory, source, out, name, verify=not replay, models=models)
        print(name, len(choices), "departures", flush=True)
        if not replay:
            if name == "gate":
                gates(directory, source, out, histories, choices, models["twin"], online)
            else:
                transfer(source, out, choices)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297 alongside exp360, exp390 and exp397")
    parser.add_argument("out", type=Path, help="exp399 with frozen students")
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--replay", action="store_true", help="seal choices without outcomes")
    flags.add_argument("--online", action="store_true", help="also verify in closed loop")
    args = parser.parse_args()
    main(args.directory, args.out, args.replay, args.online)
