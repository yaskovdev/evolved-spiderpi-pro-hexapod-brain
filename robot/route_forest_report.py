"""Exp431. Check decisions and leaf votes before scoring complete matched draws."""
import argparse
from pathlib import Path

import numpy as np

from robot import leg_trial, paired_question_report as prior, route_forest_lock, route_forest_trial as trial


def check(row, rule, checks, answers):
    from robot import paired_question as policy, route_forest

    x = None
    if bool(row["features"]) != bool(row["inputs"]):
        raise ValueError("features outside a departure")
    if row["features"]:
        x = np.array([float.fromhex(v) for v in row["features"].split(",")])
        if (x.shape != (len(policy.QUESTIONS),) or not np.isfinite(x).all()
                or x[0] != bool(checks) or x[1] != bool(row["tick"])):
            raise ValueError("wrong departure features")
    prior.check_decision(row, rule, checks, answers, features=x)
    votes = ""
    if x is not None and isinstance(rule, route_forest.Rule):
        totals, _ = rule.forest.leaves(x)
        request = policy.ROUTES.index(row["request"])
        votes = str(sum(max(range(len(leaf)), key=lambda i: tuple(leaf[i])) == request for leaf in totals))
    if row["votes"] != votes:
        raise ValueError("wrong vote count")


def collect(directory, out, seeds):
    cases = prior.collect(directory, out, seeds, filename=trial.FROZEN, load=route_forest_lock.policies, check=check)
    for g in cases.values():
        ref = g["retry"]
        for arm, row in g.items():
            if arm == "offers" or "features" not in row or arm == "reveal":
                continue
            if any(row[k] != ref[k] for k in ("schedule", "tick", "leave", "inputs", "features")):
                raise ValueError("different search or departure")
    return cases


def support(cases, seeds, rules):
    from robot import view_route_trial

    for seed in seeds:
        for room in view_route_trial.ROOMS:
            for stream in view_route_trial.gate.STREAMS:
                pair = [cases[room, f"{side}-{stream}", seed] for side in view_route_trial.FLANKS]
                for arm in rules:
                    a, b = (g[arm] for g in pair)
                    both = bool(a["inputs"] and b["inputs"])
                    clean, baseline = (int(pair[0][k]["clean"]) * int(pair[1][k]["clean"]) for k in (arm, "vote"))
                    zero = sum(g[arm]["votes"] == "0" for g in pair)
                    yield dict(seed=seed, room=room, stream=stream, arm=arm, both=int(both),
                               requests_differ=int(both and a["request"] != b["request"]),
                               paths_differ=int(both and a["path"] != b["path"]), zero=zero,
                               gained=int(clean > baseline), lost=int(clean < baseline),
                               gained_without_vote=int(clean > baseline and zero > 0))


def report(directory, out, lock, *, pilot=False, shards=None):
    leg_trial.controller(directory)
    from robot.mat_replay import write

    path = out / trial.FROZEN
    if path.read_bytes() != lock.read_bytes():
        raise ValueError("different from the frozen forest")
    seeds = trial.PILOT if pilot else trial.SEEDS
    if shards:
        prior.merge(directory, out, shards, seeds, filename=trial.FROZEN, audit=collect)
    cases = collect(directory, out, seeds)
    rules = route_forest_lock.policies(path)
    write(out / "support.tsv", list(support(cases, seeds, rules)))
    prior.summarize(out, cases, seeds, rules, "forest", 431, pilot)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--shards", nargs="+", type=Path)
    args = parser.parse_args()
    report(args.directory, args.out, args.lock, pilot=args.pilot, shards=args.shards)
