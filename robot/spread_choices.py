"""Exp375. Veto a proposed change from the spread of paired scores, before opening the outcomes."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from robot import decoy_trial, leg_trial, rank_choices, rank_fit, rank_trial

FROZEN = "e382f990c2de1ac6fc83cbf0db6c98b8e27b3848c28905db954cdcd0c1efb329"
VETOES = ("spread", "all")


def gate(members, rule):
    from robot import rank_routes

    if rule not in VETOES or members.shape != (len(rank_fit.SEEDS), len(rank_routes.MENU), 4):
        raise ValueError("expected one score per training seed, route and outcome")
    proposal = rank_routes.select(members.mean(axis=0))
    index = rank_routes.MENU.index(proposal)
    delta = members[:, index] - members[:, 0]
    # Only Rank's proposal can beat the baseline. Its runner-up cannot replace a vetoed path.
    scores = np.zeros_like(members[0], dtype=float)
    scores[index] = delta.mean(axis=0) - delta.std(axis=0) if rule == "spread" else delta.min(axis=0)
    return scores


def sources(root, pilot):
    if pilot:
        return root / "exp360-pilot", root / "exp374-pilot"
    return root / "exp360/test", root / "exp374"


def histories(root, pilot):
    from robot import post_pair_report

    test, rooms = sources(root, pilot)
    ranked = post_pair_report.load(test / "histories.npz")
    twins = post_pair_report.load(rooms / "histories.npz")
    if not (ranked.keys() <= set(rank_trial.keys("pilot" if pilot else "test"))
            and twins.keys() <= set(decoy_trial.keys(pilot))):
        raise ValueError("unexpected input schedule")
    return {k: h for k, h in ranked.items() if not k[1].endswith("scatter")} | {
        k: h for k, h in twins.items() if decoy_trial.alternatives(k)}


def models(root):
    source = root / "exp360"
    if sha256((source / "models.npz").read_bytes()).hexdigest() != FROZEN:
        raise ValueError("not the frozen Scatter models")
    return rank_choices.predictors(source)


def choose(prefixes, predictors):
    from robot import rank_routes

    rows, features, scores = rank_choices.choose(prefixes, predictors)
    for row, x, values in zip(rows, features, scores, strict=True):
        members = predictors["rank"].members(x)
        np.testing.assert_array_equal(members.mean(axis=0), values[rank_fit.METHODS.index("rank")])
        for rule in VETOES:
            row[rule] = rank_routes.select(gate(members, rule))
            if row[rule] not in (row["rank"], "spinhold"):
                raise ValueError("a veto cannot propose another route")
    return rows, features


def examples(rows):
    seen = {}
    for i, row in enumerate(rows):
        family = row["layout"].split("-")[-1]
        draws = seen.setdefault(family, set())
        if row["rank"] != row["spread"] and row["seed"] not in draws and len(draws) < 2:
            draws.add(row["seed"])
            yield i


def exercise(directory, root, rows, features, predict, pilot):
    from robot import region_report

    test, rooms = sources(root, pilot)

    def guarded(x):
        return gate(predict.members(x), "spread")

    for i in examples(rows):
        row = rows[i]
        key = region_report.key(row)
        twin = decoy_trial.alternatives(key)
        changed = rank_choices.online(directory, rooms if twin else test, key, guarded, row["spread"], features[i],
                                      make_scene=decoy_trial.scene if twin else rank_trial.scene)
        if changed:
            raise ValueError("a veto changed SpinHold's command")
        yield row


def main(directory, out, pilot, online):
    leg_trial.controller(directory)
    from robot.mat_replay import write

    root = out.parent
    predictors = models(root)
    rows, x = choose(histories(root, pilot), predictors)
    out.mkdir(exist_ok=True, parents=True)
    write(out / "choices.tsv", rows)
    print(len(rows), "choices from prefixes only", flush=True)
    if online:
        checked = list(exercise(directory, root, rows, x, predictors["rank"], pilot))
        if checked:
            write(out / "online.tsv", checked)
        print(len(checked), "vetoes checked online", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297")
    parser.add_argument("out", type=Path, help="alongside exp360 and exp374")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--online", action="store_true")
    args = parser.parse_args()
    main(args.directory, args.out, args.pilot, args.online)
