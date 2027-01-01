"""Exp434. Check a fallback against the online pilots and score unchanged complete motions."""
import argparse
from pathlib import Path

import numpy as np

from robot import leg_trial, paired_question_report as prior, route_fallback_lock as lock
from robot import route_fallback_trial as trial, route_forest_report

SETS = {"ends": trial.ENDS, "inside": trial.INSIDE}


def assign(group, rules):
    from robot import route_fallback

    ref = group["retry"]
    x = np.array([float.fromhex(t) for t in ref["features"].split(",")]) if ref["features"] else None
    for name in (*lock.CONTROLS, *route_fallback.METHODS):
        if name == "reveal" or name not in group:
            continue
        if any(group[name][f] != ref[f] for f in ("schedule", "tick", "leave", "features", "inputs")):
            raise ValueError("different search before delegation")
    for name in route_fallback.METHODS:
        rule = rules[name]
        use, request = rule.decide(x) if x is not None else (False, "")
        source = rule.condition.delegate if use else "retry"
        chosen = group[source]
        answer = str(int(use)) if x is not None else ""
        if request != chosen["request"]:
            raise ValueError("wrong request after handover")
        if name in group:
            actual = group[name]
            if (actual["answer"] != answer or any(actual[k] != chosen[k] for k in chosen
                                                  if k not in ("arm", "answer", "votes", "audit"))):
                raise ValueError("assigned motion differs from online walk")
        group[name] = dict(chosen, arm=name, answer=answer, votes="", source=source)


def collect(directory, out, seeds):
    cases = prior.collect(directory, out, seeds, filename=lock.FROZEN, load=trial.loader(seeds),
                          check=route_forest_report.check, rooms=trial.ROOMS)
    rules = lock.policies(out / lock.FROZEN)
    answers = {}
    for g in cases.values():
        assign(g, rules)
        for name in rules:
            row = g[name]
            if row["inputs"]:
                key = name, row["inputs"]
                value = row["answer"], row["request"], row["path"]
                if answers.setdefault(key, value) != value:
                    raise ValueError("conflicting decisions on identical histories")
    return cases


def assignments(cases):
    from robot import paired_question, route_fallback

    presence = paired_question.QUESTIONS.index("camera_seen_3")
    for (room, layout, seed), group in cases.items():
        ref = group["retry"]
        seen = int(float.fromhex(ref["features"].split(",")[presence])) if ref["features"] else None
        for name in route_fallback.METHODS:
            row = group[name]
            yield dict(seed=seed, room=room, layout=layout, arm=name, source=row["source"], delegated=row["answer"],
                       central_seen=seen, step=int(bool(ref["tick"])), leave=ref["leave"], request=row["request"],
                       path=row["path"], changed_path=int(row["path"] != ref["path"]),
                       changed_motion=int(row["digest"] != ref["digest"]), digest=row["digest"])


def effects(group, arm):
    a, b = group[arm], group["retry"]
    return np.array([int(b["touch"]) - int(a["touch"]), int(a["hit"]) - int(b["hit"]),
                     int(a["clean"]) - int(b["clean"])])


def comparisons(cases, rules, seeds, *, pilot):
    from robot import route_fallback, view_route_trial

    n = len(seeds)
    weights = np.ones((1, n))
    if not pilot:
        rng = np.random.default_rng(434)
        weights = np.vstack((weights, rng.multinomial(n, np.full(n, 1. / n), 10000)))
    for label, rooms in SETS.items():
        floors = {}
        for name in route_fallback.METHODS:
            cells = []
            random = np.zeros((len(weights), 3))
            for room in rooms:
                for stream in view_route_trial.gate.STREAMS:
                    rows = [[cases[room, f"{side}-{stream}", seed] for side in view_route_trial.FLANKS]
                            for seed in seeds]
                    cells.append(weights @ np.array([[effects(g, name) for g in pair] for pair in rows]).sum(axis=1))
                    if name != "floor":
                        continue
                    # Match the handover frequency again within each resampled cell and step bit.
                    for step in (False, True):
                        stats = np.zeros((n, 5))
                        for i, pair in enumerate(rows):
                            for g in pair:
                                ref = g["retry"]
                                if ref["leave"] and bool(ref["tick"]) == step:
                                    stats[i] += [1, int(g[name]["answer"]), *effects(g, rules[name].condition.delegate)]
                        selected = weights @ stats
                        rate = selected[:, 1] / np.maximum(selected[:, 0], 1)
                        random += selected[:, 2:] * rate[:, None]
            floors[name] = np.min(cells, axis=(0, 2))
            if name == "floor":
                vs_random = np.sum(cells, axis=0) - random

        def interval(metric, values):
            limits = (None, None) if pilot else np.percentile(values[1:], [2.5, 97.5])
            return dict(positions=label, metric=metric, estimate=values[0], low=limits[0], high=limits[1])

        yield interval("floor", floors["floor"])
        for name in route_fallback.METHODS[1:]:
            yield interval("floor_minus_" + name, floors["floor"] - floors[name])
        for metric, values in zip(("saved", "hit", "clean"), vs_random.T, strict=True):
            yield interval(metric + "_vs_random", values)


def report(directory, out, archive, *, pilot=False, shards=None):
    leg_trial.controller(directory)
    from robot.mat_replay import write

    path = out / lock.FROZEN
    if path.read_bytes() != archive.read_bytes():
        raise ValueError("not the frozen rules")
    seeds = trial.PILOT if pilot else trial.SEEDS
    if shards:
        prior.merge(directory, out, shards, seeds, filename=lock.FROZEN, audit=collect)
    cases = collect(directory, out, seeds)
    rules = lock.policies(path)
    write(out / "assignments.tsv", list(assignments(cases)))
    write(out / "comparisons.tsv", list(comparisons(cases, rules, seeds, pilot=pilot)))
    for label, rooms in SETS.items():
        folder = out / label
        folder.mkdir(exist_ok=True)
        subset = {k: g for k, g in cases.items() if k[0] in rooms}
        prior.summarize(folder, subset, seeds, rules, "floor", 434, pilot, rooms=rooms)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--shards", nargs="+", type=Path)
    args = parser.parse_args()
    report(args.directory, args.out, args.lock, pilot=args.pilot, shards=args.shards)
