"""Exp360. Choose from the stored prefixes alone, then check against closed-loop execution."""
import argparse
from pathlib import Path

import numpy as np

from robot import early_trial, leg_trial, mirror_trial, rank_fit, rank_trial, transport_trial


def choose(histories, predictors, *, methods=rank_fit.METHODS, sides=False):
    from robot import rank_routes

    rows, inputs, scores = [], [], []
    for (condition, layout, seed), history in histories.items():
        scan = rank_routes.replay(history, sides=sides)
        values = np.stack([predictors[m](scan.inputs) for m in methods])
        choices = {m: rank_routes.select(v) for m, v in zip(methods, values, strict=True)}
        rows.append(dict(condition=condition, layout=layout, seed=seed, goal=scan.goal, bend=scan.original, **choices))
        inputs.append(scan.inputs)
        scores.append(values)
    return rows, np.stack(inputs), np.stack(scores)


def online(directory, out, key, predict, choice, inputs, *, make_scene=rank_trial.scene, checked=True, sides=False):
    make = leg_trial.controller(directory)
    from robot import rank_routes, return_walk

    delays, _ = transport_trial.clocks(transport_trial.ages(directory), key[-1], "mid", seconds=early_trial.SECONDS)
    scan = rank_routes.Scan(return_walk.SPEEDS, predict, checked=checked, sides=sides)
    _, trace = early_trial.prior.motion(make, key, delays, "spinhold", None, make_scene=make_scene,
                                        seconds=early_trial.SECONDS, scan=scan)
    if scan.choice != choice:
        raise ValueError("different live choice")
    np.testing.assert_array_equal(scan.inputs, inputs)
    with np.load(out / mirror_trial.filename(key)) as z:
        for field, actual in trace.items():
            np.testing.assert_array_equal(z[f"{choice}_{field}"], actual, err_msg=field)
        return not np.array_equal(trace["action"][:, :3], z["spinhold_action"][:, :3])


def exercise(directory, out, rows, inputs, predictors):
    checked = []
    for shape in ("chair", "gate"):
        for method, needed in (("rank", 6), ("point", 1), ("plan", 1)):
            seen = set()
            for r, x in zip(rows, inputs, strict=True):
                if r["seed"] in seen or not r["layout"].endswith(shape) or r[method] == "spinhold":
                    continue
                key = r["condition"], r["layout"], r["seed"]
                changed = online(directory, out, key, predictors[method], r[method], x)
                checked.append(dict(**r, method=method, changed=int(changed)))
                print(*key, method, r[method], "different commands:", changed, flush=True)
                if changed:
                    seen.add(r["seed"])
                if len(seen) == needed:
                    break
    return checked


def predictors(out):
    with np.load(out / "models.npz") as data:
        return {m: rank_fit.Predictor(data, m) for m in rank_fit.METHODS}


def main(directory, out, verify):
    leg_trial.controller(directory)
    from robot import post_pair_report, rank_routes
    from robot.mat_replay import write

    models = predictors(out)
    for name, source in (("test", out / "test"), ("challenge", out.parent / "exp359")):
        histories = post_pair_report.load(source / "histories.npz")
        rows, x, scores = choose(histories, models)
        write(out / f"{name}-choices.tsv", rows)
        np.savez_compressed(out / f"{name}-scores.npz", keys=list(histories), inputs=x, scores=scores,
                            methods=rank_fit.METHODS, menu=rank_routes.MENU, targets=rank_routes.TARGETS)
        print(name, len(rows), "departures", flush=True)
        if verify and name == "test":
            checked = exercise(directory, source, rows, x, models)
            if checked:
                write(out / "online.tsv", checked)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297")
    parser.add_argument("out", type=Path, help="exp360 alongside exp359")
    parser.add_argument("--online", action="store_true", help="walk a subset again in MuJoCo using the predictors")
    args = parser.parse_args()
    main(args.directory, args.out, args.online)
