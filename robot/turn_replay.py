"""Exp389. Choose from compact observations alone, then check against actual online turns."""
import argparse
from pathlib import Path

import numpy as np

from robot import early_trial, leg_trial, mirror_trial, rank_trial, transport_trial, turn_data, turn_fit


def predictors(out):
    from robot import turn_choice

    with np.load(out / "models.npz") as data:
        return {m: turn_fit.Predictor(data, m) for m in turn_choice.METHODS}


def choices(source, out, models):
    from robot import post_pair_report, return_body, turn_choice

    histories = post_pair_report.load(source / "histories.npz")
    windows = turn_data.load(out / "test-turns.npz")
    rows, inputs, scores = {}, [], []
    for k, features in turn_data.replay(histories, windows, "test"):
        condition, layout, seed, first = k
        key = k[:3]
        if key in rows:
            raise ValueError("more than one offered turn")
        elapsed = windows[k][0]
        tick = (len(histories[key][1]) + elapsed) * return_body.HZ
        row = rows[key] = dict(condition=condition, layout=layout, seed=seed, first=first, turn=tick)
        values = []
        for m in turn_choice.METHODS:
            pair = models[m](features[m])
            values.append(pair)
            row[m] = turn_choice.PAIRS[first][turn_choice.select(pair)]
        inputs.append(features["update"])
        scores.append(values)
    if len(rows) != len(windows):
        raise ValueError("unmatched turn observations")
    return rows, np.stack(inputs), np.stack(scores)


def online(directory, source, key, model, method, row, inputs):
    make = leg_trial.controller(directory)
    from robot import return_body, return_walk, turn_choice

    delays, _ = transport_trial.clocks(transport_trial.ages(directory), key[2], "mid", seconds=early_trial.SECONDS)
    scan = turn_choice.Approach(return_walk.SPEEDS, method, model)
    _, trace = early_trial.prior.motion(make, key, delays, "spinhold", None, make_scene=rank_trial.scene,
                                        seconds=early_trial.SECONDS, scan=scan, observe=scan.reports.append)
    arm = "spinhold"
    if row is None:
        if scan.turn is not None:
            raise ValueError("unexpected online offer")
    else:
        if (scan.original != row["first"] or scan.turn is None or (scan.turn + 1) * return_body.HZ != row["turn"]
                or turn_choice.PAIRS[scan.original][scan.selected] != row[method]):
            raise ValueError("online turn differs")
        np.testing.assert_array_equal(scan.offer["update"], inputs)
        arm = row[method]
    with np.load(source / mirror_trial.filename(key)) as z:
        for name, value in trace.items():
            np.testing.assert_array_equal(z[f"{arm}_{name}"], value, err_msg=name)
        changed = not np.array_equal(trace["action"], z["spinhold_action"])
    return dict(condition=key[0], layout=key[1], seed=key[2], method=method, arm=arm, changed=int(changed))


def exercise(directory, source, rows, x, models):
    from robot import turn_choice

    inputs = dict(zip(rows, x, strict=True))
    cases = []
    for shape in ("chair", "gate"):
        for mode in rank_trial.omit_trial.MODES:
            keys = [k for k in rank_trial.keys("test") if k[1].endswith(shape) and k[0] == "view-mid-" + mode]
            for method in turn_choice.METHODS:
                for route in ("hold", "taper"):
                    match = next((k for k in keys if k in rows and rows[k][method].startswith(route)), None)
                    if match:
                        cases.append((match, method))
            cases.append((next(k for k in keys if k not in rows), "update"))
    if len({key for key, method in cases if method == "update"}) < 12:
        raise ValueError("too few distinct online starts")
    for key, method in cases:
        yield online(directory, source, key, models[method], method, rows.get(key), inputs.get(key))


def run(directory, source, out, verify):
    leg_trial.controller(directory)
    from robot.mat_replay import write

    models = predictors(out)
    rows, x, scores = choices(source, out, models)
    write(out / "choices.tsv", list(rows.values()))
    np.savez_compressed(out / "scores.npz", keys=list(rows), inputs=x, scores=scores)
    print(len(rows), "offers", {m: sum(r[m].startswith("hold") for r in rows.values()) for m in models}, flush=True)
    if verify:
        cases = list(exercise(directory, source, rows, x, models))
        write(out / "online.tsv", cases)
        print(len(cases), "whole traces matched,", sum(r["changed"] for r in cases), "changed from SpinHold")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297, alongside exp347 for online verification")
    parser.add_argument("source", type=Path, help="exp360/test")
    parser.add_argument("out", type=Path)
    parser.add_argument("--online", action="store_true")
    args = parser.parse_args()
    run(args.directory, args.source, args.out, args.online)
