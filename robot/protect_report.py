"""Exp423. Score the risk of each change and the outcome of the selected motion."""
import argparse
from pathlib import Path

import numpy as np

from robot import clearance_report, clearance_scores, family_report, gain_report, leg_trial, practice_report
from robot import protect_choices, route_loss, route_support_online, route_support_report

METHODS = (*gain_report.METHODS, *route_loss.RULES)
RISKS = {"new_touch": 0, "lost_clean": 2, "extra_s": 4}


def collect(directory, runs):
    return route_support_report.approaches(directory, runs, METHODS)


def errors(values, forecast, uniform):
    if (len(values) > 1) != (forecast is not None):
        raise ValueError("unmatched loss forecast")
    if forecast is not None:
        actual = route_loss.losses(values)[1:]
        predictions = np.stack((*forecast[1:], uniform))[:, 1:]
        mse = np.mean((predictions - actual)**2, axis=1)
    return {f"{risk}_{method}": None if forecast is None else mse[i, j]
            for i, method in enumerate(route_loss.FORECASTS) for risk, j in RISKS.items()}


def records(root, runs, forecasts, uniform, rooms, originals, sets, transfer, *, methods=METHODS):
    from robot import guard_report, priority_stages

    old = guard_report.read(root / "exp422/menus.tsv")
    visits = gain_report.records(root, runs, rooms, originals, sets, transfer, methods=methods)
    menus = priority_stages.menus(rooms, originals, sets, transfer)
    for row, previous, (source, key, base, paths, group) in zip(visits, old, menus, strict=True):
        if any(("" if row[k] is None else str(row[k])) != v for k, v in previous.items()):
            raise ValueError("changed exp422 motion or switch")
        if row["source"] != source or any(row[k] != v for k, v in base.items()):
            raise ValueError("different approach menu")
        values = route_loss.outcomes([group[row["search"]], *paths])
        ms = -1000 * values[:, -1]
        np.testing.assert_allclose(ms, ms.round(), rtol=0., atol=1e-6)
        yield dict(row, contact_ms=",".join(map(str, ms.round().astype(int))),
                   **errors(values, forecasts[source].get(key), uniform))


def exercise(directory, centre, runs, forecasts, model):
    from robot import return_walk, route_support

    class ProtectScan(route_support.Scan):
        def select(self, scores):
            return route_loss.select(*scores[:2])

    sources = {k: "centre-step" if g["choice"]["reveal"] else "centre" for k, g in centre.items()}
    choices = {k: runs[n][1][k] for k, n in sources.items() if k in runs[n][1]}
    for key in family_report.repeat_keys(choices, "protect", base="ratio"):
        name = sources[key]
        scan = ProtectScan(return_walk.SPEEDS, True, model, "paired")
        _, digest = route_support_online.verified_motion(directory, "centre", key, True, centre[key],
                                                         runs[name][0][key], model, "protect", scan=scan)
        np.testing.assert_array_equal(model(scan.inputs), forecasts[name][key])
        if scan.choice != choices[key]["protect"]:
            raise ValueError("different online comparison")
        print(name, *key, scan.choice, flush=True)
        yield dict(condition=key[0], layout=key[1], seed=key[2], step=int(bool(scan.lateral)), arm=scan.choice,
                   ratio=choices[key]["ratio"], digest=digest)


def report(directory, out, online):
    leg_trial.controller(directory)
    from robot.mat_replay import write

    root = directory.parent
    runs, forecasts, model = protect_choices.replay(root, out, verify=True)
    rooms, originals, sets, transfer = collect(directory, runs)
    rows = list(records(root, runs, forecasts, model.rooms.uniform[1], rooms, originals, sets, transfer))
    if len(rows) != 5120:
        raise ValueError("incomplete evaluation")
    write(out / "menus.tsv", rows)
    metrics = clearance_scores.summarize(rows, seed=423, primary="protect", forecasts=route_loss.FORECASTS,
                                         metrics=RISKS)
    write(out / "forecasts.tsv", list(metrics))
    pairs = [(prefix + m, base) for prefix, base in (("", "spinhold"), ("reveal-", "reveal"))
             for m in (*route_loss.RULES, "ratio", "gain")]
    write(out / "replacements.tsv", list(clearance_report.changes(sets, pairs)))
    practice_report.summaries(out, rooms, sets, transfer, controls=gain_report.METHODS,
                              candidates=route_loss.RULES, primary="protect", seed=423, previous=root / "exp422")
    if online:
        write(out / "online.tsv", list(exercise(directory, rooms["centre"], runs, forecasts, model)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--online", action="store_true", help="repeat eight Protect motions in MuJoCo")
    args = parser.parse_args()
    report(args.directory, args.out, args.online)
