"""Exp424. Lock the warning, the offered replacement and the executed choice separately."""
import argparse
from pathlib import Path

import numpy as np

from robot import default_alarm, leg_trial, protect_choices


def replay(root, out, *, verify):
    from robot import guard_report, rank_routes
    from robot.mat_replay import write

    examples = default_alarm.training(root)
    if verify:
        with np.load(out / "alarm.npz") as z:
            model = dict(z)
        scores = np.stack([default_alarm.predict(model, x) for x in examples["inputs"]])
        np.testing.assert_array_equal(scores, model["scores"])
        clear = examples["reserved"] & np.isposinf(examples["lead"])
        np.testing.assert_array_equal(np.quantile(scores[clear], .8, axis=0, method="higher"), model["cuts"])
    else:
        if out.exists():
            raise FileExistsError(out)
        model = default_alarm.train(examples)
    runs, forecasts, routes = protect_choices.replay(root, root / "exp423", verify=True)
    if not verify:
        out.mkdir(parents=True)
        np.savez_compressed(out / "alarm.npz", **model)
    protect_choices.archive(out / "training.npz", verify, **examples)
    aliases = {}
    for name, (histories, choices, _, _) in runs.items():
        path = out / f"{name}-choices.tsv"
        for key, row in choices.items():
            inputs = rank_routes.replay(histories[key]).inputs
            risk = default_alarm.predict(model, inputs[0])
            decision = default_alarm.decide(risk, model["cuts"], row["protect"], row["average"])
            if aliases.setdefault(inputs.tobytes(), decision) != decision:
                raise ValueError("different warning or replacement on identical evidence")
            row.update(decision)
        if verify:
            for row, locked in zip(choices.values(), guard_report.read(path), strict=True):
                if {k: str(v) for k, v in row.items()} != locked:
                    raise ValueError("different score, warning or action")
        else:
            write(path, list(choices.values()))
        print(name, len(choices), "warnings checked", flush=True)
    if len(aliases) != 1947 or sum(len(r[1]) for r in runs.values()) != 2880:
        raise ValueError("changed evaluation histories")
    return runs, model, routes, forecasts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    leg_trial.controller(args.directory)
    replay(args.directory.parent, args.out, verify=False)
