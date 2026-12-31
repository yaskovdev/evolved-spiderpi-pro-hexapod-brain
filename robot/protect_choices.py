"""Exp423. Lock individual outcomes, relative risks and decisions before scoring."""
import argparse
from pathlib import Path

import numpy as np

from robot import bank_choices, gain_choices, leg_trial, outcome_bank, route_loss


def archive(path, verify, **values):
    if verify:
        with np.load(path) as z:
            if set(z.files) != values.keys():
                raise ValueError("different forecast fields")
            for k, v in values.items():
                np.testing.assert_array_equal(z[k], v, err_msg=k)
    else:
        np.savez_compressed(path, **values)


class Predictor:
    def __init__(self, root, tables):
        self.bank = outcome_bank.load(root, root / "exp421")
        self.rooms = route_loss.Situations(tables)

    def __call__(self, inputs):
        return self.rooms.forecast(self.bank.weights(self.bank.query(inputs)))


def replay(root, out, *, verify):
    from robot import guard_report, rank_routes
    from robot.mat_replay import write

    keys, tables = route_loss.training(root)
    model = Predictor(root, tables)
    runs = gain_choices.replay(root, root / "exp422", verify=True)
    if not verify:
        out.mkdir(parents=True, exist_ok=False)
    archive(out / "training.npz", verify, keys=keys, menu=rank_routes.MENU, targets=route_loss.TARGETS, tables=tables)
    forecasts, aliases = {}, {}
    for name, (histories, decisions, scores, _) in runs.items():
        path = out / f"{name}-choices.tsv"
        batch = forecasts[name] = {}
        for key, row in decisions.items():
            inputs = rank_routes.replay(histories[key]).inputs
            values = batch[key] = model(inputs)
            choices = route_loss.choices(values, model.rooms.uniform)
            previous, old_choices = aliases.setdefault(inputs.tobytes(), (values, choices))
            np.testing.assert_array_equal(previous, values)
            if choices != old_choices:
                raise ValueError("different choices given identical evidence")
            if np.any(values[0, :, :4] + 1e-12 < scores[key][bank_choices.FORECASTS.index("ratio")]):
                raise ValueError("individual expectation below the minimum across flanks")
            row.update(choices)
        archive(out / f"{name}-risks.npz", verify, keys=list(batch), fields=("mean", "paired", "apart"),
                targets=route_loss.TARGETS, menu=rank_routes.MENU, risks=np.stack(list(batch.values())))
        if verify:
            for row, locked in zip(decisions.values(), guard_report.read(path), strict=True):
                if {k: str(v) for k, v in row.items()} != locked:
                    raise ValueError("changed risk decision")
        else:
            write(path, list(decisions.values()))
        print(name, len(batch), "forecasts", flush=True)
    if len(aliases) != 1947 or sum(map(len, forecasts.values())) != 2880:
        raise ValueError("changed input histories")
    return runs, forecasts, model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    leg_trial.controller(args.directory)
    replay(args.directory.parent, args.out, verify=False)
