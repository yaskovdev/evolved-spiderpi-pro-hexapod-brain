"""Exp420. Freeze all four recommendations from the delivered histories before scoring."""
import argparse
from pathlib import Path

from robot import leg_trial, practice_fit as fit, shadow_choices


def replay(root, out, *, verify):
    from robot import guard_report, rank_routes
    from robot.mat_replay import write

    runs = shadow_choices.replay(root, root / "exp418", verify=True)
    models = fit.predictors(out)
    aliases = {}
    for name, (histories, decisions) in runs.items():
        path = out / f"{name}-choices.tsv"
        for k, row in decisions.items():
            inputs = rank_routes.replay(histories[k]).inputs
            choices = {m: rank_routes.select(model(inputs)) for m, model in models.items()}
            if aliases.setdefault(inputs.tobytes(), choices) != choices:
                raise ValueError("different recommendations on identical model inputs")
            row.update(choices)
        if verify:
            for r, old in zip(decisions.values(), guard_report.read(path), strict=True):
                if {k: str(v) for k, v in r.items()} != old:
                    raise ValueError("changed training comparison choice")
        else:
            if path.exists():
                raise FileExistsError(path)
            write(path, list(decisions.values()))
    print(len(aliases), "distinct menus of delivered inputs", flush=True)
    return runs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297 alongside exp418 and its input histories")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    leg_trial.controller(args.directory)
    replay(args.directory.parent, args.out, verify=False)
