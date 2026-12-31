"""Exp419. Freeze actions and reachable sets from the delivered histories only."""
import argparse
from pathlib import Path

from robot import leg_trial, shadow_choices


def replay(root, out, *, verify):
    from robot import guard_report, mat_shadow, rank_routes, route_mixture
    from robot.mat_replay import write

    runs = shadow_choices.replay(root, root / "exp418", verify=True)
    models = shadow_choices.experts(root)
    if not verify:
        out.mkdir(parents=True, exist_ok=False)
    aliases = {}
    for name, (histories, decisions) in runs.items():
        path = out / f"{name}-choices.tsv"
        for key, row in decisions.items():
            prefix = histories[key]
            signature = tuple(a.tobytes() for a in prefix)
            design = rank_routes.replay(prefix).inputs
            lane, loose = (models[k](design) for k in mat_shadow.EXPERTS)
            extra = route_mixture.decisions(lane, loose, row["grouped"])
            if signature not in aliases:
                checked, unchecked = route_mixture.reachable(lane, loose)
                route_mixture.grid_check(lane, loose, checked, unchecked)
                aliases[signature] = extra, checked, unchecked
            prior, checked, unchecked = aliases[signature]
            if prior != extra:
                raise ValueError("different mixture decisions on identical reports")
            row.update(extra, checked=checked, unchecked=unchecked)
            for method in (*mat_shadow.EXPERTS, "blend", "half", "flip"):
                if not checked & (1 << rank_routes.MENU.index(row[method])):
                    raise ValueError(f"unreachable choice by {method}")
        if verify:
            for row, locked in zip(decisions.values(), guard_report.read(path), strict=True):
                if {k: str(v) for k, v in row.items()} != locked:
                    raise ValueError("changed mixture decision")
        else:
            write(path, list(decisions.values()))
        print(name, len(histories), "mixture choices", flush=True)
    return runs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    leg_trial.controller(args.directory)
    replay(args.directory.parent, args.out, verify=False)
