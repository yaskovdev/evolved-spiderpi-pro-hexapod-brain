"""Exp381. Give all controllers 96 seconds in the two Pinch rooms and the two Twin rooms."""
import argparse
from functools import partial
from pathlib import Path

import numpy as np

from robot import decoy_trial, early_audit, early_report, early_trial, leg_trial, mirror_trial

SECONDS = 96
PATHS = ("wide+84", "wide-84")
ARMS = (*decoy_trial.CONTROLS, *PATHS)
PILOT = (3560008, 3560011, 3560012, 3740000, 3740001, 3740009)


def keys(pilot=False):
    for key in early_trial.keys():
        if not pilot or key[2] in PILOT:
            yield key
    for key in decoy_trial.keys():
        if key[1].endswith("-twin") and (not pilot or key[2] in PILOT):
            yield key


def source(layout):
    return "exp374" if layout.endswith("-twin") else "exp359"


def draw(seed, layout):
    module = decoy_trial if layout.endswith("-twin") else early_trial.prior
    return module.draw(seed, layout)


def scene(key):
    module = decoy_trial if key[1].endswith("-twin") else early_trial.prior
    return early_trial.extend(module.scene(key), SECONDS)


def index(out, pilot):
    return early_report.index(out, schedule=partial(keys, pilot), draw=draw, paths=PATHS, seconds=SECONDS)


def run(job):
    return early_trial.run(job, make_scene=scene, reference=None, paths=PATHS, seconds=SECONDS)


def prefix(old, new, arm, previous, current):
    from robot import region_report

    # Before a late departure the old file has just one observation and motion history.
    before = previous["arm"]
    if before != arm and not (arm in PATHS and before == "spinhold" and not previous["bend"]):
        raise ValueError("missing previous route")
    complete = previous["stop"] not in ("timeout", "still")
    if complete and (current["stop"], current["seconds"]) != (previous["stop"], previous["seconds"]):
        raise ValueError("changed a completed walk")
    n = len(old[before + "_action"])
    fields = {k[len(before) + 1:] for k in old if k.startswith(before + "_")}
    if fields != {k[len(arm) + 1:] for k in new if k.startswith(arm + "_")}:
        raise ValueError("different trace fields")
    for field in fields:
        a, b = old[before + "_" + field], new[arm + "_" + field]
        if not complete:
            if field == "q":
                a = a[:n + 1]
            elif field in ("touch", "belly", "height_mm"):
                a = a[:n * region_report.STEPS]
            b = b[:len(a)]
        np.testing.assert_array_equal(a, b, err_msg=f"{arm} {field}")


def check(job):
    directory, out, key, group = job
    leg_trial.controller(directory)
    current, prior = group
    name = mirror_trial.filename(key)
    with np.load(directory.parent / source(key[1]) / name) as old, np.load(out / name) as new:
        for arm, row in current.items():
            prefix(old, new, arm, prior.get(arm, prior["spinhold"]), row)
    return early_audit.check((directory, out, key, current), draw=draw, reference=None,
                             crossing_test=None, seconds=SECONDS)


def prior_groups(directory, pilot):
    from robot import frozen_sweep_report

    result = {}
    wanted = set(keys(pilot))
    for module, folder in ((early_report, "exp359"), (decoy_trial, "exp374")):
        path = directory.parent / folder
        groups = module.index(path)
        frozen_sweep_report.join(path, groups, extras=())
        for key in groups.keys() & wanted:
            result[key] = {a: groups[key][a] for a in ARMS if a in groups[key]}
    if result.keys() != wanted:
        raise ValueError("missing prior start")
    return result


def main(directory, out, workers, pilot, audit):
    leg_trial.controller(directory)
    if audit:
        prior = prior_groups(directory, pilot)
        groups = {key: (g, prior[key]) for key, g in index(out, pilot).items()}
        early_audit.audit(directory, out, groups, workers, verify=check)
    else:
        out.mkdir(parents=True, exist_ok=False)
        early_trial.main(directory, out, workers, schedule=partial(keys, pilot), execute=run)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297 alongside exp347, exp359 and exp374")
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    main(args.directory, args.out, args.workers, args.pilot, args.audit)
