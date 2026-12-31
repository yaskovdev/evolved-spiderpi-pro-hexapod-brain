"""Exp387. Change the gait reference only after SpinHold has chosen its approach."""
import argparse
from functools import partial
from pathlib import Path

import numpy as np

from robot import early_trial, flank_trial as prior, leg_trial, mirror_trial, transport_trial

INSETS = {"in20": .02, "in40": .04}
CONTROLS = early_trial.prior.CONTROLS


def reference(directory, pilot):
    return directory.parent / ("exp383-pilot" if pilot else "exp383")


def run(job, *, insets=INSETS, estimates=None):
    directory, out, key = job
    make = leg_trial.controller(directory)
    from robot import return_walk, staged_trial, stance_body

    delays, _ = transport_trial.clocks(transport_trial.ages(directory), key[2], "mid", seconds=prior.SECONDS)
    rows, data = [], {}
    for arm, inset in insets.items():
        scan = staged_trial.policy("spinhold", return_walk.SPEEDS)
        body = partial(stance_body.Body, inset=inset, scan=scan)
        estimate = None if estimates is None else partial(estimates[arm], scan=scan, speeds=return_walk.SPEEDS)
        row, trace = early_trial.prior.motion(make, key, delays, "spinhold", None, scan=scan, body_type=body,
                                             seconds=prior.SECONDS, make_scene=partial(prior.scene, directory=directory),
                                             estimate=estimate)
        row["arm"] = arm
        rows.append(row)
        data.update({f"{arm}_{k}": v for k, v in trace.items() if k != "height_mm"})
    np.savez_compressed(out / mirror_trial.filename(key), **data)
    return rows


def index(directory, out, pilot, *, arms=INSETS):
    from robot import leg_report, speed_loop_report

    original = prior.index(reference(directory, pilot), pilot)
    rows = speed_loop_report.indexed(out / "returns.tsv")
    groups = {}
    for key, controls in original.items():
        ref = controls["spinhold"]
        batch = groups[key] = {a: rows.pop((*key, a)) for a in arms}
        for r in batch.values():
            if any(r[k] != ref[k] for k in ("walk", "heading", "distance", "offset", "masked", "hidden", "ghost",
                                             "trigger_tick", "mark_tick", "scan_s", "used", "gap", "goal", "bend",
                                             "intrusion_cm")):
                raise ValueError(f"changed start or first plan: {key}")
            if r["stop"] not in leg_report.STOPS or r["stop"] == "still":
                raise ValueError("invalid stop")
    if rows:
        raise ValueError("unexpected extra motion")
    return original, groups


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297 alongside exp347 and exp383")
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    leg_trial.controller(args.directory)
    if args.audit:
        from robot import stance_audit

        stance_audit.audit(args.directory, args.out, args.pilot, args.workers)
    else:
        args.out.mkdir(exist_ok=False, parents=True)
        early_trial.main(args.directory, args.out, args.workers, schedule=partial(prior.keys, args.pilot), execute=run)
