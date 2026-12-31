"""Exp378. Repeat the near stops of Scatter, retaining the original deadline and local brake."""
import argparse
from functools import partial
from pathlib import Path

import numpy as np

from robot import early_trial, leg_trial, mirror_trial, rank_trial, transport_trial

PILOT = (3600020, 3600041, 3600054, 3601117)


def schedule(train, pilot):
    from robot import speed_loop_report

    base = speed_loop_report.indexed(train / "returns.tsv")
    for key in rank_trial.keys("train"):
        if base[*key, "spinhold"]["stop"] == "near" and (not pilot or key[-1] in PILOT):
            yield key


def run(job):
    directory, out, key = job
    make = leg_trial.controller(directory)
    from robot import echo_release

    delays, _ = transport_trial.clocks(transport_trial.ages(directory), key[-1], "mid", seconds=early_trial.SECONDS)
    rows, arrays = [], {}
    for arm in ("spinhold", *echo_release.RULES):
        pause = None if arm == "spinhold" else echo_release.Pause(arm)
        r, track = early_trial.prior.motion(make, key, delays, "spinhold", None, make_scene=rank_trial.scene,
                                            seconds=early_trial.SECONDS, pause=pause)
        tick = len(track["action"])
        if pause is None:
            if r["stop"] != "near":
                raise ValueError("missing original near stop")
            cut = tick
        elif pause.cut != cut:
            raise ValueError("changed first cut")
        r.update(arm=arm, cut=cut, due=pause.due if pause else None, released=int(bool(pause and pause.released)))
        rows.append(r)
        arrays.update({f"{arm}_{k}": v for k, v in track.items()})
    name = mirror_trial.filename(key)
    with np.load(directory.parent / "exp360/train" / name) as old:
        for field, a in arrays.items():
            if field.startswith("spinhold_"):
                np.testing.assert_array_equal(a, old[field], err_msg=f"{key} {field}")
    np.savez_compressed(out / name, **arrays)
    return rows


def main(directory, out, workers, pilot):
    if (out / "returns.tsv").exists() or any(out.glob("view-*.npz")):
        raise ValueError("use a fresh output directory")
    train = directory.parent / "exp360/train"
    early_trial.main(directory, out, workers, schedule=partial(schedule, train, pilot), execute=run)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297, alongside exp347 and exp360/train")
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    main(args.directory, args.out, args.workers, args.pilot)
