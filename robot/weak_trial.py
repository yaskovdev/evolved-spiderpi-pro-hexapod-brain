"""Exp351. Hold the measured camera clock fixed while changing only sonar returns."""
import argparse
from functools import partial
from pathlib import Path

from robot import leg_trial, passage_trial as passage, staged_trial, transport_trial as transport

CONTROLS = (("view-mid-ordinary", "ahead-flare"), ("view-mid-ordinary", "away-pinch"),
            ("view-mid-silent", "ahead-pinch"), ("view-mid-silent", "away-flare"))


def batches():
    from robot.weak_post import MODES

    for mode in MODES:
        for facing in staged_trial.FACING:
            for layout in passage.LAYOUTS:
                yield "view-mid-" + mode, f"{facing}-{layout}", passage.FIRST, passage.COUNT


def run(job, *, control=False):
    directory, _, _, seed, _, _ = job
    leg_trial.controller(directory)
    from robot import centre_error, weak_post

    delays, reported = transport.clocks(transport.ages(directory), seed, "mid")
    clients = {"client": ("spinhold", transport.Client(reported))} if control else None
    return staged_trial.run(job, measurement=partial(centre_error.Report, model="nearby"),
                            make_scene=partial(transport.scene, delays=delays), transports=clients,
                            body_type=weak_post.Body)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--controls", action="store_true", help="replay four exp348 starts from OUT and stop")
    args = parser.parse_args()
    if args.controls:
        passage.reproduce(args.directory, args.out, CONTROLS, passage.FIRST, partial(run, control=True))
    else:
        staged_trial.main(args.directory, args.out, args.workers, schedule=batches, execute=run)
