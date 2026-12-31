"""Exp348. Keep a real frame-age pair together, giving only the reported age to SpinHold."""
import argparse
from functools import lru_cache, partial
from itertools import product
from pathlib import Path

import numpy as np

from robot import leg_trial, passage_trial as passage, region_trial, staged_trial, wall_trial

ARMS = (*staged_trial.ARMS, "client")
OFFSETS = dict(mid=.10, zero=0., long=.20)
CONTROLS = (("independent-now-ordinary", "ahead-flare"), ("independent-lag-silent", "away-pinch"),
            ("view-lag-ordinary", "away-flare"), ("view-now-silent", "ahead-pinch"))


def batches():
    for setting, camera in product(OFFSETS, passage.CAMERAS):
        if camera == "independent" and setting != "mid":
            continue
        for echo, facing, layout in product(wall_trial.ECHOES, staged_trial.FACING, passage.LAYOUTS):
            yield f"{camera}-{setting}-{echo}", f"{facing}-{layout}", passage.FIRST, passage.COUNT


@lru_cache(maxsize=1)
def ages(directory):
    from robot import guard_report

    rows = guard_report.read(directory.parent / "exp347/frames.tsv")
    pairs = [(float(r["request"]) - float(r["receipt"]), float(r["frame_age"])) for r in rows
             if r["setting"] == "0.1-inf" and r["receipt"] and int(r["decision"]) > 1]
    if len(pairs) != 105 or np.min(pairs) < 0.:
        raise ValueError("missing later frame ages")
    return np.array(pairs)


def clocks(pairs, seed, setting, *, seconds=region_trial.SECONDS):
    from robot.return_body import HZ

    indices = np.random.default_rng([seed, 348]).integers(len(pairs), size=seconds - 1)
    actual, reported = pairs[indices].T
    return np.r_[0, np.rint((actual + OFFSETS[setting]) * HZ).astype(int)], np.r_[0., reported]


class Client:
    def __init__(self, reported):
        self.reported = reported
        self.previous = None
        self.log = []

    def __call__(self, t, pos, yaw, seen, bearing, distance):
        from robot import two_time_motion
        from spider.forage2d import CAMERA_X

        age = self.reported[t]
        self.log.append((age, seen[0], bearing[0], distance[0]))
        old = self.previous
        self.previous = dict(sent_time=t, sent_pos=pos.copy(), sent_heading=yaw)
        if not t or not seen[0]:
            return bearing, distance
        current = dict(time=t, pos=pos, heading=yaw)
        move = two_time_motion.client(old, current, age + .10)
        if move is None:
            raise ValueError("exposure outside the last step")
        if not move.any():
            return bearing, distance
        point = np.column_stack((CAMERA_X + distance * np.cos(bearing), distance * np.sin(bearing)))
        x, y = two_time_motion.transport(point, move).T
        return np.arctan2(y, x - CAMERA_X), np.hypot(x - CAMERA_X, y)


def scene(seed, condition, layout, *, delays):
    camera, _, echo = condition.split("-")
    room = passage.scene(seed, f"{camera}-now-{echo}", layout)
    room.camera_delay = delays
    return room


def run(job, *, fixed=None):
    directory, _, _, seed, condition, _ = job
    leg_trial.controller(directory)
    from robot.centre_error import Report

    if fixed is None:
        delays, reported = clocks(ages(directory), seed, condition.split("-")[1])
        transports = {"client": ("spinhold", Client(reported))}
    else:
        delays = np.full(region_trial.SECONDS, fixed)
        transports = None
    return staged_trial.run(job, measurement=partial(Report, model="nearby"),
                            make_scene=partial(scene, delays=delays), transports=transports)


def control(job):
    return run(job, fixed=passage.DELAYS[job[4].split("-")[1]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--controls", action="store_true", help="repeat four fixed-clock exp346 starts from OUT")
    args = parser.parse_args()
    if args.controls:
        passage.reproduce(args.directory, args.out, CONTROLS, passage.FIRST, control)
    else:
        staged_trial.main(args.directory, args.out, args.workers, schedule=batches, execute=run)
