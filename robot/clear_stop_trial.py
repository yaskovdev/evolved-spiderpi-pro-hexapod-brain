"""Exp379. Lower from the actual moving state at earlier polls, without feeding the outcome to the driver."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path

import numpy as np

from robot import early_trial, leg_trial, mirror_trial, rank_trial, speed_loop_trial

PILOT = 32


def keys(pilot):
    for key in rank_trial.keys("train"):
        if not pilot or key[2] < rank_trial.TRAIN + PILOT:
            yield key


def warning(forward, delivered):
    from robot.echo_clock import EVERY

    for i, demand in enumerate(forward[::EVERY]):
        if demand > 0. and delivered[i] < .40:
            return i * EVERY
    return None


def polls(end, first):
    from robot.echo_clock import EVERY
    from robot.region_report import STEPS

    if first is None:
        return []
    last = min(end * STEPS, first) - 1
    if last < 0:
        return []
    tick = last // (STEPS * EVERY) * EVERY
    return list(range(tick, max(-1, tick - 11 * EVERY), -EVERY))


def cuts(track):
    from robot.echo_clock import EVERY

    action = track["action"]
    alarm = warning(action[:, 1], track["signal"][:, 3])
    contacts = np.flatnonzero(track["touch"])
    first = int(contacts[0]) if len(contacts) else None
    grid = polls(len(action), first)
    late = alarm + EVERY if alarm is not None and alarm + EVERY < len(action) else None
    return first, grid, alarm, late


def descent(body, tick):
    from robot import return_body

    start = body.tick
    if start != tick * body.steps:
        raise ValueError("wrong branch time")
    load = body.settle()
    if body.tick - start != round(return_body.SETTLE / body.dt):
        raise ValueError("incomplete lowering")
    return dict(q=np.asarray(body.frames[tick:]), touch=body.touch[start:body.tick].copy(),
                belly=body.belly[start:body.tick].copy(), loaded=load, obstacle=body.obstacle)


def replay(key, ref, ticks):
    from robot import echo_clock, weak_post

    body = weak_post.Body(rank_trial.scene(key), early_trial.SECONDS)
    actions = ref["action"]
    results = []
    for k in range(len(actions) + 1):
        if k % echo_clock.EVERY == 0 and k // echo_clock.EVERY < len(ref["signal"]):
            # As in drive(), echo calls mj_forward even on a dropped report.
            if body.echo() != ref["signal"][k // echo_clock.EVERY, 4]:
                raise ValueError(f"changed raw echo at {key} tick {k}")
        if k in ticks:
            # settle() releases the servos by changing the model, not just the data.
            branch = deepcopy(body)
            results.append(descent(branch, k))
            np.testing.assert_array_equal(branch.frames[:k + 1], ref["q"][:k + 1])
            for name in ("touch", "belly"):
                np.testing.assert_array_equal(getattr(branch, name)[:body.tick], ref[name][:body.tick])
        if k < len(actions):
            body.walk(actions[k, :3])
    body.settle()
    np.testing.assert_array_equal(body.frames, ref["q"])
    for name in ("touch", "belly"):
        np.testing.assert_array_equal(getattr(body, name)[:body.tick], ref[name])
    if len(results) != len(ticks):
        raise ValueError("missing branch")
    return {name: np.array([r[name] for r in results]) for name in results[0]}


def run(job):
    directory, out, key = job
    leg_trial.controller(directory)
    name = mirror_trial.filename(key)
    with np.load(directory.parent / "exp360/train" / name) as z:
        ref = speed_loop_trial.trace(z, "spinhold")
    first, grid, alarm, late = cuts(ref)
    ticks = sorted(set(grid) | ({alarm, late} - {None}))
    if ticks:
        tails = replay(key, ref, ticks)
        np.savez_compressed(out / name, ticks=ticks, **tails)
    return dict(condition=key[0], layout=key[1], seed=key[2], end=len(ref["action"]), first=first,
                alarm=alarm, late=late, branches=len(ticks))


def main(directory, out, workers, pilot):
    leg_trial.controller(directory)
    from robot.mat_replay import write

    out.mkdir(parents=True, exist_ok=False)
    jobs = [(directory, out, k) for k in keys(pilot)]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(run, jobs):
            rows.append(row)
            if len(rows) % 128 == 0 or len(rows) == len(jobs):
                print(len(rows), "starts,", sum(r["branches"] for r in rows), "descents", flush=True)
    write(out / "starts.tsv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297, alongside exp360/train with physics traces")
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    main(args.directory, args.out, args.workers, args.pilot)
