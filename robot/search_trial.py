"""Exp324. Search for the disc before walking, on the original approaches and facing away."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np

from robot import apartment_trial, correction_trial, forecast_trial, leg_trial

CONTROLS = (*correction_trial.CONTROLS, "simple")


def batches():
    from robot import return_body

    for condition in ("ordinary", "rotated"):
        for layout in return_body.TRANSFER:
            yield condition, layout, return_body.TEST_FIRST, 96
    for condition in apartment_trial.CONDITIONS:
        yield condition, "patch", apartment_trial.FIRST, 48


def rotation(seed):
    from robot import return_body

    block, pose = divmod(seed - return_body.TEST_FIRST, 12)
    return (70, -70, 140, -140)[(pose + block // 2) % 4]


def events(track, trigger, *, lateral=None, queue=None):
    from robot import return_body

    decisions, actions = track["decision"], track["action"]
    found = decisions[np.isfinite(decisions[:, 11]), 0]
    mark = int(found[0]) if len(found) else None
    before = actions[:mark]
    moved = np.any(before[:, 1:3])
    contacts = track["touch"]
    touched = contacts[:None if mark is None else mark * 20].any()
    probe = np.zeros(len(actions), bool)
    tick = None
    if trigger is not None:
        tick = int(decisions[trigger, 0])
        probe[tick:mark] = True
        if (mark is not None and tick >= mark) or actions[probe, 3].any():
            raise ValueError("invalid search interval")
        if moved or lateral:
            expected = np.zeros_like(before[:, 1:3])
            for i, side in (lateral or {}).items():
                start = int(decisions[i, 0])
                if i < trigger or (mark is not None and start >= mark) or abs(side) != .5:
                    raise ValueError("invalid lateral search demand")
                end = start + return_body.HZ
                if queue is not None:
                    start = int(queue[i][1])
                    end = int(queue[i + 1][1]) if i + 1 < len(queue) else len(before)
                expected[start:end, 1] = side
            if not np.array_equal(before[:, 1:3], expected):
                raise ValueError("unplanned translation during search")
    track["probe"] = probe
    return dict(mark_tick=mark, trigger_tick=tick, search_s=probe.sum() / return_body.HZ,
                moved_before=int(moved), touched_before=int(touched))


def compare(tracks, rows, arms):
    ends = {(a, b): leg_trial.match(tracks[a], tracks[b]) for a, b in combinations((*CONTROLS[1:], *arms), 2)}
    simple = tracks["simple"]
    for arm in arms:
        trace, tick = tracks[arm], rows[arm]["trigger_tick"]
        if tick is None:
            for field in simple:
                np.testing.assert_array_equal(trace[field], simple[field], err_msg=field)
        else:
            moves = np.flatnonzero(trace["views"][:, 1:3].any(axis=1))
            if ends["simple", arm] != tick or not len(moves) or trace["decision"][moves[0], 0] != tick:
                raise ValueError("search did not start at the first translation")
        if rows[arm]["moved_before"]:
            raise ValueError("translation before confirmation")
    if len({rows[a]["trigger_tick"] for a in arms}) != 1:
        raise ValueError("different trigger across search arms")


def run(job):
    directory, out, start, seed, condition, layout = job
    leg_trial.controller(directory)
    angle = rotation(seed) if condition == "rotated" else 0
    if angle:
        start = dict(start, heading=float(start["heading"]) + angle)
    make, first, seconds, room = correction_trial.setup(directory, start, seed, condition, layout)
    from robot import return_walk, target_search

    rows, tracks = {}, {}
    for arm in (*CONTROLS, *target_search.ARMS):
        search = arm in target_search.ARMS
        scan = (target_search.Scan(arm, return_walk.SPEEDS) if search else
                forecast_trial.route(arm, return_walk.SPEEDS, {}))
        row, track = return_walk.run(make, room(), start["walk"], arm, seconds, first=first, scan=scan)
        row["goal"] = scan.goal if row["bend"] is not None else None
        row.update(rotation=angle, **events(track, scan.trigger if search else None))
        if search:
            track["views"] = np.asarray(scan.views).reshape(-1, 10)
        if arm == "still" and (row["touch"] or row["hit"]):
            raise ValueError("standing touched furniture or landed")
        rows[arm], tracks[arm] = row, track
    compare(tracks, rows, target_search.ARMS)
    np.savez_compressed(out / f"{condition}-{layout}-{seed}.npz",
                        **{f"{arm}_{k}": v for arm, track in tracks.items() for k, v in track.items()})
    return list(rows.values())


def main(directory, out, workers):
    leg_trial.controller(directory)
    from robot.mat_replay import write

    starts = leg_trial.starts(directory)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for condition, layout, first, count in batches():
            jobs = [(directory, out, starts[i % len(starts)], first + i, condition, layout) for i in range(count)]
            for batch in pool.map(run, jobs):
                rows.extend(batch)
            write(out / "returns.tsv", rows)
            print(condition, layout, len(rows), "walks", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    main(args.directory, args.out, args.workers)
