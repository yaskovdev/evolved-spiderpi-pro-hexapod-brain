"""Exp314-315. Paired six-leg returns from real first observations, not a replay after the first action.

    NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
        python -m robot.apartment_trial runs/exp297 runs/exp314 --workers 6
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np

from robot import leg_trial

FIRST, REPEATS = 314000, 4
LAYOUTS = ("patch", "pilot")
CONDITIONS = ("ordinary", "burst", "blind")
ARMS = ("stock", "slow", "region", "wait", "look", "still")


def starts(directory, make):
    from robot import apartment, paired_report, return_walk
    from spider import belief_step

    for start in leg_trial.starts(directory):
        folder = directory / start["walk"]
        view = apartment.first_view(folder)
        _, log = paired_report.decisions(folder)
        _, disc, scale = paired_report.track(folder)
        teacher = make(1)
        previous = teacher.previous.copy()
        proposed = teacher(view)
        error = None
        if folder.name.startswith("a"):
            error = np.max(np.abs(proposed[0, :4] - log[0]["decided"][:4]))
            if not error < .01:
                raise ValueError(f"stock replay failed on {folder.name}: {error}")
        commands = {}
        for arm in ARMS[:-1]:
            policy = (belief_step.Policy(1, arm) if arm in ("stock", "slow")
                      else return_walk.return_scan.Scan("region", return_walk.SPEEDS))
            action, _ = policy.decide(view, teacher, previous, proposed)
            commands[arm] = action[0].copy()
            row = dict(walk=folder.name, arm=arm, seen=int(view["seen"][0]), echo=view["reading"][0],
                       bearing=view["bearing"][0], distance=view["distance"][0], error=error,
                       turn=action[0, 0], forward=action[0, 1], side=action[0, 2])
            yield row, (start, disc, scale, view, commands)


def measure(make, info, seed, layout, condition, arm, deadline=24):
    from robot import apartment, echo_clock, echo_step, return_walk

    start, disc, scale, view, commands = info
    room = apartment.Apartment(start, disc, scale, seed, layout, condition)
    check = echo_step.Check(arm) if arm in ("wait", "look") else None
    # The first awake observation already uses one second of the pilot's clock.
    row, track = return_walk.run(make, room, start["walk"], arm, deadline - 1, first=view, check=check)
    if arm == "still":
        if row["touch"] or row["hit"]:
            raise ValueError("contact at a stationary start")
    else:
        np.testing.assert_array_equal(track["action"][0, :3], commands[arm])
        np.testing.assert_array_equal(track["signal"][0, :4], [*view["pos"][0], view["heading"][0], view["reading"][0]])
        np.testing.assert_array_equal(track["decision"][0, 1:11],
                                      [view["seen"][0], view["bearing"][0], view["distance"][0], *view["walls"][0]])
    probe = np.zeros(len(track["action"]), bool)
    if check and check.trigger is not None:
        begin = check.trigger * echo_clock.EVERY
        probe[begin:begin + len(echo_step.LOOK) * echo_clock.HZ] = True
    track["probe"] = probe
    touched = np.flatnonzero(track["touch"])
    tick = int(touched[0]) // 20 if len(touched) else len(probe)
    row.update(burst_tick=room.burst, probe_tick=np.flatnonzero(probe)[0] if probe.any() else None,
               probe_s=probe.sum() / echo_clock.HZ, first_probe=int(tick < len(probe) and probe[tick]),
               unknown=check.unknown if check else None, changed=check.changed if check else None)
    return row, track


def run(job):
    directory, out, info, seed, condition, deadline = job
    make = leg_trial.controller(directory)
    rows, patch = [], {}
    for layout in LAYOUTS:
        tracks = {}
        for arm in ARMS:
            row, trace = measure(make, info, seed, layout, condition, arm, deadline)
            rows.append(row)
            tracks[arm] = trace
            if layout == "patch":
                patch[arm] = trace
            else:
                full = patch[arm]
                if leg_trial.match(trace, full) != len(trace["action"]):
                    raise ValueError("watch changed a command before exit")
                if row["stop"] != "edge":
                    for key in full:
                        np.testing.assert_array_equal(trace[key], full[key], err_msg=key)
        for a, b in combinations(ARMS[:-1], 2):
            leg_trial.match(tracks[a], tracks[b])
        np.savez_compressed(out / f"{condition}-{layout}-{seed}.npz",
                            **{f"{arm}_{k}": v for arm, track in tracks.items() for k, v in track.items()})
    return rows


def main(directory, out, workers, deadline=24):
    make = leg_trial.controller(directory)
    from robot.mat_replay import write

    out.mkdir(parents=True, exist_ok=True)
    first, initial = [], {}
    for row, info in starts(directory, make):
        first.append(row)
        initial[row["walk"]] = info
    write(out / "first.tsv", first)
    print(len(first), "first decisions", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for condition in CONDITIONS:
            jobs = [(directory, out, info, FIRST + i, condition, deadline)
                    for i, info in enumerate(list(initial.values()) * REPEATS)]
            for batch in pool.map(run, jobs):
                rows.extend(batch)
            write(out / "returns.tsv", rows)
            print(condition, len(rows), "returns so far", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--deadline", type=int, choices=(24, 40), default=24, help="seconds on the pilot clock")
    args = parser.parse_args()
    main(args.directory, args.out, args.workers, args.deadline)
