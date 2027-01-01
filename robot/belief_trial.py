"""Exp303: run the teacher from the real A walks, with the same recognition in every arm.

    NUMBA_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python -m robot.belief_trial runs/exp297 runs/exp303
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np


def stock(directory):
    # Map dimensions and sensor settings are read at import, including by the numba kernels.
    settings = json.loads((directory / "a1/settings.json").read_text())
    if any(json.loads((directory / f"a{i}/settings.json").read_text()) != settings for i in range(2, 7)):
        raise ValueError("the A walks have different controllers")
    for key in list(os.environ):
        if key.startswith("SPIDER_"):
            del os.environ[key]
    os.environ.update({k: v for k, v in settings["env"].items() if k.startswith("SPIDER_")})
    os.environ.update(SPIDER_MAT_SLAM="6,0.10,0.008,2,0.15", SPIDER_WALL_LENS="1",
                      SPIDER_MAT_NOISE="4,0.08", SPIDER_MAT="0.04,1,0,0.45")
    from spider import configure_numba_cache

    configure_numba_cache()
    from robot.floor_replay import live_brain
    from spider import forage2d, mat_slam, planner2d

    if (not forage2d.WALL_LENS or not forage2d.MATS or forage2d.MAT_NOISE != (4., .08)
            or forage2d.MISS != .45 or forage2d.WALL_SECTOR != 9 or mat_slam.CONFIRM != 2
            or mat_slam.SLAM != os.environ["SPIDER_MAT_SLAM"] or planner2d.EXTENT != 15.2):
        raise ValueError("start the trial in a fresh process with the exp297 A settings")
    path = "gaits/exp93-memory.npz"
    args = argparse.Namespace(**live_brain.world_of(path, settings["flags"]))
    model = planner2d.Model(args.model)
    with np.load(path) as data:
        params = data["params"]

    def make(n):
        return planner2d.reflex_of(model, np.tile(params, (n, 1)), 1, args, teach=True)

    return make


def recordings(directory):
    """Exp297 A inputs at each possible clock alignment, before the decision to rest."""
    from robot import paired_report

    for i in range(1, 7):
        folder = directory / f"a{i}"
        _, log = paired_report.decisions(folder)
        rays = paired_report.events(folder / "ranges.jsonl")
        for r, view in zip(log, rays, strict=True):
            if r["frame"] != view["frame"] or not np.array_equal(np.round(view["walls"], 3), r["walls"]):
                raise ValueError(f"unpaired {folder.name} {r['frame']}")
        if any(r["lie"] for r in log[:-1]):
            raise ValueError("expected a single approach")
        # Only the last command can request rest. Its input was still an awake reading.
        inputs = [dict(r, **view, lie=False) for r, view in zip(log, rays)]
        offsets = [r["wall"] - r["time"] for r in inputs]
        lo, hi = max(offsets) - .0055, min(offsets) + .0055
        if lo > hi:
            raise ValueError("inconsistent clocks")
        yield folder, log, inputs, lo, hi


def replay(directory, make):
    """The first choice only. Later readings belong to the original action history."""
    from robot import paired_replay
    from spider import belief_return, belief_step

    for folder, log, inputs, lo, hi in recordings(directory):
        for start in np.linspace(lo, hi, 11):
            teacher = make(1)
            policies = {arm: belief_step.Policy(1, arm) for arm in belief_return.ARMS[1:]}
            first, worst = {}, 0.
            for j, r in enumerate(paired_replay.odometry(inputs, start)):
                if j:
                    teacher.previous[0] = log[j - 1]["command"]
                observation = paired_replay.observation(r)
                previous = teacher.previous.copy()
                proposed = teacher(observation)
                worst = max(worst, np.max(np.abs(proposed[0, :4] - r["decided"][:4])))
                for arm, rule in policies.items():
                    if arm in first:
                        continue
                    command, reason = rule.decide(observation, teacher, previous, proposed)
                    if np.any(command[0] != proposed[0, :3]):
                        first[arm] = (r["time"], int(reason[0]), *proposed[0, :3], *command[0])
            if not worst < .01:
                raise ValueError(f"unreproduced A teacher on {folder.name}: {worst}")
            keys = ("time", "reason", "turn", "forward", "side", "new_turn", "new_f", "new_s")
            for arm in policies:
                yield dict(walk=folder.name, arm=arm, offset=start - lo, decisions=len(log), error=worst,
                           **dict(zip(keys, first.get(arm, [None] * len(keys)), strict=True)))


def paired(a, b):
    """Through the first different action, every input and proposal must still match."""
    for k in ("disc", "half", "centres", "radii", "hidden", "ghost"):
        np.testing.assert_array_equal(a[k], b[k], err_msg=k)
    same = np.all(a["command"] == b["command"], axis=2)
    prefix = np.ones_like(same)
    prefix[1:] = np.logical_and.accumulate(same[:-1])
    for k in ("pos", "yaw", "walls", "echo", "seen", "target", "pending", "proposed", "asleep"):
        np.testing.assert_array_equal(a[k][prefix], b[k][prefix], err_msg=k)


def entries(rows, log):
    """Additional diagnostic, not a stopping rule: could it have lain on the disc at any decision?"""
    from spider import forage2d, landing

    delta = log["disc"] - log["pos"]
    body = forage2d.turned(delta.reshape(-1, 2), -log["yaw"].ravel()).reshape(delta.shape)
    inside = landing.overlap(body) >= 0.
    for i, row in enumerate(rows):
        visits = np.flatnonzero(inside[:, i])
        touches = np.flatnonzero(log["touch"][:, i])
        first = visits[0] if len(visits) else None
        touch = touches[0] if len(touches) else None
        # A contact on a command starting at entry is later than the opportunity to rest.
        clear = first is not None and (touch is None or first <= touch)
        row.update(entry=first, first_touch=touch, arrived=int(first is not None), clean_entry=int(clear),
                   passed=int(first is not None and not row["belly"]))


def main(directory, out):
    make = stock(directory)
    from robot.floor_replay import live_brain
    from robot.mat_replay import write
    from spider import belief_return as trial

    speeds = live_brain.FORWARD, live_brain.BACK, live_brain.SIDE
    out.mkdir(parents=True, exist_ok=True)
    write(out / "replay.tsv", list(replay(directory, make)))
    rows = []
    for errors in trial.ERRORS:
        for layout in trial.LAYOUTS:
            for first in range(trial.FIRST, trial.FIRST + trial.COUNT, trial.BATCH):
                seeds = range(first, first + trial.BATCH)
                tracks = {}
                for arm in trial.ARMS:
                    sample, log = trial.run(make, speeds, seeds, layout, errors, arm)
                    entries(sample, log)
                    rows.extend(sample)
                    if arm != "stock":
                        paired(tracks["stock"], log)
                    if arm == "look":
                        paired(tracks["wait"], log)
                    tracks[arm] = log
                    np.savez_compressed(out / f"{errors}-{layout}-{first}-{arm}.npz", **log)
            print(errors, layout, len(rows), "walks so far", flush=True)
    write(out / "returns.tsv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="archived exp297 data")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    main(args.directory, args.out)
