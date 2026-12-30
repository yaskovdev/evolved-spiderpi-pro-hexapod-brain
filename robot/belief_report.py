"""Exp303: all starts count, and the layouts of a seed travel together in the paired bootstrap."""
import argparse
from pathlib import Path

import numpy as np

from robot import guard_report
from robot.mat_replay import write
from spider import belief_return as trial, belief_step, forage2d, landing

COUNTS = ("confirmed", "timeout", "touch", "belly", "clean", "blows", "arrived", "clean_entry", "passed")
MEANS = ("seconds", "push", "changed", "avoids", "mat_checks", "path_checks", "taken", "spent", "net", "fitness")
METRICS = ("touch", "belly", "clean", "confirmed", "timeout", "push", "seconds", "net")


def groups(rows, errors, arms=trial.ARMS, first=trial.FIRST):
    result = {}
    for arm in arms:
        parts = []
        for layout in trial.LAYOUTS:
            sample = [r for r in rows if (r["errors"], r["arm"], r["layout"]) == (errors, arm, layout)]
            if [int(r["seed"]) for r in sample] != list(range(first, first + trial.COUNT)):
                raise ValueError(f"unpaired {errors} {arm} {layout}")
            keys = (*COUNTS, *MEANS, "distance", "heading", "offset", "hidden", "ghost")
            part = {k: np.array([float(r[k]) for r in sample]) for k in keys}
            np.testing.assert_array_equal(part["clean"], part["belly"] * (1 - part["touch"]))
            np.testing.assert_array_equal(part["timeout"], part["seconds"] == trial.LIMIT)
            np.testing.assert_array_equal(part["touch"], part["push"] > 0)
            np.testing.assert_array_equal(part["arrived"], part["belly"] + part["passed"])
            assert (part["clean"] <= part["clean_entry"]).all()
            assert not (part["timeout"] * part["belly"]).any()
            parts.append(part)
        result[arm] = {k: np.stack([p[k] for p in parts]) for k in parts[0]}
        for k in ("distance", "heading", "offset", "hidden", "ghost"):
            np.testing.assert_array_equal(result[arm][k], result["stock"][k])
    return result


def summary(data):
    return dict(n=data["touch"].size, **{k: int(data[k].sum()) for k in COUNTS},
                **{k: data[k].mean() for k in MEANS}, charged=int((data["taken"] > 0.).sum()))


def report(directory, *, arms=trial.ARMS, regimes=trial.ERRORS, first=trial.FIRST, pairs=None, obstacles=False):
    rows = guard_report.read(directory / "returns.tsv")
    if len(rows) != len(arms) * len(trial.LAYOUTS) * len(regimes) * trial.COUNT:
        raise ValueError("unexpected number of returns")
    if pairs is None:
        pairs = {base: arms[i + 1:] for i, base in enumerate(arms[:-1])}
    totals, contrasts, faults = [], [], []
    layouts = [("all", slice(None)), ("clear", [0]), ("post", [1]), ("wall", [2])]
    if obstacles:
        layouts.append(("obstacles", [1, 2]))
    for errors in regimes:
        block = groups(rows, errors, arms, first)
        for layout, places in layouts:
            for start, seeds in (("all", slice(None)), ("short", slice(None, None, 2)), ("long", slice(1, None, 2))):
                tag = dict(errors=errors, layout=layout, start=start)
                subset = {}
                for arm, data in block.items():
                    d = {k: v[places, seeds] for k, v in data.items()}
                    subset[arm] = d
                    row = summary(d)
                    totals.append(dict(**tag, arm=arm, **row))
                    if layout == start == "all":
                        print(errors, arm, *(f"{k} {row[k]:.4g}" for k in (*COUNTS, "seconds", "push", "net")))
                    if errors == "persistent" and layout in trial.LAYOUTS and start == "all":
                        for hidden in (0, 1):
                            for ghost in (0, 1):
                                mask = (d["hidden"] == hidden) & (d["ghost"] == ghost)
                                if mask.any():
                                    part = {k: v[mask] for k, v in d.items()}
                                    faults.append(dict(layout=layout, arm=arm, hidden=hidden, ghost=ghost,
                                                       **summary(part)))
                if layout != "all" and start != "all":
                    continue
                for base, candidates in pairs.items():
                    for r in guard_report.paired(subset, METRICS, arms=candidates, base=base):
                        contrasts.append(dict(**tag, base=base, **r))
    write(directory / "summary.tsv", totals)
    write(directory / "contrasts.tsv", contrasts)
    write(directory / "faults.tsv", faults)
    print("standing", -trial.LIMIT / trial.LIFE, "lying", -trial.LIMIT * forage2d.LYING_DRAIN / trial.LIFE)


def last_step(first, log):
    """Diagnostic only. Reintegrate the sent commands and gyro, then withhold evidence in the last choice."""
    from robot.floor_replay import live_brain as live

    n = trial.BATCH
    seeds = range(first, first + n)
    bias = np.radians(.02 * np.array([np.random.default_rng([s, 79]).normal(size=2)[1] for s in seeds]))
    pose = trial.Odometry(n, (live.FORWARD, live.BACK, live.SIDE))
    policy = belief_step.Policy(n, "look")
    for t in range(trial.LIMIT):
        if t:
            pose.walk(log["command"][t - 1], log["yaw"][t] - log["yaw"][0] + t * bias)
        if t >= trial.LIMIT - belief_step.KEEP - 1:
            history = policy.record(dict(time=t + 1., pos=pose.pos, heading=pose.yaw, reading=log["echo"][t],
                                         walls=log["walls"][t], frame_fresh=np.ones(n, bool),
                                         frame_age=np.zeros(n), sonar_fresh=np.ones(n, bool)))
    cancelled = ((log["reason"] == belief_step.AVOID) & (log["command"][:, :, 1:] == 0.).all(axis=2)
                 & (log["proposed"][:, :, 1:] != 0.).any(axis=2))
    held = ~log["asleep"][-1] & cancelled[-5:].all(axis=0)
    above = landing.overlap(forage2d.turned(log["disc"] - log["end"], -log["end_yaw"])) >= 0.
    for i in np.flatnonzero(held):
        h = history[i]
        target = log["target"][-1, i]

        def permits(readings):
            f, s, _, _ = belief_step.choose(readings, log["command"][-2, i], log["proposed"][-1, i], target,
                                             belief_step.SITES, forage2d.WALL_NEAR)
            return int(f != 0. or s != 0.)

        if permits(h):
            raise ValueError(f"unreproduced hold for {first + i}")
        no_bounds, no_walls, no_echo, empty = (h.copy() for _ in range(4))
        no_bounds[:, 6:][h[:, 6:] <= forage2d.WALL_NEAR + .0005] = np.nan
        no_walls[:, 6:], no_echo[:, 5], empty[:, 5:] = np.nan, np.nan, np.nan
        yield dict(seed=first + i, hidden=int(log["hidden"][0, i]), ghost=int(log["ghost"][0, i]),
                   touch=int(log["touch"][:, i].any()), above=int(above[i]), estimated=np.linalg.norm(target),
                   gap=np.linalg.norm(log["disc"][i] - log["end"][i]), no_bounds=permits(no_bounds),
                   no_camera=permits(no_walls), no_echo=permits(no_echo), neither=permits(empty))


def holds(directory):
    rows = []
    for errors in trial.ERRORS:
        for layout in trial.LAYOUTS:
            for first in range(trial.FIRST, trial.FIRST + trial.COUNT, trial.BATCH):
                with np.load(directory / f"{errors}-{layout}-{first}-look.npz") as log:
                    rows.extend(dict(errors=errors, layout=layout, **r) for r in last_step(first, dict(log)))
        sample = [r for r in rows if r["errors"] == errors]
        print(errors, len(sample), {k: sum(r[k] for r in sample)
                                    for k in ("above", "touch", "no_bounds", "no_camera", "no_echo", "neither")})
    write(directory / "holds.tsv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--holds", action="store_true", help="audit five final vetoes on saved look histories")
    args = parser.parse_args()
    (holds if args.holds else report)(args.directory)
