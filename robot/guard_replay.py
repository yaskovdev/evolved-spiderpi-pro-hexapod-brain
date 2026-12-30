"""Exp280: change only the current command on each fixed history. No invented subsequent observations."""
import argparse
from pathlib import Path

import numpy as np

from robot.lie_check import log_of
from robot.mat_replay import fresh_frame, write
from spider import forage2d, step_guard, world2d


def replay(walk, log, modes=("echo", "full"), *, proposals=None):
    """Check the proposed step, always propagating the previous step the body actually received."""
    guards = {name: step_guard.StepGuard(name) for name in modes}
    for i, r in enumerate(log):
        old = log[i - 1] if i else {}
        if not fresh_frame(r, old) or not r["frame"] or r["lie"]:
            continue
        previous = np.array([old.get("command", [0., 0., 0.])], float)
        command = np.array([r["command"] if proposals is None else proposals[i]], float)
        echo, walls = r["reading"], np.array([r["walls"]], float)
        blind = (echo is None or echo >= world2d.SONAR_MAX) and np.all(walls[0, 2:5] <= forage2d.WALL_NEAR_CLAWS)
        row = dict(walk=walk, time=r["time"], frame=r["frame"], age=r["frame_age"], reading=echo,
                   blind=int(blind), stalled=int(r["stalled"]), turn=command[0, 0],
                   forward=command[0, 1], side=command[0, 2])
        for name, guard in guards.items():
            # live_brain sends three axes to the body. Its fifth decision output did not pan the real camera.
            points, stop = guard.observe(r["time"], np.array([r["pos"]]), np.array([r["heading"]]),
                                         [echo], walls, previous, age=r["frame_age"], stalled=r["stalled"])
            checked = command.copy()
            step_guard.apply(checked, previous, points, stop)
            row[name + "_forward"], row[name + "_side"] = checked[0, 1:]
            row[name + "_changed"] = int(not np.array_equal(command, checked))
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    checks = parser.add_mutually_exclusive_group()
    checks.add_argument("--memory", action="store_true", help="include the two longer memories of exp285")
    checks.add_argument("--selective", action="store_true", help="compare narrow and out-of-view returns (exp287)")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    modes = ("echo", "full", "long", "span") if args.memory else ("echo", "full")
    if args.selective:
        modes = ("echo", "full", "long", "narrow", "outside")
    rows = [r for w in range(1, 8) for r in replay(w, log_of(w), modes)]
    write(args.out / "recorded.tsv", rows)
    summary = []
    for w in (*range(1, 8), 0):
        group = [r for r in rows if not w or r["walk"] == w]
        key = [r for r in group if r["blind"] or (r["walk"] == 4 and round(r["time"]) == 109)]
        other = [r for r in group if r not in key]
        result = dict(walk=w, steps=len(group), key=len(key), other=len(other))
        for name in modes:
            result[name + "_fast"] = sum(r[name + "_forward"] > .5 for r in key)
            result[name + "_changes"] = sum(r[name + "_changed"] for r in other)
            if args.selective:
                result[name + "_stops"] = sum((r["forward"] != 0. or r["side"] != 0.)
                                               and r[name + "_forward"] == r[name + "_side"] == 0. for r in other)
        summary.append(result)
        print(result)
    write(args.out / "walks.tsv", summary)


if __name__ == "__main__":
    main()
