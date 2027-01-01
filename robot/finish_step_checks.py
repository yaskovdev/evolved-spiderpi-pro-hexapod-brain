"""Exp458. Explain each side veto on the scored search, including simultaneous causes."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from robot import blank_turn_trial, feedback_trial as base, finish_step_trial as trial


def sides(samples, walls, previous):
    from spider import forage2d, sonar_route, step_guard, world2d

    heading = samples[:, 2]
    camera = heading.copy()
    camera[1:] = .8 * heading[1:] + .2 * heading[:-1]
    clipped = (walls > 0.) & (walls <= forage2d.WALL_NEAR + .0005)
    beams = np.degrees(heading - heading[-1])
    sectors = np.degrees(camera[:, None] - heading[-1] + forage2d.WALL_ANGLES)
    readings = samples[:, 3]
    valid = (readings > 0.) & (readings < world2d.SONAR_MAX)
    arcs = sonar_route.arcs(samples, *samples[-1, :3])
    for side in (1, -1):
        echo_angle = abs((beams - side * 90 + 180) % 360 - 180)
        camera_angle = abs((sectors - side * 90 + 180) % 360 - 180)
        far = np.count_nonzero(valid & (readings >= .50) & (echo_angle <= 20))
        near = np.count_nonzero(valid & (readings < .40) & (echo_angle <= 40))
        blocked = np.count_nonzero(clipped & (camera_angle <= 20))
        gap = step_guard.clearance(arcs, previous, 0., 0., .5 * side, 8)
        sweep = gap > -np.inf
        yield dict(side=side, far=far, near=near, clipped=blocked, sweep=int(sweep),
                   allowed=int(far >= 2 and not near and not blocked and sweep), gap=gap)


def replay(job):
    directory, seed, delay, expected = job
    base.calibrated(directory)
    from robot import echo_clock

    setup = base.setup(directory, seed)
    with TemporaryDirectory() as tmp:
        _, traces, scans = trial.simulate(directory, Path(tmp), seed, delay, setup, "step")
    result = []
    for watch, row in expected.items():
        tr, scan = traces[watch, "spinhold"], scans[watch, "spinhold"]
        if (blank_turn_trial.digest(tr) != row["digest"] or base.physical(tr) != row["physical"]
                or len(scan.checks) != int(row["checks"])):
            raise ValueError("changed Step replay")
        for i, gaps in scan.checks:
            d = tr["decision"][:i + 1]
            polls = d[:, 0].astype(int) // echo_clock.EVERY
            samples = tr["signal"][polls, :4]
            # Old Block sends the preceding echo with the current pose.
            samples[:, 3] = tr["signal"][polls - 1, 3]
            np.testing.assert_array_equal(samples, scan.snapshots[:i + 1])
            tests = list(sides(samples, d[:, 4:11], tr["queue"][i - 1, 2:5]))
            if {t["side"]: t["gap"] for t in tests if t["allowed"]} != gaps:
                raise ValueError("different clearance on delivered echoes")
            result.extend(dict(seed=seed, layout=watch, delays=delay, second=i + 1, **t) for t in tests)
    return result


def main(directory, out, workers):
    base.calibrated(directory)
    from robot import guard_report
    from robot.mat_replay import write

    jobs = defaultdict(dict)
    for row in guard_report.read(out / "motions.tsv"):
        if row["arm"] == "step" and row["budget"] == "short" and int(row["checks"]):
            jobs[int(row["seed"]), row["delays"]][row["layout"]] = row
    with ProcessPoolExecutor(max_workers=workers) as pool:
        requests = ((directory, s, delay, rows) for (s, delay), rows in jobs.items())
        checks = [c for group in pool.map(replay, requests) for c in group]
    if checks:
        write(out / "sides.tsv", checks)
    print(len(jobs), "replays,", len(checks), "sides,", sum(c["allowed"] for c in checks), "passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    main(args.directory, args.out, args.workers)
