"""Exp369. An external stop already requested can arrive after the next step."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from robot import leg_trial, watch_trial

DELAYS = (5, 15)


class Watch:
    def __init__(self, patch, outside, delay):
        self.lo, self.hi = patch
        self.outside = outside
        self.delay = delay
        self.left = None

    def __call__(self, point):
        if not ((self.lo < point) & (point < self.hi)).all():
            return True
        if self.left is None:
            if not self.outside(point):
                return False
            self.left = self.delay
        else:
            self.left -= 1
        return self.left == 0


def run(job):
    directory, out, seed, delay = job
    leg_trial.controller(directory)
    from robot import apartment

    def room(*args):
        scene = apartment.Apartment(*args)
        scene.outside = Watch(scene.furniture.patch, scene.outside, delay)
        return scene

    return watch_trial.run((directory, out, seed), cells=[("current", "pilot")], room_type=room)


def main(directory, out, workers, pilot):
    leg_trial.controller(directory)
    from robot.mat_replay import write

    seeds = watch_trial.PILOT if pilot else watch_trial.SEEDS
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for delay in DELAYS:
            folder = out / str(delay)
            folder.mkdir(parents=True, exist_ok=False)
            jobs = ((directory, folder, seed, delay) for seed in seeds)
            rows = [r for batch in pool.map(run, jobs) for r in batch]
            write(folder / "returns.tsv", rows)
            print(delay, "ticks:", len(rows), "motions", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    main(args.directory, args.out, args.workers, args.pilot)
