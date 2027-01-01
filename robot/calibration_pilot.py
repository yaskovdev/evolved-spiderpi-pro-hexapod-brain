"""Exp453. Warm the small map, then compare fresh direct and profiled exp429 pilots."""
import argparse
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys


def probe(directory):
    if directory is not None:
        from robot import leg_trial
        leg_trial.controller(directory)
    from spider import memory_map as grid

    extent = 2.8 if directory is None else 15.2
    cache = Path(os.environ["NUMBA_CACHE_DIR"])
    if (grid.EXTENT != extent or not cache.name.startswith(f"numba-{extent}-")
            or not Path(grid.cell._cache._cache_path).is_relative_to(cache)):
        raise ValueError("wrong compiled map")
    for x, y in ((0., 0.), (3., -3.), (-15.1, 15.1), (15.3, 0.)):
        if grid.cell(x, y) != grid.cell.py_func(x, y):
            raise ValueError(f"compiled cell differs at {(x, y)}")
    print("origin", grid.cell(0., 0.), cache.name, flush=True)


def run(directory, out, workers):
    from robot import view_route_trial as trial, view_route_walk as walk

    probe(directory)
    trial.survey(directory, out, trial.PILOT, workers)
    walk.main(directory, out, trial.PILOT, workers)


def pilot(directory, out, workers):
    out.mkdir(parents=True, exist_ok=False)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("SPIDER_", "NUMBA_CACHE_DIR"))}
    module = "robot.calibration_pilot"
    command = [sys.executable, "-u", "-m"]
    subprocess.run([*command, module, "--square"], check=True, env=env)
    for name, launcher in (("direct", []), ("profile", ["spider.profile", str(out / "pilot.prof")])):
        print(name, flush=True)
        subprocess.run([*command, *launcher, module, directory, out / name, "--workers", str(workers), "--run"],
                       check=True, env=env)
    for table in ("blocks.tsv", "offers.tsv", "controls.tsv", "returns.tsv", "gate.npz", "centre.npz"):
        data = (out / "direct" / table).read_bytes()
        if (out / "profile" / table).read_bytes() != data:
            raise ValueError(f"launchers disagree: {table}")
        print(table, sha256(data).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?")
    parser.add_argument("out", type=Path, nargs="?")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--square", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--run", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.square:
        probe(None)
    elif args.directory is None or args.out is None:
        parser.error("expected exp297 and an unused output directory")
    else:
        (run if args.run else pilot)(args.directory, args.out, args.workers)
