"""
Evolves walking brains with MAP-Elites (Mouret and Clune 2015), as Cully et al. (2015) did for a hexapod: instead of
one population climbing one fitness, an archive keeps the best brain for every way of walking, described by the share of
time each of the six feet is on the ground (5 levels each, 15625 cells). New brains are mutations and crossings
(iso+line, Vassiliades and Mouret 2018) of random elites, and a brain enters the archive if its cell is empty or it
beats the elite there. A search that only climbs settles on standing still; one that keeps every kind of shuffling
might step from one to the next until something walks.

Penalties are at full strength from the start: the archive, not a ramp, keeps the search from giving up. Every
--test-every iterations the best elites walk the test episodes; the best of them becomes champion.npz.
Resumes from the run directory.
"""
import argparse
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from spider.seeds import TRAIN_END
from spider import provenance

from spider.brains import BRAINS
from spider.evolve import TEST_SEEDS
from spider.walker import CONTROL_HZ, Walker, evaluate

LEVELS = 5

_walker = None


def walk(job):
    """For a process pool: (kind, params, hidden, seeds, seconds) -> (fitness, share of time each foot is down)."""
    global _walker
    if _walker is None:
        _walker = Walker()
    kind, params, hidden, seeds, seconds = job
    down = np.zeros(6)
    steps = 0

    def on_step(_):
        nonlocal steps
        steps += 1
        for i, g in enumerate(_walker.foot_order):
            down[i] += g in _walker.feet_down

    fitness = np.mean([_walker.episode(params, hidden, s, seconds, on_step=on_step, kind=kind) for s in seeds])
    # A brain that falls early stops walking: count the rest of the episode as lying with no foot down.
    total = max(steps, len(seeds) * seconds * CONTROL_HZ)
    return fitness, down / total


def cell(duty):
    return tuple(np.minimum((duty * LEVELS).astype(int), LEVELS - 1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default=None, help="the run directory; continues the run in it if there is one")
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--batch", type=int, default=240)
    parser.add_argument("--initial", type=int, default=2000, help="random brains to start the archive with")
    parser.add_argument("--brain", choices=sorted(BRAINS), default="flat")
    parser.add_argument("--hidden", type=int, default=16)
    parser.add_argument("--sigma", type=float, default=0.3, help="the spread of the random brains")
    parser.add_argument("--iso", type=float, default=0.02, help="the Gaussian mutation")
    parser.add_argument("--line", type=float, default=0.2, help="the step along the line between two elites")
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--test-every", type=int, default=20)
    parser.add_argument("--test-top", type=int, default=8)
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    run = Path(args.run or time.strftime("runs/%Y%m%d-%H%M%S"))
    archive_file = run / "archive.npz"
    archive = {}
    provenance.record(run)
    if archive_file.exists():
        settings = json.loads((run / "args.json").read_text())
        for key in ("brain", "hidden", "iso", "line", "episodes", "seconds", "batch"):
            setattr(args, key, settings[key])
        saved = np.load(archive_file)
        for c, f, p in zip(saved["cells"], saved["fitness"], saved["params"]):
            archive[tuple(c)] = (float(f), p)
        iteration, best_test = int(saved["iteration"]), float(saved["best_test"])
        print(f"Resuming {run} at iteration {iteration}")
    else:
        run.mkdir(parents=True, exist_ok=True)
        (run / "args.json").write_text(json.dumps(vars(args), indent=2))
        (run / "fitness.csv").write_text("iteration,cells,best,mean,test,seconds\n")
        iteration, best_test = 0, -float("inf")
    n = BRAINS[args.brain].parameter_count(args.hidden)
    print(f"Run {run}: {n} parameters, batch {args.batch}, {args.workers} workers")

    with Pool(args.workers) as pool:
        while iteration < args.iterations:
            start = time.time()
            rng = np.random.default_rng(args.seed * 1_000_003 + iteration)
            if iteration == 0:
                candidates = rng.normal(0, args.sigma, (args.initial, n))
            else:
                elites = [p for _, p in archive.values()]
                a = np.array([elites[i] for i in rng.integers(0, len(elites), args.batch)])
                b = np.array([elites[i] for i in rng.integers(0, len(elites), args.batch)])
                candidates = (a + rng.normal(0, args.iso, a.shape)
                              + rng.normal(0, args.line, (args.batch, 1)) * (b - a))
            seeds = rng.integers(0, TRAIN_END, args.episodes).tolist()
            results = pool.map(walk, [(args.brain, c, args.hidden, seeds, args.seconds) for c in candidates],
                               chunksize=4)
            for c, (f, duty) in zip(candidates, results):
                key = cell(duty)
                if key not in archive or f > archive[key][0]:
                    archive[key] = (f, c)
            iteration += 1

            fitness = np.array([f for f, _ in archive.values()])
            test = ""
            if iteration % args.test_every == 0 or iteration == args.iterations:
                top = sorted(archive.values(), key=lambda e: -e[0])[:args.test_top]
                jobs = [(args.brain, p, args.hidden, s, args.seconds, 1.0, 0.0) for _, p in top for s in TEST_SEEDS]
                tests = np.array(pool.map(evaluate, jobs)).reshape(len(top), len(TEST_SEEDS)).mean(axis=1)
                i = int(tests.argmax())
                test = f"{tests[i]:.4f}"
                if tests[i] > best_test:
                    best_test = float(tests[i])
                    np.savez(run / "champion.npz", params=top[i][1], hidden=args.hidden, brain=args.brain,
                             generation=iteration, test=best_test)
            seconds = time.time() - start
            with open(run / "fitness.csv", "a") as f:
                f.write(f"{iteration},{len(archive)},{fitness.max():.4f},{fitness.mean():.4f},{test},{seconds:.1f}\n")
            print(f"iteration {iteration}: {len(archive)} cells, best {fitness.max():.3f} mean {fitness.mean():.3f}"
                  + (f" test {test}" if test else "") + f" ({seconds:.1f} s)", flush=True)
            np.savez(run / "archive.tmp.npz", cells=np.array(list(archive.keys())),
                     fitness=np.array([f for f, _ in archive.values()]),
                     params=np.array([p for _, p in archive.values()]), iteration=iteration, best_test=best_test)
            (run / "archive.tmp.npz").replace(archive_file)
    print(f"Best test {best_test:.4f}, champion in {run}/champion.npz")


if __name__ == "__main__":
    main()
