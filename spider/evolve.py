"""
Evolves a walking brain with separable CMA-ES (pycma with a diagonal covariance): every generation all candidates walk
the same randomised episodes, and the distribution moves towards the better ones. Every --test-every generations the
mean walks fixed test episodes; the best tested mean becomes champion.npz. Resumes from the run directory.

The penalties for unrealistic walking are off for --warmup generations (none by default) and then grow over --ramp
generations: at full strength from the start they make standing still the best a random brain can do. With
--assist-fade, a hand holds the body up at first and lets go gradually. Tests always use the full penalties and no hand.
With --terrain, training and tests are on rough ground with bumps up to that height (m).
"""
import argparse
import json
import os
import pickle
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

warnings.filterwarnings("ignore", message="Could not import matplotlib")
import cma  # noqa: E402
import numpy as np

from spider.tripod import imitate
from spider.brains import BRAINS
from spider.walker import evaluate

TEST_SEEDS = list(range(1_000_000, 1_000_016))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default=None, help="the run directory; continues the run in it if there is one")
    parser.add_argument("--generations", type=int, default=1000)
    parser.add_argument("--population", type=int, default=48)
    parser.add_argument("--brain", choices=sorted(BRAINS), default="flat")
    parser.add_argument("--hidden", type=int, default=16)
    parser.add_argument("--sigma", type=float, default=0.3)
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--test-every", type=int, default=10)
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--ramp", type=int, default=300)
    parser.add_argument("--assist-fade", type=int, default=0,
                        help="a hand holds the body up, at first fully, letting go over this many generations")
    parser.add_argument("--terrain", type=float, default=0.0, help="the height of the bumps of rough ground (m)")
    parser.add_argument("--start", default="zero",
                        help="where the search starts: zero weights, tripod (a brain imitating spider/tripod.py) or "
                             "the path of a saved brain of the same kind")
    args = parser.parse_args()

    run = Path(args.run or time.strftime("runs/%Y%m%d-%H%M%S"))
    state_file = run / "es.pkl"
    if state_file.exists():
        with open(state_file, "rb") as f:
            es, best_test = pickle.load(f)
        settings = json.loads((run / "args.json").read_text())
        args.hidden = settings["hidden"]
        args.brain = settings.get("brain", "flat")
        args.assist_fade = settings.get("assist_fade", 0)
        args.warmup = settings.get("warmup", 0)
        args.ramp = settings.get("ramp", 0)
        args.terrain = settings.get("terrain", 0.0)
        print(f"Resuming {run} at generation {es.countiter}")
    else:
        run.mkdir(parents=True, exist_ok=True)
        (run / "args.json").write_text(json.dumps(vars(args), indent=2))
        (run / "fitness.csv").write_text("generation,best,mean,test,sigma,seconds\n")
        n = BRAINS[args.brain].parameter_count(args.hidden)
        if args.start == "tripod" and args.brain != "flat":
            parser.error("--start tripod needs --brain flat")
        if args.start == "zero":
            x0 = np.zeros(n)
        elif args.start == "tripod":
            x0 = imitate(args.hidden)[0]
        else:
            saved = np.load(args.start)
            if str(saved["brain"]) != args.brain or int(saved["hidden"]) != args.hidden:
                parser.error(f"{args.start} is not a {args.brain} brain with {args.hidden} hidden units")
            x0 = saved["params"]
        es = cma.CMAEvolutionStrategy(
            x0, args.sigma,
            {"popsize": args.population, "CMA_diagonal": True, "seed": args.seed, "verbose": -9},
        )
        best_test = -float("inf")
    print(f"Run {run}: {es.N} parameters, population {es.popsize}, {args.workers} workers")

    with Pool(args.workers) as pool:
        while es.countiter < args.generations:
            generation = es.countiter
            start = time.time()
            rng = np.random.default_rng(args.seed * 1_000_003 + generation)
            seeds = rng.integers(0, 2 ** 31, args.episodes).tolist()
            candidates = es.ask()
            strictness = min(1.0, max(0.0, (generation - args.warmup) / max(args.ramp, 1)))
            assist = max(0.0, 1 - generation / args.assist_fade) if args.assist_fade else 0.0
            jobs = [(args.brain, np.asarray(c), args.hidden, s, args.seconds, strictness, assist, args.terrain)
                    for c in candidates for s in seeds]
            scores = np.array(pool.map(evaluate, jobs, chunksize=2)).reshape(len(candidates), len(seeds))
            fitness = scores.mean(axis=1)
            es.tell(candidates, (-fitness).tolist())

            test = ""
            if generation % args.test_every == 0 or es.countiter == args.generations:
                mean = np.asarray(es.mean)
                test_value = float(np.mean(pool.map(evaluate, [(args.brain, mean, args.hidden, s, args.seconds, 1.0, 0.0, args.terrain)
                                                          for s in TEST_SEEDS])))
                test = f"{test_value:.4f}"
                if test_value > best_test:
                    best_test = test_value
                    np.savez(run / "champion.npz", params=mean, hidden=args.hidden, brain=args.brain, generation=generation, test=test_value)
            np.savez(run / "best.npz", params=np.asarray(candidates[int(fitness.argmax())]), hidden=args.hidden,
                     brain=args.brain)
            seconds = time.time() - start
            with open(run / "fitness.csv", "a") as f:
                f.write(f"{generation},{fitness.max():.4f},{fitness.mean():.4f},{test},{es.sigma:.4f},{seconds:.1f}\n")
            print(f"gen {generation}: best {fitness.max():.3f} mean {fitness.mean():.3f} sigma {es.sigma:.3f}"
                  + (f" test {test}" if test else "") + f" ({seconds:.1f} s)", flush=True)
            with open(state_file.with_suffix(".tmp"), "wb") as f:
                pickle.dump((es, best_test), f)
            state_file.with_suffix(".tmp").replace(state_file)
    print(f"Best test {best_test:.4f}, champion in {run}/champion.npz")


if __name__ == "__main__":
    main()
