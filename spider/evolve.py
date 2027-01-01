"""
Evolves a walking brain with separable CMA-ES (pycma with a diagonal covariance): every generation all candidates walk
the same randomised episodes, and the distribution moves towards the better ones. Every --test-every generations the
mean walks fixed test episodes; the best tested mean becomes champion.npz. Resumes from the run directory.

The penalties for unrealistic walking are off for --warmup generations (none by default) and then grow over --ramp
generations: at full strength from the start they make standing still the best a random brain can do. With
--assist-fade, a hand holds the body up at first and lets go gradually. Tests always use the full penalties and no hand.
With --terrain, training and tests are on rough ground with bumps up to that height (m). --smooth penalises jerky
commands (in training and tests). With --task turn, the brain
(--brain steer) is asked to turn left, go straight and turn right in turn (spider/walker.py); with --task omni, the
brain (--brain omni) is asked for any turn and move. --start with a brain that hears fewer commands (modular, steer)
starts from that brain, deaf to the new commands at first.

With --gpu the episodes walk on the GPU (spider/mjx_walker.py): thousands at once, so a population in the thousands
costs little more than one of 48. Stopping a run at any time loses at most the generation it was in.
"""
import argparse
import json
import os
import pickle
import time
import warnings
from contextlib import nullcontext
from multiprocessing import Pool
from pathlib import Path

warnings.filterwarnings("ignore", message="Could not import matplotlib")
import cma  # noqa: E402
import numpy as np

from spider.seeds import TRAIN_END
from spider import provenance

from spider.tripod import imitate
from spider.brains import BRAINS, WIDER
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
    parser.add_argument("--task", choices=("walk", "turn", "omni"), default="walk")
    parser.add_argument("--smooth", type=float, default=0.0,
                        help="the weight of the penalty for jerky commands (spider/walker.py)")
    parser.add_argument("--gpu", action="store_true", help="walk the episodes on the GPU with MJX")
    parser.add_argument("--start", default="zero",
                        help="where the search starts: zero weights, tripod (a brain imitating spider/tripod.py) or "
                             "the path of a saved brain of the same kind")
    args = parser.parse_args()

    run = Path(args.run or time.strftime("runs/%Y%m%d-%H%M%S"))
    state_file = run / "es.pkl"
    provenance.record(run)
    if state_file.exists():
        with open(state_file, "rb") as f:
            es, best_test = pickle.load(f)
        # The run goes on as it started; only how long, and on what, can change. Runs older than some settings
        # had them off.
        settings = {"brain": "flat", "assist_fade": 0, "warmup": 0, "ramp": 0, "terrain": 0.0, "task": "walk",
                    "smooth": 0.0}
        settings.update(json.loads((run / "args.json").read_text()))
        for key, value in settings.items():
            if key not in ("run", "generations", "workers", "gpu"):
                setattr(args, key, value)
        print(f"Resuming {run} at generation {es.countiter}")
    else:
        run.mkdir(parents=True, exist_ok=True)
        (run / "args.json").write_text(json.dumps(vars(args), indent=2))
        (run / "fitness.csv").write_text("generation,best,mean,test,sigma,seconds\n")
        n = BRAINS[args.brain].parameter_count(args.hidden)
        if args.start == "tripod" and args.brain != "flat":
            parser.error("--start tripod needs --brain flat")
        if args.task == "turn" and args.brain not in ("steer", "omni"):
            parser.error("--task turn needs --brain steer or omni")
        if args.task == "omni" and args.brain != "omni":
            parser.error("--task omni needs --brain omni")
        if args.start == "zero":
            x0 = np.zeros(n)
        elif args.start == "tripod":
            x0 = imitate(args.hidden)[0]
        else:
            saved = np.load(args.start)
            kind = str(saved["brain"]) if "brain" in saved.files else "flat"
            if int(saved["hidden"]) != args.hidden or not (kind == args.brain or (kind, args.brain) in WIDER):
                parser.error(f"{args.start} is not a {args.brain} brain with {args.hidden} hidden units")
            x0 = saved["params"] if kind == args.brain else WIDER[kind, args.brain](saved["params"], args.hidden)
        es = cma.CMAEvolutionStrategy(
            x0, args.sigma,
            {"popsize": args.population, "CMA_diagonal": True, "seed": args.seed, "verbose": -9},
        )
        best_test = -float("inf")
    print(f"Run {run}: {es.N} parameters, population {es.popsize}, "
          + ("on the GPU" if args.gpu else f"{args.workers} workers"))

    with (nullcontext() if args.gpu else Pool(args.workers)) as pool:
        if args.gpu:
            from spider.mjx_walker import gpu_walker
            walker = gpu_walker(args.terrain > 0)

        def walk(candidates, seeds, strictness, assist):
            """Fitness of each candidate in each seed's episode: candidates x seeds."""
            if args.gpu:
                return walker.evaluate(args.brain, args.hidden, candidates, seeds, args.seconds, strictness, assist,
                                       args.terrain, task=args.task, smooth=args.smooth)
            jobs = [(args.brain, np.asarray(c), args.hidden, s, args.seconds, strictness, assist, args.terrain,
                     args.task, args.smooth)
                    for c in candidates for s in seeds]
            return np.array(pool.map(evaluate, jobs, chunksize=2)).reshape(len(candidates), len(seeds))

        while es.countiter < args.generations:
            generation = es.countiter
            start = time.time()
            rng = np.random.default_rng(args.seed * 1_000_003 + generation)
            seeds = rng.integers(0, TRAIN_END, args.episodes).tolist()
            candidates = es.ask()
            strictness = min(1.0, max(0.0, (generation - args.warmup) / max(args.ramp, 1)))
            assist = max(0.0, 1 - generation / args.assist_fade) if args.assist_fade else 0.0
            scores = walk(candidates, seeds, strictness, assist)
            fitness = scores.mean(axis=1)
            es.tell(candidates, (-fitness).tolist())

            test = ""
            if generation % args.test_every == 0 or es.countiter == args.generations:
                mean = np.asarray(es.mean)
                test_value = float(np.mean(walk([mean], TEST_SEEDS, 1.0, 0.0)))
                test = f"{test_value:.4f}"
                if test_value > best_test:
                    best_test = test_value
                    np.savez(run / "champion.npz", params=mean, hidden=args.hidden, brain=args.brain, task=args.task,
                             generation=generation, test=test_value)
            np.savez(run / "best.npz", params=np.asarray(candidates[int(fitness.argmax())]), hidden=args.hidden,
                     brain=args.brain, task=args.task)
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
