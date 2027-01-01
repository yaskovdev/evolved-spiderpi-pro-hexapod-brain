"""
Fine-tunes a forager in MuJoCo, with the walking brain on six legs (spider/forage.py), instead of the flat world's disc:
no gap between where it evolves and the robot's model. Slow (about 4 s an episode), so it starts from a forager evolved
in the flat world, with a small sigma, and runs the episodes in parallel. Fitness as in the flat world (how long it
lived, minus touching), plus the meal hint; the champion is chosen on TEST_SEEDS[8:16], so TEST_SEEDS[:8] stay for
comparing with the flat world's foragers (/tmp/fcmp2.sh, spider/forage.py).

    python -m spider.forage_mj --run runs/forage-mj-1 --init gaits/forage2.npz
"""
import argparse
import json
import pickle
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from spider.seeds import TRAIN_END
from spider import provenance

from spider import forage2d
from spider.forage import episode

TEST = forage2d.TEST_SEEDS[8:16]


def one(job):
    params, hidden, walking, seed, regrow, foods = job
    return episode(np.asarray(params), hidden, walking, seed, regrow=regrow, foods=foods)


def scores(pool, candidates, args, seeds, meal):
    jobs = [(c, args.hidden, args.walking, seed, args.regrow, args.foods) for c in candidates for seed in seeds]
    results = pool.map(one, jobs, chunksize=1)
    fitness = np.array([r["fitness"] + meal * r["meals"] for r in results]).reshape(len(candidates), len(seeds))
    return fitness.mean(axis=1), results


def main():
    import cma

    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--init", required=True, help="a forager from the flat world")
    parser.add_argument("--walking", default="gaits/omni3.npz")
    parser.add_argument("--generations", type=int, default=200)
    parser.add_argument("--population", type=int, default=16)
    parser.add_argument("--episodes", type=int, default=6)
    parser.add_argument("--sigma", type=float, default=0.05)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--meal", type=float, default=0.5, help="hint: fitness for every meal")
    parser.add_argument("--regrow", type=float, default=forage2d.REGROW)
    parser.add_argument("--foods", type=int, default=forage2d.FOODS)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    out = Path(args.run)
    state_file = out / "es.pkl"
    provenance.record(out)
    if state_file.exists():
        with open(state_file, "rb") as f:
            es, best_test = pickle.load(f)
        saved = json.loads((out / "args.json").read_text())
        for key in ("init", "walking", "meal", "regrow", "foods", "hidden"):
            setattr(args, key, saved[key])
        print(f"Resuming {out} at generation {es.countiter}")
    else:
        out.mkdir(parents=True, exist_ok=True)
        args.hidden = int(np.load(args.init)["hidden"])
        (out / "args.json").write_text(json.dumps(vars(args), indent=2))
        (out / "fitness.csv").write_text("generation,best,mean,test,sigma,seconds\n")
        es = cma.CMAEvolutionStrategy(forage2d.from_wanderer(args.init, args.hidden), args.sigma,
                                      {"popsize": args.population, "CMA_diagonal": True, "seed": args.seed,
                                       "verbose": -9})
        best_test = -float("inf")
    with Pool(args.workers) as pool:
        while es.countiter < args.generations:
            generation, start = es.countiter, time.time()
            seeds = np.random.default_rng(args.seed * 1_000_003 + generation).integers(
                0, TRAIN_END, args.episodes).tolist()
            candidates = es.ask()
            fitness, _ = scores(pool, candidates, args, seeds, args.meal)
            es.tell(candidates, (-fitness).tolist())
            test = ""
            if generation % 10 == 0 or es.countiter == args.generations:
                value, results = scores(pool, [np.asarray(es.mean)], args, TEST, 0.0)
                value = float(value[0])
                test = f"{value:.4f}"
                if value > best_test:
                    best_test = value
                    np.savez(out / "champion.npz", params=np.asarray(es.mean), hidden=args.hidden,
                             generation=generation, test=value)
                meals = np.mean([r["meals"] for r in results])
                print(f"gen {generation}: best {fitness.max():.2f} mean {fitness.mean():.2f} test {test} "
                      f"({meals:.1f} meals) ({time.time() - start:.0f} s)", flush=True)
            seconds = time.time() - start
            with open(out / "fitness.csv", "a") as f:
                f.write(f"{generation},{fitness.max():.4f},{fitness.mean():.4f},{test},{es.sigma:.4f},{seconds:.1f}\n")
            with open(state_file, "wb") as f:
                pickle.dump((es, best_test), f)
    print(f"Best test {best_test:.4f}, champion in {out / 'champion.npz'}")


if __name__ == "__main__":
    main()
