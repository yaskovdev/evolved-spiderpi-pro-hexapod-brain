"""Saves the search's current mean (CMA-ES's mean of the population) of an evolve run as a brain, which is usually
more robust than the run's champion: python -m spider.population_mean RUN OUT [--at GEN] writes OUT/champion.npz,
OUT/args.json, which `planner2d score`, `experiments` and `film2d` take like any run, and OUT/about.txt. With --at it
waits till the run has finished generation GEN (the row GEN of its fitness.csv), and fails if the run is past it: the
run keeps only its last generation's mean."""
import argparse
import os
import pickle
import shutil
import sys
import time

import numpy as np

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("run")
parser.add_argument("out")
parser.add_argument("--at", type=int, help="the generation to save: waits for it")
args = parser.parse_args()


def state():
    # The run replaces its es.pkl whole after every generation (planner2d.evolve), so it is never read half-written.
    with open(os.path.join(args.run, "es.pkl"), "rb") as f:
        return pickle.load(f)[0]


es = state()
while args.at is not None and es.countiter <= args.at:
    time.sleep(5)
    es = state()
generation = es.countiter - 1
if args.at is not None and generation != args.at:
    sys.exit(f"{args.run} is past generation {args.at}: at {generation}")
os.makedirs(args.out, exist_ok=True)
brain = dict(np.load(os.path.join(args.run, "champion.npz")))
brain["params"] = np.asarray(es.mean)
np.savez(os.path.join(args.out, "champion.npz"), **brain)
shutil.copy(os.path.join(args.run, "args.json"), os.path.join(args.out, "args.json"))
with open(os.path.join(args.out, "about.txt"), "w") as f:
    f.write(f"Population mean of {args.run} at generation {generation}, taken {time.strftime('%Y-%m-%d %H:%M')} with "
            f"spider.population_mean.\n")
print(f"{args.out}: the mean of {args.run} at generation {generation}")
