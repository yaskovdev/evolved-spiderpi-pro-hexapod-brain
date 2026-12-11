"""Saves the search's current mean (CMA-ES's mean of the population) of an evolve run as a brain, which is usually
more robust than the run's champion: python -m spider.population_mean RUN OUT writes OUT/champion.npz and OUT/args.json,
which `planner2d score`, `experiments` and `film2d` take like any run."""
import os
import pickle
import shutil
import sys

import numpy as np

run, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
with open(os.path.join(run, "es.pkl"), "rb") as f:
    es, _ = pickle.load(f)
brain = dict(np.load(os.path.join(run, "champion.npz")))
brain["params"] = np.asarray(es.mean)
np.savez(os.path.join(out, "champion.npz"), **brain)
shutil.copy(os.path.join(run, "args.json"), os.path.join(out, "args.json"))
