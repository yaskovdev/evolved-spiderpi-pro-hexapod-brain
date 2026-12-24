"""
The held-out test (wiki Experiments, experiment 9): brains in changes to the world evolution never saw, over ten arenas
that were never used in evolution or its tests. `python -m spider.heldout gaits/memory1.npz gaits/memory2.npz hand`
prints, for each brain and change, the mean over the arenas of the test score (lived/60 - contact), meals, lived (s)
and touching (s). "hand" is the hand-written baseline untuned; a tuned one is a saved champion like any other.
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from spider import forage2d, planner2d

SEEDS = range(2000001, 2000011)
SECONDS = 900
SETTINGS = "gaits/memory2.npz"

CHANGES = {
    "none": {},
    "gap on the near side": dict(remove=(0, [1, 2]), block=(0, [0, 3], True)),
    "food back at 300 s": dict(remove=(0, [1, 2, 3]), restore=(300, [1, 2, 3])),
    "food moves at 300 s": dict(remove=(0, [1, 2, 3]), move=(300, 0, 0.0)),
    "food slow to grow": dict(regrow=120),
    "arena 1.3 times larger": dict(grow=1.3),
}


def brain(path):
    if path == "hand":
        return np.zeros(planner2d.RULES), planner2d.settings(SETTINGS, argparse.Namespace(device="cpu"))
    return np.load(path)["params"], planner2d.settings(path, argparse.Namespace(device="cpu"))


def record(path, change, seed, seconds=SECONDS):
    """The brain's episode in the seed's arena with the change: run's track, for the one episode."""
    params, w = brain(path)
    world = dict(CHANGES[change])
    regrow = world.pop("regrow", w.regrow)
    if "move" in world:
        # Along its wall, as far from where it was as it can be with the way to it clear.
        (half, centres, radii), tags, normals = forage2d.world([seed], w.foods)
        g, k = world.get("grow", 1.0), world["move"][1]
        options = forage2d.reachable(half[0] * g, centres[0] * g, radii[0], normals[0, k])
        was = tags[0, k] @ np.array([normals[0, k, 1], normals[0, k, 0]])
        best = options[np.abs(options - was).argmax()] if len(options) else was
        world["move"] = (world["move"][0], k, best)
    agent = planner2d.make_reflex(planner2d.Model(w.model, "cpu"), np.atleast_2d(params), 1, w.life, hidden=w.hidden,
                                      occlude=bool(getattr(w, "occlude", False)),
                                      cone=bool(getattr(w, "sonar_cone", False)),
                                      charged=int(getattr(w, "sense_charged", False) or 0))
    _, track = forage2d.run(None, 0, [seed], record=True, regrow=regrow, margin=w.margin, foods=w.foods, heat=True,
                            life=w.life, seconds=seconds, agent=agent, **{"standoff": w.standoff, "pad": w.pad, "still": w.rest, "charge": w.charge, **world})
    return track


def episode(path, change, seed):
    track = record(path, change, seed)
    lived = float((track["battery"][0] > 0).sum() * forage2d.DT)
    touching = float(track["touched"][0].sum() * forage2d.DT)
    return lived / 60 - touching, int(track["ate"][0].sum()), lived, touching


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("brains", nargs="+")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    jobs = [(b, c, s) for b in args.brains for c in CHANGES for s in SEEDS]
    with ProcessPoolExecutor(args.workers) as pool:
        results = dict(zip(jobs, pool.map(episode, *zip(*jobs))))
    print("| Change | " + " | ".join(args.brains) + " |")
    print("|---" * (len(args.brains) + 1) + "|")
    for c in CHANGES:
        cells = []
        for b in args.brains:
            m = np.mean([results[b, c, s] for s in SEEDS], axis=0)
            cells.append(f"{m[0]:.1f} ({m[1]:.0f} meals, {m[2]:.0f} s, {m[3]:.0f} s touching)")
        print(f"| {c} | " + " | ".join(cells) + " |")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
