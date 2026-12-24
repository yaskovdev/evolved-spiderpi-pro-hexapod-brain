"""
The experiments of the wiki's Experiments page on the disc: a brain (memory1, gaits/memory1.npz, unless --brain) in
changed worlds, over ten arenas, step by step. `python -m spider.experiments N` prints experiment N's table.
"""
import argparse

import numpy as np

from spider import forage2d, planner2d, world2d

BRAIN = "gaits/memory1.npz"
WANDER = None
SEEDS = range(1000001, 1000011)
SECONDS = 900


def episode(seed, **world):
    z = np.load(BRAIN)
    w = planner2d.settings(BRAIN, argparse.Namespace(device="cpu"))
    agent = (Wanderer(WANDER) if WANDER else
             planner2d.make_reflex(planner2d.Model(w.model, "cpu"), np.atleast_2d(z["params"]), 1, w.life,
                                   hidden=w.hidden, occlude=bool(getattr(w, "occlude", False)),
                                   cone=bool(getattr(w, "sonar_cone", False)),
                                   charged=int(getattr(w, "sense_charged", False) or 0)))
    _, track = forage2d.run(None, 0, [seed], record=True, regrow=w.regrow, margin=w.margin, foods=w.foods, heat=True,
                            life=w.life, seconds=SECONDS, agent=agent, **{"standoff": w.standoff, "pad": w.pad, "still": w.rest, "charge": w.charge, **world})
    (half, _, _), tags, normals = forage2d.world([seed], w.foods)
    tags = tags + (world.get("standoff", w.standoff) or 0.0) * normals
    track = {k: v[0] for k, v in track.items()}
    track["time"] = np.arange(len(track["pos"])) * forage2d.DT
    track["tag"] = np.linalg.norm(track["pos"][:, None] - tags[0][None], axis=2).argmin(1)
    return track, half[0], tags[0], normals[0]


class Wanderer:
    """A flat world's wanderer (world2d, sonar only) that, once it sees a tag, turns to it and walks up to it to eat:
    a search with no map and no plan."""
    copies = 1

    def __init__(self, brain):
        z = np.load(brain)
        self.brain = world2d.HigherBrain(z["params"], int(z["hidden"]))

    def __call__(self, s):
        command = self.brain(float(s["reading"][0]))
        if s["seen"][0]:
            bearing, distance = float(s["bearing"][0]), float(s["distance"][0])
            command = np.array([np.clip(2 * bearing, -1, 1), float(distance > 0.35 and abs(bearing) < 0.4), 0.0])
        return command[None]


def lived(track):
    return (track["battery"] > 0).sum() * forage2d.DT


def crossings(sides, track, when=True):
    """How often the robot went from one side of the barrier to the other while alive (a flat robot still drifts)."""
    s = sides[when & (track["battery"] > 0)]
    return int((s[1:] != s[:-1]).sum())


def side(track, half, tags, normals, pair, clear):
    """Which side of the barrier's line between the pair each step is (+: the second tag's), and whether the line
    really parts the tags (the first tag's approach well behind it)."""
    posts = forage2d.barrier(half, tags[pair], normals[pair], clear)
    a, b = tags[pair] + 2 * forage2d.RADIUS * normals[pair]
    along = (b - a) / np.linalg.norm(b - a)
    middle = posts.mean(0)
    return np.sign((track["pos"] - middle) @ along), (a - middle) @ along < -0.4


def removed():
    """1: tags 1 and 2 taken away at 300 s."""
    for label, remove in (("four tags", None), ("tags 1, 2 removed at 300 s", (300, [1, 2]))):
        print(label + ": seed, meals before 300 s, after, at each tag after, lived (s), lowest battery after")
        for seed in SEEDS:
            t, *_ = episode(seed, remove=remove)
            late = t["time"] >= 300
            print(" ", seed, t["ate"][~late].sum(), t["ate"][late].sum(),
                  [int((t["ate"] & late & (t["tag"] == k)).sum()) for k in range(4)], round(lived(t)),
                  round(float(t["battery"][late].min()), 2))


def barrier_later():
    """2: tags 1 and 2 taken away at 300 s, a barrier between 0 and 3 at 450 s."""
    for label, block in (("tags 1, 2 removed at 300 s", None), ("and a barrier at 450 s", (450, [0, 3]))):
        print(label + ": seed, meals at tag 0 after 450 s, at tag 3, lived (s), touching (s), crossings")
        for seed in SEEDS:
            t, half, tags, normals = episode(seed, remove=(300, [1, 2]), block=block)
            late = t["time"] >= 450
            s, _ = side(t, half, tags, normals, [0, 3], 0.0)
            print(" ", seed, *[int((t["ate"] & late & (t["tag"] == k)).sum()) for k in (0, 3)], round(lived(t)),
                  round(t["touched"][late].sum() * forage2d.DT, 1), crossings(s, t, late))


def born_behind():
    """3: only tags 0 and 3, a barrier between them from the start; the robot starts on the second's side."""
    print("seed, pair, meals at the near tag, at the far tag, lived (s), touching (s), crossings, counts")
    for seed in SEEDS:
        for pair in ([0, 3], [3, 0]):
            t, half, tags, normals = episode(seed, remove=(0, [1, 2]), block=(0, pair))
            s, valid = side(t, half, tags, normals, pair, forage2d.BARRIER_CLEAR)
            print(" ", seed, pair, *[int((t["ate"] & (t["tag"] == k)).sum()) for k in pair[::-1]], round(lived(t)),
                  round(t["touched"].sum() * forage2d.DT, 1), crossings(s, t), valid)


def alone():
    """4: the only tag behind a barrier from the start; and, to compare, the only tag without a barrier."""
    print("behind the barrier: seed, pair, meals, lived (s), first seen (s), first on the tag's side (s), counts")
    for seed in SEEDS:
        for pair in ([0, 3], [3, 0]):
            t, half, tags, normals = episode(seed, remove=(0, [1, 2, pair[1]]), block=(0, pair))
            s, valid = side(t, half, tags, normals, pair, forage2d.BARRIER_CLEAR)
            alive = t["battery"] > 0
            seen, over = t["time"][t["seen"].astype(bool) & alive], t["time"][(s < 0) & alive]
            print(" ", seed, pair, t["ate"].sum(), round(lived(t)), round(seen[0]) if len(seen) else None,
                  round(over[0]) if len(over) else None, valid)
    print("no barrier: seed, the tag kept, meals, lived (s), first seen (s), farthest from the start in 120 s (m)")
    for seed in SEEDS:
        for keep in (0, 3):
            t, *_ = episode(seed, remove=(0, [k for k in range(4) if k != keep]))
            alive = t["battery"] > 0
            seen = t["time"][t["seen"].astype(bool) & alive]
            print(" ", seed, keep, t["ate"].sum(), round(lived(t)), round(seen[0]) if len(seen) else None,
                  round(float(np.linalg.norm(t["pos"][alive & (t["time"] < 120)], axis=1).max()), 2))


def main():
    global BRAIN, WANDER
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", type=int, choices=(1, 2, 3, 4))
    parser.add_argument("--brain", default=BRAIN, help="a reflex with memory (its run's or saved world is used)")
    parser.add_argument("--wander", help="instead, a flat world's wanderer (world2d) that eats what it sees, in "
                                         "--brain's world")
    args = parser.parse_args()
    BRAIN, WANDER = args.brain, args.wander
    [removed, barrier_later, born_behind, alone][args.experiment - 1]()


if __name__ == "__main__":
    main()
