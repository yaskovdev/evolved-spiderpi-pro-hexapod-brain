"""The arenas' seeds by use (task-and-progress.md): training below TRAIN_END, the ratchet's comparisons from RATCHET
to VALIDATION - 1, validation from VALIDATION on. A seed draws the arena (chairs, mats, start, the start's charge):
each cell (a flat and a world) has its own block of CELL seeds in a range, so no two cells share an arena's draw.

    python -m spider.seeds ratchet worlds/train/3.json robust 100   # the seed of that cell's arena 100
"""

import argparse
import re
import sys

TRAIN_END = 2_000_000
RATCHET = 2_000_000
VALIDATION = 3_000_000
CELL = 10_000
WORLDS = ("nominal", "robust")
TRAIN_FLATS = 19
TEST_FLATS = 10


def flat_index(flat):
    """A flat's number among the cells: the home (worlds/flat.json) 0, training flat N N (N 1 to 10) or 10 + N (N 11 to
    TRAIN_FLATS, added 2.01 after the test's, so no seed drawn before moves), test flat N 10 + N (N 1 to TEST_FLATS)."""
    if flat.rstrip("/").endswith("worlds/flat.json") or flat == "home":
        return 0
    found = re.search(r"worlds/(train|test)/(\d+)\.json$", flat) or re.fullmatch(r"(t?)(\d+)", flat)
    if not found:
        raise ValueError(f"not a flat of the task: {flat}")
    number, test = int(found.group(2)), found.group(1) in ("test", "t")
    if not 1 <= number <= (TEST_FLATS if test else TRAIN_FLATS):
        raise ValueError(f"flat {number}: the cells hold training flats 1 to {TRAIN_FLATS} and test flats 1 to "
                         f"{TEST_FLATS}")
    return number + 10 if test or number > 10 else number


def cell_seed(use, flat, world, k):
    """The seed of arena k (0 to CELL - 1) of the cell (flat, world) in use's range ("ratchet" or "validation")."""
    base = {"ratchet": RATCHET, "validation": VALIDATION}[use]
    if not 0 <= k < CELL:
        raise ValueError(f"arena {k} outside a cell's {CELL}")
    seed = base + CELL * (len(WORLDS) * flat_index(flat) + WORLDS.index(world)) + k
    if use == "ratchet" and seed >= VALIDATION:
        raise ValueError("the ratchet's seeds run into validation's")
    return seed


def use_of(seed):
    """Which use a seed belongs to: "training", "ratchet" or "validation"."""
    return "training" if seed < TRAIN_END else "ratchet" if seed < VALIDATION else "validation"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("use", choices=("ratchet", "validation"))
    p.add_argument("flat", help="worlds/flat.json, worlds/train/N.json, worlds/test/N.json, home, N or tN")
    p.add_argument("world", choices=WORLDS)
    p.add_argument("k", type=int)
    a = p.parse_args(argv)
    print(cell_seed(a.use, a.flat, a.world, a.k))


if __name__ == "__main__":
    sys.exit(main())
