"""Pairs score runs arena by arena (planner2d score --each's files): per world, every arm against the first one on the
arenas both ran, the mean difference with its paired error, and the arenas it did better and worse on.

    python -m spider.paired runs/exp94/teacher-home.tsv runs/exp94/teacher-cone-home.tsv

A file NAME-K.tsv is part K of arm NAME (as in spider.score_parts), so an arm's parts are joined. Pairing takes out
how hard each arena is, most of a score's spread. Compare runs split alike (score's --episodes and --first): the
noise comes from one generator per batch of arenas, so only then is it the same.
"""
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def load(paths):
    """{arm: {(world, seed): {column: value}}}, the arms in the order given."""
    arms = defaultdict(dict)
    for path in paths:
        lines = Path(path).read_text().splitlines()
        header = lines[0].split("\t")
        rows = arms[re.sub(r"-\d+$", "", Path(path).stem)]
        for line in lines[1:]:
            cells = line.split("\t")
            rows[cells[0], int(cells[1])] = dict(zip(header[2:], map(float, cells[2:])))
    return arms


def main(paths=None):
    arms = load(paths or sys.argv[1:])
    names = list(arms)
    base = arms[names[0]]
    for world in ("nominal", "robust"):
        for name in names[1:]:
            keys = sorted(k for k in arms[name] if k[0] == world and k in base)
            if not keys:
                continue
            a, b = ({column: np.array([arm[k][column] for k in keys]) for column in ("fitness", "lived")}
                    for arm in (base, arms[name]))
            d = b["fitness"] - a["fitness"]
            error = d.std(ddof=1) / np.sqrt(d.size) if d.size > 1 else np.nan
            print(f"{world:7s} {name} - {names[0]} on {d.size} arenas: {d.mean():+.3f} ± {error:.3f} "
                  f"({b['fitness'].mean():.3f} against {a['fitness'].mean():.3f}), better on {np.sum(d > 5e-4)}, "
                  f"worse on {np.sum(d < -5e-4)}; lived {np.mean(b['lived'] - a['lived']):+.0f} s")


if __name__ == "__main__":
    main()
