"""Pairs score runs arena by arena (planner2d score --each's files): per world, every arm against the first one on the
arenas both ran, the mean difference with its paired error, and the arenas it did better and worse on.

    python -m spider.paired runs/exp94/teacher-home.tsv runs/exp94/teacher-cone-home.tsv

Files NAME-K.tsv of one directory are parts K of arm NAME (see group), so an arm's parts are joined. Pairing takes out
how hard each arena is, most of a score's spread. Compare runs split alike (score's --episodes and --first): the
noise comes from one generator per batch of arenas, so only then is it the same.
"""
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

PART = re.compile(r"-\d+$")


def arenas(path):
    """The (world, seed)s a score's --each table ran: the file itself, or the .tsv beside it; None without one."""
    table = path.with_suffix(".tsv")
    if not table.exists():
        return None
    return {tuple(line.split("\t")[:2]) for line in table.read_text().splitlines()[1:]}


def group(paths):
    """{arm: [path, ...]}, the arms in the order given. Files NAME-K of one directory are parts K of arm NAME when their
    tables ran different arenas, as parts split with --first do (without tables, going by the names alone). Otherwise
    each keeps its whole name: exp95's teacher-2 and teacher-4 ran the same seeds in flats 2 and 4, and a file alone is
    no part. Arms named alike in different directories are named with their directory (exp95/teacher-4)."""
    paths = [Path(p) for p in dict.fromkeys(paths)]
    stems = [(p.parent, PART.sub("", p.stem)) for p in paths]
    parts = {}
    for stem in dict.fromkeys(stems):
        files = [p for p, s in zip(paths, stems) if s == stem]
        ran = [arenas(p) for p in files]
        parts[stem] = len(files) > 1 and (None in ran or sum(map(len, ran)) == len(set().union(*ran)))
    keys = [stem if parts[stem] else (p.parent, p.stem) for p, stem in zip(paths, stems)]
    unique = list(dict.fromkeys(keys))
    names = Counter(name for _, name in unique)
    labels = [name if names[name] == 1 else f"{parent.name}/{name}" for parent, name in unique]
    if len(set(labels)) < len(labels):
        labels = [str(parent / name) for parent, name in unique]
    label = dict(zip(unique, labels))
    arms = {}
    for p, key in zip(paths, keys):
        arms.setdefault(label[key], []).append(p)
    return arms


def load(paths):
    """{arm: {(world, seed): {column: value}}}, the arms in the order given (see group)."""
    arms = {}
    for arm, files in group(paths).items():
        rows = arms[arm] = {}
        for path in files:
            lines = path.read_text().splitlines()
            header = lines[0].split("\t")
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
