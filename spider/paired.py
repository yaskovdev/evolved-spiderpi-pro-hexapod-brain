"""Pairs score runs arena by arena (planner2d score --each's files): per world, every arm against the first one on the
arenas both ran, the mean difference with its paired error, and the arenas it did better and worse on.

    python -m spider.paired runs/exp94/teacher-home.tsv runs/exp94/teacher-cone-home.tsv
    python -m spider.paired runs/exp111/U3.tsv runs/exp113/PU-s1.tsv+runs/exp113/PU-s2.tsv+runs/exp113/PU-s3.tsv
    python -m spider.paired --cells runs/exp120/exp120-X0U3W-{}-s7200.tsv runs/exp122/exp122-X0U3WK-{}-s7200.tsv

Files NAME-K.tsv of one directory are parts K of arm NAME (see group), so an arm's parts are joined. Files joined with
+ are one arm, their mean arena by arena (the seeds of one brain, say). Pairing takes out how hard each arena is, most
of a score's spread. Compare runs split alike (score's --episodes and --first): the noise comes from one generator per
batch of arenas, so only then is it the same.

With --cells each file names a cell's table with {} (flat and k: home-k0, 1-k05, ...): the arms are paired per arena in
each cell all of them ran, then averaged over the cells, the error the cells' errors combined (their arenas are apart),
with the cells each arm won and lost by twice their error. --columns fitness,gained,hits,contact_awake splits an energy
fitness's difference into the energy gained and what the blows and the touching cost (see read).
"""
import argparse
import glob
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


def read(path):
    """{(world, seed): {column: value}} of one --each table. A table of the energy fitness also gets gained, the energy
    gained (offspring + end - start): fitness - gained is then the price of the touching and the blows, which go by
    contact_awake (or contact) and hits, the blows' weight (not blows, their number), at 60 / life times collision and
    hit (forage2d.energy_of)."""
    lines = Path(path).read_text().splitlines()
    header = lines[0].split("\t")
    rows = {(cells[0], int(cells[1])): dict(zip(header[2:], map(float, cells[2:])))
            for cells in (line.split("\t") for line in lines[1:])}
    if {"offspring", "end", "start"} <= set(header):
        for row in rows.values():
            row["gained"] = row["offspring"] + row["end"] - row["start"]
    return rows


def table(given):
    """One arm's {(world, seed): {column: value}}: a file, or files joined with + (their mean arena by arena on the
    arenas all of them ran)."""
    tables = [read(p) for p in given.split("+")]
    keys = sorted(set.intersection(*map(set, tables)))
    return {k: {column: float(np.mean([t[k][column] for t in tables])) for column in tables[0][k]} for k in keys}


def load(paths):
    """{arm: {(world, seed): {column: value}}}, the arms in the order given (see group). Files joined with + are one
    arm, their mean arena by arena on the arenas all of them ran (the seeds of one brain, say)."""
    paths = [str(p) for p in paths]
    groups = group([p for p in paths if "+" not in p])
    arm_of = {path: arm for arm, files in groups.items() for path in files}
    arms = {}
    for given in paths:
        if "+" in given:
            files = given.split("+")
            arms[f"{Path(files[0]).stem} (mean of {len(files)})"] = table(given)
        elif arm_of[Path(given)] not in arms:
            arm = arm_of[Path(given)]
            arms[arm] = {k: row for path in groups[arm] for k, row in read(path).items()}
    return arms


def cells(patterns):
    """{cell: [each arm's path]} for paths with {} where the cell goes: the cells whose files all arms have."""
    first = patterns[0].split("+")[0]
    if any(part.count("{}") != 1 for pattern in patterns for part in pattern.split("+")):
        sys.exit("--cells: every file needs one {} where the cell goes")
    head, tail = first.split("{}")
    found = sorted(p[len(head):len(p) - len(tail)] for p in glob.glob(glob.escape(head) + "*" + glob.escape(tail)))
    return {c: [p.replace("{}", c) for p in patterns] for c in found
            if all(Path(f.replace("{}", c)).exists() for p in patterns for f in p.split("+"))}


SECONDS = ("lived", "touched", "awake", "asleep")


def by_cells(patterns, columns):
    """Per world, each arm against the first, paired per arena in each cell, then over the cells."""
    found = cells(patterns)
    if not found:
        sys.exit("--cells: no cell has every arm's files")
    names = [Path(p.split("+")[0]).stem + (f" (mean of {p.count('+') + 1})" if "+" in p else "") for p in patterns]
    tables = {c: [table(p) for p in paths] for c, paths in found.items()}
    have = [list(next(iter(t.values()))) for ts in tables.values() for t in ts if t]
    missing = [col for col in columns if not all(col in h for h in have)]
    if missing:
        sys.exit(f"--columns: {', '.join(missing)} not in every table; the columns: {', '.join(have[0])}")
    for world in ("nominal", "robust"):
        for i in range(1, len(patterns)):
            per, arenas = {}, 0
            for c, (base, arm) in ((c, (t[0], t[i])) for c, t in tables.items()):
                keys = [k for k in base if k[0] == world and k in arm]
                if len(keys) < 2:
                    continue
                arenas += len(keys)
                d = {col: np.array([arm[k][col] - base[k][col] for k in keys]) for col in columns}
                per[c] = {col: (v.mean(), v.std(ddof=1) / np.sqrt(v.size)) for col, v in d.items()}
            if not per:
                continue
            parts = []
            for col in columns:
                m = np.mean([v[col][0] for v in per.values()])
                e = np.sqrt(np.sum([v[col][1] ** 2 for v in per.values()])) / len(per)
                if col in SECONDS:
                    parts.append(f"{col} {m:+.0f} ± {e:.0f} s")
                else:
                    parts.append(f"{col} {m:+.3f} ± {e:.3f}")
                if col == columns[0]:
                    won = sum(v[col][0] > 2 * v[col][1] for v in per.values())
                    lost = sum(v[col][0] < -2 * v[col][1] for v in per.values())
                    parts[-1] += f", cells won {won}, lost {lost}"
            print(f"{world:7s} {names[i]} - {names[0]} over {len(per)} cells, {arenas} arenas: " + "; ".join(parts))
            print("    " + ", ".join(f"{c} {v[columns[0]][0]:+.3f} ± {v[columns[0]][1]:.3f}"
                                     + ("*" if abs(v[columns[0]][0]) > 2 * v[columns[0]][1] else "")
                                     for c, v in per.items()))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("tables", nargs="+", help="the arms' tables, the first the one the others are paired against")
    p.add_argument("--cells", action="store_true", help="the tables name a cell with {}: pair per cell, then over them")
    p.add_argument("--columns", default="fitness,lived",
                   help="with --cells, the columns to pair, comma-separated: the first counts the cells won and lost")
    args = p.parse_args(argv)
    if args.cells:
        by_cells(args.tables, args.columns.split(","))
        return
    arms = load(args.tables)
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
