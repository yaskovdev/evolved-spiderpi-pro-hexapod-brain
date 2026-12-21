"""What a walk to a plate costs, from film traces (planner2d film --trace): each stretch awake between lying down that
aims at a plate all along (the trace's aim: plate, or dark with --dark) and ends more than a metre from where it
started, as the crow flies; its battery in seconds of lying (forage2d.LYING_DRAIN) and its seconds, a metre. fast_reflex
.PACE and --dark-relight's WALK come from experiment 142's films (experiment 145).

    python -m spider.walk_cost runs/chk142/*.csv
"""
import argparse
import csv
import math

import numpy as np

from spider import forage2d


def walks(path, aims=("plate",)):
    """(metres as the crow flies, battery used, seconds) of each such walk in the trace at path."""
    with open(path) as f:
        rows = list(csv.DictReader(f))
    out, i = [], 0
    while i < len(rows):
        if rows[i]["asleep"] == "1":
            i += 1
            continue
        j = i
        while j < len(rows) and rows[j]["asleep"] == "0":
            j += 1
        # From the last row lying before it to the first lying after it: a walk cut by the trace's end is left out. Its
        # seconds are its rows awake.
        if 0 < i and j < len(rows) and all(row["aim"] in aims for row in rows[i:j]):
            a, b = rows[i - 1], rows[j]
            metres = math.hypot(float(b["x"]) - float(a["x"]), float(b["y"]) - float(a["y"]))
            if metres > 1.0:
                out.append((metres, float(a["battery"]) - float(b["battery"]),
                            float(rows[j - 1]["t"]) - float(a["t"])))
        i = j
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("traces", nargs="+")
    p.add_argument("--life", type=float, default=600.0, help="the films' --life (s)")
    p.add_argument("--dark", action="store_true", help="walks to a plate held dark count too")
    args = p.parse_args()
    lying = forage2d.LYING_DRAIN / args.life
    found = np.array([w for path in args.traces for w in walks(path, ("plate", "dark") if args.dark else ("plate",))])
    if not len(found):
        raise SystemExit("no walk to a plate over a metre")
    cost, pace = found[:, 1] / lying / found[:, 0], found[:, 2] / found[:, 0]
    q = lambda v: f"{np.median(v):.1f} (quartiles {np.percentile(v, 25):.1f}-{np.percentile(v, 75):.1f})"
    print(f"{len(found)} walks, {np.median(found[:, 0]):.1f} m the median")
    for low, high in ((1, 3), (3, 6), (6, np.inf)):
        m = (found[:, 0] >= low) & (found[:, 0] < high)
        if m.any():
            print(f"{low}-{high} m: {m.sum()} walks, lying seconds a metre {q(cost[m])}, seconds a metre {q(pace[m])}")
    print(f"all: lying seconds a metre {q(cost)}, seconds a metre {q(pace)}")


if __name__ == "__main__":
    main()
