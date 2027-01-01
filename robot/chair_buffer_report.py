"""Exp462. Compare dated sweeps on all starts and on those where every short echo was lost."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

from robot import chair_buffer_trial as trial, chair_report as report, chair_trial as old, chair_turn_report as turn


def comparisons():
    from robot import chair_buffer

    for arm in chair_buffer.EXTRA:
        for base in old.grid.ARMS:
            yield ("copy", base), ("copy", arm)
        if arm != "buffer":
            yield ("copy", arm), ("copy", "buffer")


def missed(joint):
    if not joint["packets"]:
        return False
    from robot import return_scan

    r = np.asarray(json.loads(joint["packets"]))[:, 3].reshape(-1, return_scan.RATE)
    short = (0. < r) & (r < .60)
    return bool(short.any() and not short[:, -1].any())


def changes(joint, other):
    def sign(row):
        return np.sign(float(row["bend"] or 0.))

    return dict(n=1, departed=int(bool(joint["depart"])), goal=int(joint["goal"] != other["goal"]),
                sign=int(sign(joint) != sign(other)), bend=int(joint["bend"] != other["bend"]),
                request=int(bool(other["first_request"])), motion=int(bool(other["first_move"])),
                gained=int(other["clean"]) * (1 - int(joint["clean"])),
                lost=int(joint["clean"]) * (1 - int(other["clean"])),
                **{k: float(other[k]) - float(joint[k]) for k in report.METRICS})


def evidence(groups, seeds, weights):
    from robot import chair_buffer, chair_entry_report, chair_room

    for stream, budget, arm in product(old.STREAMS, old.BUDGETS, chair_buffer.EXTRA):
        cells = {k: [] for k in ("open", "moved", "missed", "rest")}
        for seed in seeds:
            def row(room, name):
                return groups[seed][room, stream, "ordinary", "copy", name][budget]

            totals = {}
            for room in chair_room.LAYOUTS:
                ref = row(room, "joint")
                delta = changes(ref, row(room, arm))
                if room == "open":
                    cells["open"].append(delta)
                    continue
                for name in ("moved", "missed" if missed(ref) else "rest"):
                    current = totals.setdefault(name, dict.fromkeys(delta, 0))
                    for k, v in delta.items():
                        current[k] += v
            for name in ("moved", "missed", "rest"):
                cells[name].append(totals.get(name, dict.fromkeys(delta, 0)))
        for subset, records in cells.items():
            info = dict(stream=stream, budget=budget, arm=arm, subset=subset)
            yield from chair_entry_report.bounds(info, records, weights)


def main(directory, source, out, shards, pilot):
    old.base.calibrated(directory)
    from robot import chair_buffer
    from robot.mat_replay import write

    seeds = old.PILOT if pilot else old.SEEDS
    arms = (*old.grid.ARMS, *chair_buffer.EXTRA)
    groups = report.collect(directory, shards, seeds, validate=trial.check, joint_variants=chair_buffer.EXTRA)
    turn.controls(groups, source, delays=trial.DELAYS)
    weights = None if pilot else report.bootstrap(seeds, 462)
    report.export(out, groups, seeds, weights, policies=tuple(("copy", a) for a in arms),
                  contrasts=comparisons, extra=turn.PLACES, delays=trial.DELAYS)
    write(out / "evidence.tsv", list(evidence(groups, seeds, weights)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("source", type=Path, help="combined exp459 report")
    parser.add_argument("out", type=Path)
    parser.add_argument("shards", type=Path, nargs="+")
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    main(args.directory, args.source, args.out, args.shards, args.pilot)
