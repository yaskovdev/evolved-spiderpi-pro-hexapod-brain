"""Exp460. Count which row was struck first, with the two possible chair moves kept together."""
import argparse
from pathlib import Path

from robot import chair_report as report, chair_trial as old, chair_turn_trial as trial

PLACES = ("first_row", "second_row", "opposite", "open_chair", "box")
POLICIES = tuple(("copy", arm) for arm in trial.VARIANTS["copy"])


def place(layout, obstacle):
    if not obstacle:
        return None
    if obstacle == "box0":
        return "box"
    if obstacle not in {f"foot{i}" for i in range(8)}:
        raise ValueError(f"unexpected furniture: {obstacle}")
    if layout == "open":
        return "open_chair"
    i = int(obstacle[-1])
    if (i < 4) != (layout == "left"):
        return "opposite"
    return "first_row" if i % 4 < 2 else "second_row"


def comparisons():
    for arm in ("joint", *trial.EXTRA):
        for base in ("still", "stock", "slow", "region", "spinhold"):
            yield ("copy", base), ("copy", arm)
    for arm in trial.EXTRA:
        yield ("copy", "joint"), ("copy", arm)
    for arm in ("wide", "level"):
        yield ("copy", arm), ("copy", "both")


def controls(groups, source, *, delays=old.command_feedback.DELAYS):
    from robot import guard_report

    saved = {}
    for row in guard_report.read(source / "motions.tsv"):
        if row["estimate"] != "copy" or row["delays"] not in delays:
            continue
        key = int(row["seed"]), row["layout"], row["stream"], row["delays"], row["arm"], row["budget"]
        if key in saved:
            raise ValueError("duplicate control")
        saved[key] = row
    for seed, group in groups.items():
        for (layout, stream, delay, _, arm), pair in group.items():
            for budget, row in pair.items():
                if budget != row["budget"]:
                    continue
                if arm in old.grid.ARMS:
                    ref = saved.pop((seed, layout, stream, delay, arm, budget))
                    if any(row[k] != v for k, v in ref.items()):
                        raise ValueError(f"control does not match exp459: {seed} {layout} {arm}")
                contact = place(layout, row["obstacle"])
                row.update({k: int(contact == k) for k in PLACES})
    if saved:
        raise ValueError("missing exp459 controls or continuations")


def main(directory, source, out, shards, pilot):
    old.base.calibrated(directory)
    seeds = old.PILOT if pilot else old.SEEDS
    groups = report.collect(directory, shards, seeds, validate=trial.check, joint_variants=trial.EXTRA)
    controls(groups, source)
    weights = None if pilot else report.bootstrap(seeds, 460)
    report.export(out, groups, seeds, weights, policies=POLICIES, contrasts=comparisons, extra=PLACES)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("source", type=Path, help="combined exp459 report")
    parser.add_argument("out", type=Path)
    parser.add_argument("shards", type=Path, nargs="+")
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    main(args.directory, args.source, args.out, args.shards, args.pilot)
