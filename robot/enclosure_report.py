"""Exp358. Audit all four rooms on a draw together, then score the entire population."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from robot import enclosure_pairs, enclosure_trial as trial, frozen_sweep_audit, frozen_sweep_choices
from robot import frozen_sweep_report as prior, leg_trial


def check(job):
    directory, out, mode, seed, groups = job
    records, tracks = [], {}
    for cell, rows in groups.items():
        key = f"view-mid-{mode}", trial.layout(seed, cell), seed
        checked, tracks[cell] = frozen_sweep_audit.replay((directory, out, key, rows), draw=trial.draw)
        records.extend(checked)
    return records, list(enclosure_pairs.switches(mode, seed, groups, tracks))


def batches(directory, out, groups):
    for (condition, layout, seed) in groups:
        if layout != trial.layout(seed, trial.CELLS[0]):
            continue
        cells = {c: groups[condition, trial.layout(seed, c), seed] for c in trial.CELLS}
        yield directory, out, condition.split("-")[-1], seed, cells


def report(directory, out, audit, workers):
    leg_trial.controller(directory)
    from robot.mat_replay import write

    trial.frozen(directory.parent / "exp356", out)
    groups = prior.index(out, schedule=trial.keys, draw=trial.draw)
    if audit:
        records, events = [], []
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for i, (batch, changes) in enumerate(pool.map(check, batches(directory, out, groups)), 1):
                records.extend(batch)
                events.extend(changes)
                if i % 128 == 0:
                    print(i * len(trial.CELLS), "starts checked,", len(records), "motions", flush=True)
        write(out / "audit.tsv", records)
        write(out / "switches.tsv", events)
        frozen_sweep_choices.extract(out, groups)
    frozen_sweep_choices.verify(out, groups)
    prior.join(out, groups)
    enclosure_pairs.summarize(out, groups)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297")
    parser.add_argument("out", type=Path)
    parser.add_argument("--audit", action="store_true", help="reconstruct sensors and contacts from every motion")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    report(args.directory, args.out, args.audit, args.workers)
