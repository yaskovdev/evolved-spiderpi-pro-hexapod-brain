"""Exp453. Continue only the walks just produced by this machine, not the archived exp429 walks."""
import argparse
from pathlib import Path

from robot import calibration_pilot, view_route_trial as trial
from . import approach_deadline


def main(directory, shard, out, workers):
    calibration_pilot.probe(directory)
    from robot import flank_audit, guard_report

    seeds = sorted({int(r["seed"]) for r in guard_report.read(shard / "controls.tsv")})
    if not seeds or not set(seeds).issubset(trial.SEEDS):
        raise ValueError("expected a production shard")
    flank_audit.donors(directory, shard, False, seeds=seeds)
    print(len(seeds), "draws from", shard, seeds[0], "to", seeds[-1], flush=True)
    approach_deadline.main(directory, out, seeds, workers, shard=shard)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("shard", type=Path, help="the corrected survey, approach and history files")
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    main(args.directory, args.shard, args.out, args.workers)
