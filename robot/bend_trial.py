"""Exp319. Run each fixed bend from the same scan. No post-selection during the walk."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np

from robot import correction_trial, leg_trial


def match(rows, tracks, widths):
    ref = rows["region"]
    for a, b in combinations(tuple(tracks)[1:], 2):
        end = leg_trial.match(tracks[a], tracks[b])
        if b in widths and (a in widths or a == "region"):
            if np.any(tracks[a]["action"][end:, 3]) or np.any(tracks[b]["action"][end:, 3]):
                raise ValueError("changed a command before finishing the scan")
    for arm, fraction in widths.items():
        row = rows[arm]
        for key in ("goal", "scan_s", "used", "gap", "intrusion_cm"):
            if ref[key] != row[key]:
                raise ValueError(f"{arm} changed {key}")
        expected = None if ref["bend"] is None else ref["bend"] * fraction
        if row["bend"] != expected:
            raise ValueError(f"{arm} changed the proposed bend")
        if not ref["bend"]:
            for key, trace in tracks["region"].items():
                np.testing.assert_array_equal(trace, tracks[arm][key], err_msg=key)


def run(job):
    directory, out, start, seed, condition, layout = job
    make, first, seconds, room = correction_trial.setup(directory, start, seed, condition, layout)
    from robot import return_scan, return_walk

    rows, tracks = {}, {}
    for arm in (*correction_trial.CONTROLS, *return_scan.WIDTHS):
        scan = None
        if arm == "region":
            scan = return_scan.Scan(arm, return_walk.SPEEDS)
        elif arm in return_scan.WIDTHS:
            scan = return_scan.Bend(arm, return_walk.SPEEDS)
        row, track = return_walk.run(make, room(), start["walk"], arm, seconds, first=first, scan=scan)
        row["goal"] = scan.goal if row["bend"] is not None else None
        row["fraction"] = 1. if arm == "region" else return_scan.WIDTHS.get(arm)
        rows[arm], tracks[arm] = row, track
    match(rows, tracks, return_scan.WIDTHS)
    np.savez_compressed(out / f"{condition}-{layout}-{seed}.npz",
                        **{f"{arm}_{k}": v for arm, track in tracks.items() for k, v in track.items()})
    return list(rows.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    correction_trial.main(args.directory, args.out, args.workers, run)
