"""Exp372. Recover the path behind exp371's limb traces without giving the simulator a phone pose."""
import argparse
from pathlib import Path

import numpy as np

from robot import floor_post, guard_report, motion_replay, paired_report, reach_replay, settle_trial
from robot.mat_replay import write


def main(root, out):
    out.mkdir(parents=True, exist_ok=False)
    coverage = {r["walk"]: r for r in guard_report.read(root / "exp371/coverage.tsv")}
    with np.load(root / "exp370/resets.npz") as z:
        resets = dict(z)
    rows = []
    for group, walk, start, seed, values in motion_replay.recordings(root / "exp297", root / "exp309"):
        record = coverage.pop(walk)
        if group == "approach":
            body, _ = paired_report.decisions(root / "exp297" / walk)
            read = np.array([r[1] for r in body["log"]])
        else:
            read = resets.pop(walk)
        if group != record["group"] or len(read) != int(record["ticks"]):
            raise ValueError(f"different input for {walk}")
        path = None
        with np.load(root / f"exp371/{walk}.npz") as saved:
            np.testing.assert_array_equal(read, saved["read"])
            for mode in ("gait", "motors"):
                frames, n = reach_replay.rollout(start, seed, values, root / f"exp309/{walk}.npz", mode)
                if n != int(record[mode]):
                    raise ValueError(f"different early cut for {walk}")
                np.testing.assert_allclose(frames[:-1, 7:25], saved[mode], rtol=0., atol=1e-10)
                if mode == "gait":
                    path = np.array([(*q[:2], settle_trial.heading(q)) for q in frames[:-1]])
        windows = list(floor_post.windows(values["track"], int(record["blocks"])))
        np.savez_compressed(out / f"{walk}.npz", gait=path, track=values["track"])
        rows.append(dict(**record, used=len(windows), dense=sum(gap <= .1671 for _, gap, _ in windows)))
        print(walk, len(read), "ticks matched,", len(windows), "usable blocks", flush=True)
    if coverage or resets or len(rows) != 26:
        raise ValueError("different walk list from exp371")
    write(out / "coverage.tsv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    main(args.root, args.out)
