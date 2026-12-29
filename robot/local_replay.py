"""Score the anonymous local target on the original walks, separately from the simulated returns (exp273)."""
import argparse
import json
from pathlib import Path

import numpy as np

from robot import mat_replay as replay, pose_truth
from spider import mat_slam
from spider.local_mat import LocalMat


def walk_data(walk):
    with (replay.CAPTURES / f"walk{walk}.jsonl").open() as f:
        log = [json.loads(line) for line in f]
    track = pose_truth.align(log, replay.CAPTURES / f"walk{walk}-pair.csv")
    positions = [None if (j := track.at(r["time"])) is None else track.local(track.positions[j]) for r in log]
    return log, positions, track.local(track.disc)


def local_trace(log, inputs):
    local = LocalMat(1)
    last = None
    for x, o in zip(log, inputs, strict=True):
        seen = o["which"] >= 0
        asleep = x["asleep"] or x["lying"] or x["getting_up"] > 0
        vector = local.update(dict(o, seen=seen, asleep=[asleep]), False)[0]
        if seen[0] and not asleep:
            last = o["time"]
        yield (round(o["time"] - last, 2), vector) if local.valid[0] else (None, None)


def remembered(state):
    k = state.last[0]
    return None if k < 0 else state.marks[0, k] - state.pos[0]


def compare(walk):
    log, positions, mat = walk_data(walk)
    inputs = replay.measurements(log)
    decisions = []
    a, n = replay.estimate(inputs, "A"), replay.estimate(inputs, "B", decisions)
    for i, (age, local) in enumerate(local_trace(log, inputs)):
        true = None if positions[i] is None else mat - positions[i]
        row = dict(walk=walk, index=i, time=log[i]["time"], disputed=int(("which", 0) in decisions[i]),
                   seen=int(inputs[i]["which"][0] >= 0), age=age, accepted=int(a[i].match[0] >= 0))
        for key, vector in (("truth", true), ("A", remembered(a[i])), ("N", remembered(n[i])), ("L", local)):
            row[key + "_x"], row[key + "_y"] = (None, None) if vector is None else vector
            if key != "truth":
                row[key] = None if true is None or vector is None else np.linalg.norm(vector - true)
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if mat_slam.SLAM != "6,0.10,0.008,2,0.15":
        parser.error("use SPIDER_MAT_SLAM=6,0.10,0.008,2,0.15")
    args.out.mkdir(exist_ok=True, parents=True)
    rows = [r for walk in range(2, 7) for r in compare(walk)]
    replay.write(args.out / "vectors.tsv", rows)
    for label, group in (("doubtful", [r for r in rows if r["disputed"]]),
                         ("fresh", [r for r in rows if r["seen"]]),
                         ("since", [r for r in rows if r["age"] and r["age"] > 0])):
        common = [r for r in group if all(r[k] is not None for k in ("A", "N", "L"))]
        print(label, len(group), "common", len(common))
        for key in "ANL":
            values = np.array([r[key] for r in common])
            if len(values):
                print(key, "within 25 cm", (values < 0.25).sum(), "median/p90", np.percentile(values, [50, 90]))


if __name__ == "__main__":
    main()
