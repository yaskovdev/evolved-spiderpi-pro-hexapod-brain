"""Exp271: compare the joint EKF and the hybrid association with the sonar hidden and available.

    SPIDER_MAT_SLAM=6,0.10,0.008,2,0.15 python -m robot.belief_replay runs/exp271 --films

The box supplies acoustic probes only at the two endpoints of exp270's scripted histories. It is not
the arena of the intervening blind walk. Closed-loop decisions are evaluated separately by planner2d.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from robot import mat_replay as replay, pose_truth
from spider import mat_slam, world2d

LABELS = {"A": "A    within 0.75 m", "N": "B    no sonar", "B": "B    with sonar"}
BEAMS = 12


def turns(inputs, end, seeds):
    """Add two stationary turns. Only the simulated range and told pose leave the sensor."""
    n = len(seeds)
    rng = np.random.default_rng(271)
    half = np.array([np.random.default_rng([seed, 271]).uniform(2.3, 2.9) for seed in seeds])
    centres, radii = np.zeros((n, 1, 2)), np.zeros((n, 1))
    out = []
    for t, o in enumerate(inputs):
        if t in (0, len(inputs) - 2):
            actual = np.zeros_like(end) if t == 0 else end
            for j in range(BEAMS):
                heading = np.full(n, j * math.tau / BEAMS)
                echo = world2d.sonar(actual, heading, half, centres, radii, rng)
                out.append(dict(replay.reading(len(out), o["pos"], heading), reading=echo))
        out.append(dict(o, time=len(out)))
    return out


def compare(inputs, with_sonar=True):
    traces, decisions = {}, {}
    for arm in (LABELS if with_sonar else ("A", "B")):
        senses = [{k: v for k, v in o.items() if k != "reading"} for o in inputs] if arm == "N" else inputs
        decisions[arm] = []
        traces[arm] = replay.estimate(senses, "B" if arm == "N" else arm, decisions[arm])
    return traces, decisions


def report(modes):
    if not modes:
        return dict(old_weight=None, new_weight=None, pairs=None, support=None, alternatives=None)
    best = max(modes[:-1], key=lambda m: m.weight)
    alternatives = [dict(mark=m.mark, weight=m.weight, pos=m.position.tolist(), cov=m.covariance.tolist(),
                         point=m.point.tolist(), pairs=m.pairs, support=m.support) for m in modes]
    return dict(old_weight=sum(m.weight for m in modes[:-1]), new_weight=modes[-1].weight, pairs=best.pairs,
                support=best.support, alternatives=json.dumps(alternatives, separators=(",", ":")))


def check_twins(first, second):
    for (a, ha), (b, hb) in zip(zip(*first), zip(*second), strict=True):
        for x, y in zip(a, b, strict=True):
            np.testing.assert_array_equal(x, y)
        assert {key: report(m) for key, m in ha.items()} == {key: report(m) for key, m in hb.items()}


def control_film(out, case, inputs, traces, decisions, target, seed):
    i = replay.SEEDS.index(seed)
    views = [dict(o, pos=o["pos"][i:i + 1], which=o["which"][i:i + 1]) for o in inputs]
    samples = {a: [replay.Estimate(*(x[i:i + 1] for x in s)) for s in steps] for a, steps in traces.items()}
    modes = {a: [{("which", 0): d.get(("which", i))} for d in steps] for a, steps in decisions.items()}
    truth = [o["pos"][0] for o in views]
    discs = [replay.FIRST_DISC]
    if case == "distinct":
        discs.append(target[i])
    elif case == "return":
        start, stop = BEAMS + 2, len(views) - BEAMS - 2
        slip = truth[-1]
        truth = [p - slip * np.clip((t - start + 1) / (stop - start), 0., 1.) for t, p in enumerate(truth)]
    else:
        raise ValueError(case)
    replay.film(out / f"exp271-{case}-{seed}.gif", f"{case.title()}    |    {seed}", views, samples,
                truth, discs, labels=LABELS, decisions=modes)


def controls(out, films):
    rows = []
    for scan in (False, True):
        returns = {}
        for case in (("return", "twin", "distinct") if scan else ("return", "twin", "distinct", "move", "false")):
            inputs, pos, target = replay.histories(case)
            if scan:
                inputs = turns(inputs, pos, replay.SEEDS)
            traces, decisions = compare(inputs, scan)
            for arm, trace in traces.items():
                if not scan or arm == "N":
                    if case == "return":
                        returns[arm] = trace, decisions[arm]
                    if case == "twin":
                        check_twins(returns[arm], (trace, decisions[arm]))
                first, final = trace[1 + BEAMS if scan else 1], trace[-1]
                counts = dict(old=0, new=0, miss=0)
                group = []
                for i, seed in enumerate(replay.SEEDS):
                    k = final.match[i]
                    outcome = "miss" if k < 0 or first.match[i] < 0 else "old" if first.known[i, k] else "new"
                    counts[outcome] += 1
                    modes = decisions[arm][-1].get(("which", i))
                    group.append(dict(turn=int(scan), case=case, seed=seed, arm=arm, outcome=outcome,
                                      **replay.errors(final, i, pos[i], target[i]), **report(modes)))
                rows.extend(group)
                errors = [np.median([r[k] for r in group if r[k] is not None]) for k in ("pose", "vector")]
                print(f"turn {int(scan)} {case:8} {arm}  {counts}  pose {errors[0]:.3f}  vector {errors[1]:.3f}")
            if films and scan and case in ("return", "distinct"):
                control_film(out, case, inputs, traces, decisions, target, 270102)
    replay.write(out / "controls.tsv", rows)


def walks(out, films):
    rows = []
    for walk in range(2, 7):
        with (replay.CAPTURES / f"walk{walk}.jsonl").open() as f:
            log = [json.loads(line) for line in f]
        inputs = replay.measurements(log)
        for t, (o, row) in enumerate(zip(inputs, log, strict=True)):
            if row["reading"] is not None and (not t or row["reading"] != log[t - 1]["reading"]):
                o["reading"] = [row["reading"]]
        traces, decisions = compare(inputs)
        track = pose_truth.align(log, replay.CAPTURES / f"walk{walk}-pair.csv")
        mat = track.local(track.disc)
        truth = []
        for t, o in enumerate(inputs):
            j = track.at(o["time"])
            pos = None if j is None else track.local(track.positions[j])
            truth.append(pos)
            for arm, trace in traces.items():
                modes = decisions[arm][t].get(("which", 0))
                rows.append(dict(walk=walk, arm=arm, time=o["time"], seen=int(o["which"][0] >= 0),
                                 **replay.errors(trace[t], 0, pos, mat), **report(modes)))
        if films and walk in (4, 5, 6):
            replay.film(out / f"exp271-walk{walk}.gif", f"Walk {walk}    |    one disc", inputs, traces, truth,
                        [mat], labels=LABELS, decisions=decisions)
    replay.write(out / "walks.tsv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--films", action="store_true")
    args = parser.parse_args()
    if mat_slam.SLAM != "6,0.10,0.008,2,0.15" or mat_slam.EXPIRE != 10.:
        parser.error("use SPIDER_MAT_SLAM=6,0.10,0.008,2,0.15 with the default expiry (10 s)")
    args.out.mkdir(parents=True, exist_ok=True)
    walks(args.out, args.films)
    controls(args.out, args.films)


if __name__ == "__main__":
    main()
