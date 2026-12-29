"""Exp270: shadow the same odometry and anonymous sightings with three versions of MatSlam.

    SPIDER_MAT_SLAM=6,0.10,0.008,2,0.15 python -m robot.mat_replay runs/exp270

The settings are live_brain's exp262 calibration, including for the two early walks. Reconstruct from logged
measurements, not the historical driver's accepted sightings, map or virtual charge. Pose and vector errors are
in metres in the start frame. Only the scorer gets the overhead track or the cause of a change.
"""
import argparse
import csv
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np

from robot import pose_truth
from spider import forage2d, mat_slam

CAPTURES = Path(__file__).parent / "captures" / "slam-20261228"
ARMS = ("A", "W", "H")
SEEDS = range(270000, 270256)
FIRST_DISC = np.array([1.0 + forage2d.CAMERA_X, 0.])


class Estimate(NamedTuple):
    pos: np.ndarray
    cov: np.ndarray
    marks: np.ndarray
    known: np.ndarray
    match: np.ndarray
    last: np.ndarray


def reading(t, pos, heading, bearing=0., distance=0.):
    pos = np.atleast_2d(pos)
    n = len(pos)
    distance = np.broadcast_to(distance, n)
    return dict(time=t, pos=pos, heading=np.broadcast_to(heading, n), which=np.where(distance > 0, 0, -1),
                bearing=np.broadcast_to(bearing, n), distance=distance, docked=np.zeros(n, bool))


def estimate(inputs, arm, decisions=None):
    n = len(inputs[0]["pos"])
    slam = mat_slam.MatSlam(n, 4, merge=1.25 if arm == "W" else 0.75, revisit=arm == "H", confirm=2,
                           belief=arm == "B")
    memory = SimpleNamespace(known=np.zeros_like(slam.known), food=np.zeros((n, slam.limit, 3)))
    trace, last = [], np.full(n, -1)
    for o in inputs:
        out = slam(o, memory)
        if decisions is not None:
            decisions.append({} if slam.belief is None else slam.belief.modes)
        match = out["which"]
        last = np.where(match >= 0, match, last)
        marks = slam.mean[:, mat_slam.BASE:].reshape(n, slam.limit, 2).copy()
        trace.append(Estimate(out["pos"], slam.p[:, :2, :2].copy(), marks, slam.known.copy(), match, last))
    return trace


def fresh_frame(x, previous):
    if "frame_fresh" in x:
        return x["frame_fresh"]
    moving = not (previous.get("lie") or x["lying"] or previous.get("getting_up"))
    return moving and x.get("frame_age") is not None and x["frame_age"] < 0.5


def measurements(log, *, sonar=False):
    inputs = []
    previous = {}
    for x in log:
        b, d = 0., 0.
        if fresh_frame(x, previous) and x["mats"]:
            angle, distance, _ = x["mats"][0]
            if forage2d.in_mat_sight(angle, distance):
                b, d = angle, distance
        o = reading(x["time"], x["pos"], x["heading"], b, d)
        if sonar and x["reading"] is not None and x.get("sonar_fresh", x["reading"] != previous.get("reading")):
            o["reading"] = [x["reading"]]
        inputs.append(o)
        previous = x
    return inputs


def errors(sample, i, pos, mat):
    k = sample.last[i]
    record = dict(match=int(sample.match[i]), last=int(k), marks=int(sample.known[i].sum()),
                  pose=None, vector=None, mark=None, inside=None)
    if k >= 0:
        record["mark"] = float(np.linalg.norm(sample.marks[i, k] - mat))
    if pos is not None:
        delta = sample.pos[i] - pos
        record["pose"] = float(np.linalg.norm(delta))
        if k >= 0:
            record["vector"] = float(np.linalg.norm(sample.marks[i, k] - mat - delta))
        p = sample.cov[i]
        if np.linalg.eigvalsh(p)[0] > 0.0:
            record["inside"] = int(delta @ np.linalg.solve(p, delta) <= -2 * math.log(0.05))
    return record


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys(), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def histories(case, seeds=SEEDS):
    """Two looks, a blind square at 0.1 m/s, then two looks (one spurious look for 'false').

    All real looks face a disc 1 m from the eye. A different place is a chord of a circle about the start.
    In 'twin' the odometry is right and the disc moves by the same offset as the robot. Nothing in the
    readings distinguishes it from 'return'. Noiseless heading isolates the translation ambiguity.
    """
    rngs = [np.random.default_rng(seed) for seed in seeds]
    geometry = np.array([rng.random(4) for rng in rngs])
    draws = np.array([rng.standard_normal(8) for rng in rngs])
    length = 0.8 + 0.4 * geometry[:, 0]
    direction = math.tau * geometry[:, 1]
    slip = length[:, None] * np.column_stack((np.cos(direction), np.sin(direction)))
    n = len(seeds)
    start = np.zeros((n, 2))
    radius = FIRST_DISC[0]
    disc = start + FIRST_DISC
    end, target, told, heading = start, disc, start, np.zeros(n)
    if case in ("return", "twin"):
        told = slip
        if case == "twin":
            end, target = slip, disc + slip
    elif case in ("distinct", "move", "false"):
        chord = length if case == "move" else 1.5 + 0.5 * geometry[:, 2]
        heading = np.where(geometry[:, 3] < 0.5, -2., 2.) * np.arcsin(chord / (2 * radius))
        if case != "false":
            target = radius * np.column_stack((np.cos(heading), np.sin(heading)))
    else:
        raise ValueError(case)

    def look(t, pos, angle, j):
        return reading(t, pos, angle, math.radians(6) * draws[:, j], 1.0 + 0.10 * draws[:, 4 + j])

    inputs = [look(0, start, 0., 0), look(1, start, 0., 1)]
    side = 2 if case in ("move", "false") else 30
    corners = np.array([[0., 0.], [0., 1.], [-1., 1.], [-1., 0.], [0., 0.]]) * (0.1 * side)
    for k in range(4 * side):
        leg, step = divmod(k, side)
        pos = corners[leg] + (corners[leg + 1] - corners[leg]) * ((step + 1) / side)
        inputs.append(reading(k + 2, pos + told * ((k + 1) / (4 * side)), 0.))
    inputs.append(look(len(inputs), told, heading, 2))
    if case != "false":
        inputs.append(look(len(inputs), told, heading, 3))
    return inputs, end, target


def controls(out):
    rows, returns = [], {}
    for case in ("return", "twin", "distinct", "move", "false"):
        inputs, pos, target = histories(case)
        for arm in ARMS:
            trace = estimate(inputs, arm)
            first, final = trace[1], trace[-1]
            if case == "return":
                returns[arm] = trace
            if case == "twin":
                for a, b in zip(trace, returns[arm], strict=True):
                    for x, y in zip(a, b):
                        np.testing.assert_array_equal(x, y)
            counts = dict(old=0, new=0, miss=0)
            group = []
            for i, seed in enumerate(SEEDS):
                k = final.match[i]
                outcome = "miss" if k < 0 or first.match[i] < 0 else "old" if first.known[i, k] else "new"
                counts[outcome] += 1
                group.append(dict(case=case, seed=seed, arm=arm, outcome=outcome, initial=int(first.known[i].sum()),
                                  prior=int(trace[-2].match[i]),
                                  **errors(final, i, pos[i], target[i])))
            rows.extend(group)
            pose = np.median([r["pose"] for r in group])
            vector = np.median([r["vector"] for r in group if r["vector"] is not None])
            print(f"{case:8} {arm}  {counts}  pose {pose:.3f}  vector {vector:.3f}")
    write(out / "controls.tsv", rows)


def walks(out, films):
    rows = []
    for walk in range(2, 7):
        with (CAPTURES / f"walk{walk}.jsonl").open() as f:
            log = [json.loads(line) for line in f]
        inputs = measurements(log)
        traces = {arm: estimate(inputs, arm) for arm in ARMS}
        track = pose_truth.align(log, CAPTURES / f"walk{walk}-pair.csv")
        mat = track.local(track.disc)
        truth = []
        for t, o in enumerate(inputs):
            j = track.at(o["time"])
            pos = None if j is None else track.local(track.positions[j])
            truth.append(pos)
            for arm, trace in traces.items():
                rows.append(dict(walk=walk, arm=arm, time=o["time"], seen=int(o["which"][0] >= 0),
                                 **errors(trace[t], 0, pos, mat)))
        for arm in ARMS:
            visible = [r for r in rows if r["walk"] == walk and r["arm"] == arm and r["pose"] is not None]
            inside = [r["inside"] for r in visible if r["inside"] is not None]
            vector = [r["vector"] for r in visible if r["vector"] is not None]
            pose = np.percentile([r["pose"] for r in visible], [50, 90])
            print(f"walk {walk} {arm}  pose {pose[0]:.3f}/{pose[1]:.3f}  inside {sum(inside)}/{len(inside)}"
                  f"  vector {np.median(vector) if vector else math.nan:.3f} ({len(vector)}/{len(visible)})"
                  f"  marks {traces[arm][-1].known.sum()}")
        if walk in films:
            film(out / f"exp270-walk{walk}.gif", f"Walk {walk}    |    one disc", inputs, traces, truth, [mat])
    write(out / "walks.tsv", rows)


def distinct_film(out, seed):
    inputs, _, second = histories("distinct", [seed])
    traces = {arm: estimate(inputs, arm) for arm in ARMS}
    # The two-disc control has exact odometry.
    truth = [o["pos"][0] for o in inputs]
    film(out / f"exp270-distinct-{seed}.gif", f"Two discs    |    seed {seed}", inputs, traces, truth,
         [FIRST_DISC, second[0]])


def film(path, title, inputs, traces, truth, discs, *, labels=None, decisions=None):
    from PIL import Image, ImageDraw, ImageFont
    from spider.show import save_gif

    points = discs + [p for p in truth if p is not None]
    for trace in traces.values():
        for s in trace:
            points.extend(s.pos)
            points.extend(s.marks[s.known])
    lo, hi = np.min(points, axis=0), np.max(points, axis=0)
    centre = (lo + hi) / 2
    width = 290
    scale = (width - 42) / max(1., (hi - lo).max())
    font = ImageFont.load_default(14)
    blue, green, red, ink = "#146cb0", "#008465", "#c24a0a", "#202c3f"
    if labels is None:
        labels = dict(zip(ARMS, ("A    within 0.75 m", "W    within 1.25 m", "H    two compatible looks")))
    circle = np.stack((np.cos(np.arange(65) * math.tau / 64), np.sin(np.arange(65) * math.tau / 64)))
    frames = []
    for t, o in enumerate(inputs):
        image = Image.new("RGB", (len(labels) * width, width + (145 if decisions else 120)), "#ffffff")
        d = ImageDraw.Draw(image)
        mat = discs[-1] if t >= len(inputs) - 2 else discs[0]
        d.text((12, 7), f"{title}    |    {o['time']:.0f} s", fill=ink, font=font)
        d.text((340, 7), "true position", fill=blue, font=font)
        d.text((485, 7), "disc", fill=green, font=font)
        d.text((560, 7), "estimate + 95% ellipse    /    ring = mark", fill=red, font=font)
        for j, (arm, caption) in enumerate(labels.items()):
            sample = traces[arm][t]
            left = j * width
            d.rectangle((left + 4, 60, left + width - 5, width + 60), fill="#f5f7fa")
            d.text((left + 12, 36), caption, fill=ink, font=font)

            def xy(p):
                x, y = (p - centre) * scale
                return left + width / 2 + x, 60 + width / 2 - y

            for i in range(max(t - 30, 1), t + 1):
                if truth[i - 1] is not None and truth[i] is not None:
                    d.line((xy(truth[i - 1]), xy(truth[i])), fill="#96c8ef", width=2)
                d.line((xy(traces[arm][i - 1].pos[0]), xy(traces[arm][i].pos[0])), fill="#ecb08f", width=2)
            v, axes = np.linalg.eigh(sample.cov[0])
            ellipse = axes @ (np.sqrt(np.maximum(0., -2 * math.log(.05) * v))[:, None] * circle)
            line = [xy(p) for p in sample.pos[0] + ellipse.T]
            for a, b in zip(line, line[1:]):
                if all(left + 5 <= x < left + width - 5 and 60 <= y < width + 60 for x, y in (a, b)):
                    d.line((a, b), fill="#d89875")
            if len(discs) > 1 and o["which"][0] >= 0:
                d.line((xy(truth[t]), xy(mat)), fill=blue, width=2)
            for p in discs:
                d.circle(xy(p), 8, fill=green)
            for p in sample.marks[sample.known]:
                d.circle(xy(p), 10, outline=red, width=2)
            if truth[t] is not None:
                d.circle(xy(truth[t]), 6, fill=blue)
            d.circle(xy(sample.pos[0]), 7, outline=red, width=3)
            k = sample.match[0]
            if k >= 0:
                d.line((xy(sample.pos[0]), xy(sample.marks[0, k])), fill=red, width=2)
            action = "no sighting" if o["which"][0] < 0 else "not used" if k < 0 else f"used mark {k + 1}"
            e = errors(sample, 0, truth[t], mat)
            label = "outside overhead view" if e["pose"] is None else f"error: robot {e['pose']:.2f} m"
            if e["vector"] is not None:
                label += f"    mat vector {e['vector']:.2f} m"
            d.text((left + 12, width + 68), f"{e['marks']} mapped    |    {action}", fill=ink, font=font)
            d.text((left + 12, width + 92), label, fill=ink, font=font)
            if decisions:
                modes = decisions[arm][t].get(("which", 0))
                if modes:
                    m = max(modes[:-1], key=lambda mode: mode.weight)
                    text = f"old {1 - modes[-1].weight:.2f}   new {modes[-1].weight:.2f}   beams {m.pairs}"
                    d.text((left + 12, width + 116), text, fill=ink, font=font)
                    if k < 0:
                        for mode in modes:
                            d.circle(xy(mode.position), 4, outline="#8134aa", width=2)
        frames.extend([image] * (25 if t == len(inputs) - 1 else 8 if o["which"][0] >= 0 else 1))
    save_gif(frames, path, fps=10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--film", nargs="+", type=int, default=[], choices=range(2, 7))
    parser.add_argument("--distinct-film", type=int, metavar="SEED", help="also film one two-disc control")
    args = parser.parse_args()
    if mat_slam.SLAM != "6,0.10,0.008,2,0.15" or mat_slam.EXPIRE != 10.:
        parser.error("use SPIDER_MAT_SLAM=6,0.10,0.008,2,0.15 with the default expiry (10 s)")
    args.out.mkdir(parents=True, exist_ok=True)
    walks(args.out, args.film)
    controls(args.out)
    if args.distinct_film is not None:
        distinct_film(args.out, args.distinct_film)


if __name__ == "__main__":
    main()
