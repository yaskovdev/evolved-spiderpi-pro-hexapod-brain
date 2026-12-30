"""Exp278: a contradiction from a visible patch and a separate EKF prediction of belly overlap."""
import argparse
import csv
import io
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple
from zipfile import ZipFile

import cv2
import numpy as np
from scipy.stats import qmc

from robot import mat_detector as eye, mat_replay as replay, room_check
from spider import forage2d, mat_slam
from spider.landing import BELLY, DISC, overlap
from spider.local_mat import WINDOW

HEIGHT, SETTLE = 0.39, 0.05
LIMIT = BELLY[0] + 2 * DISC + SETTLE


class Patch(NamedTuple):
    u: int
    v: int
    x: float
    y: float
    lower: float


def green_mask(frame):
    mask = room_check.green_pixels(frame)
    mask[cv2.cvtColor(frame, cv2.COLOR_BGR2Lab)[:, :, 1] > 119] = 0
    return mask


def patches(frame, pitch):
    """A pixel inside each connected green region, not the inferred centre of a whole disc."""
    _, labels, stats, centres = cv2.connectedComponentsWithStats(green_mask(frame))
    for k, (left, top, width, height, area) in enumerate(stats[1:], 1):
        if area < 300 or min(width, height) < 12:
            continue
        ys, xs = np.nonzero(labels[top:top + height, left:left + width] == k)
        xs, ys = xs + left, ys + top
        j = np.argmin((xs - centres[k, 0]) ** 2 + (ys - centres[k, 1]) ** 2)
        u, v = int(xs[j]), int(ys[j])
        x, y = eye.image_to_ground(u, v, HEIGHT, math.radians(pitch))
        if 0 < x < 2.:
            lower, _ = eye.image_to_ground(u, v, HEIGHT, math.radians(pitch + 5))
            yield Patch(u, v, x + forage2d.CAMERA_X, y, lower + forage2d.CAMERA_X)


class Fragment:
    """No map updates. A piece can continue a recent full sighting, never start or extend its clock."""
    def __init__(self):
        self.full = self.last = -math.inf
        self.direction = 0.

    def follow(self, now, yaw, candidates, measurement):
        if measurement is not None:
            angle, distance = measurement
            x = forage2d.CAMERA_X + distance * math.cos(angle)
            y = distance * math.sin(angle)
            if any(math.hypot(p.x - x, p.y - y) <= 0.20 for p in candidates):
                self.full = self.last = now
                self.direction = yaw + math.atan2(y, x)
        if not candidates or now - self.full > WINDOW or now - self.last > 2.1:
            return None

        def deviation(p):
            return abs(math.remainder(yaw + math.atan2(p.y, p.x) - self.direction, math.tau))

        p = min(candidates, key=deviation)
        if deviation(p) > math.radians(30):
            return None
        self.last, self.direction = now, yaw + math.atan2(p.y, p.x)
        return p


def relative(mean, cov, heading, k, independent=False):
    """Linearise R(-heading - yaw_error) (mark - position) in the EKF's joint state."""
    m = mat_slam.BASE + 2 * k
    yaw = heading + mean[2]
    c, s = math.cos(yaw), math.sin(yaw)
    rotation = np.array([[c, s], [-s, c]])
    x, y = vector = rotation @ (mean[m:m + 2] - mean[:2])
    ids = [0, 1, 2, m, m + 1]
    joint = cov[np.ix_(ids, ids)]
    if independent:
        joint[:3, 3:] = joint[3:, :3] = 0.
    j = np.column_stack((-rotation, [y, -x], rotation))
    return vector, j @ joint @ j.T


def probability(mean, cov, draws):
    values, axes = np.linalg.eigh(cov)
    if values.min() < -1e-10:
        raise ValueError("negative relative variance")
    points = mean + (draws * np.sqrt(np.maximum(values, 0.))) @ axes.T
    return float(np.mean(overlap(points) >= 0.))


def log_of(walk):
    with (replay.CAPTURES / f"walk{walk}.jsonl").open() as f:
        return [json.loads(line) for line in f]


def earlier(log):
    """Sensitivity to #77 only. The NEXT timestamp bounds the delay and is not available to an online policy."""
    result = list(log)
    for i in range(1, len(log) - 1):
        a, b, c = log[i - 1:i + 2]
        if c["time"] - b["time"] > 1.5 and "sent_time" not in b:
            fraction = (b["time"] - a["time"]) / (c["time"] - a["time"])
            result[i] = dict(b, pos=np.asarray(a["pos"]) + fraction * (np.subtract(b["pos"], a["pos"])),
                             heading=a["heading"] + fraction * (b["heading"] - a["heading"]))
    return result


def examine(walk, draws, sensitivity=False):
    log = log_of(walk)
    if sensitivity:
        log = earlier(log)
    slam = mat_slam.MatSlam(1, 4, confirm=1, belief=False, revisit=False)
    memory = SimpleNamespace(known=np.zeros_like(slam.known), food=np.zeros((1, slam.limit, 3)))
    pitch = 16.9 if walk <= 3 else 19.
    follow = Fragment()
    mark = -1
    for i, (r, o) in enumerate(zip(log, replay.measurements(log), strict=True)):
        prev = log[i - 1] if i else {}
        out = slam(o, memory)
        if out["which"][0] >= 0:
            mark = int(out["which"][0])
        lie = r["lie"] and not prev.get("lie")
        fresh = replay.fresh_frame(r, prev) and bool(r["frame"])
        # The log's asleep field already includes this decision. Its image precedes the command.
        if prev.get("lie") or r["lying"] or prev.get("getting_up"):
            follow = Fragment()
        if not fresh and not lie:
            continue
        candidates, point = [], None
        if fresh:
            frame = cv2.imread(str(replay.CAPTURES / f"frames{walk}" / r["frame"]))
            candidates = list(patches(frame, pitch))
            reading = (o["bearing"][0], o["distance"][0]) if o["which"][0] >= 0 else None
            point = follow.follow(r["time"], r["heading"], candidates, reading)
        row = dict(walk=walk, time=r["time"], frame=r["frame"], fresh=int(fresh), lie=int(lie),
                   accepted=int(out["which"][0] >= 0), logged_plate=r.get("plate"),
                   full=int(o["which"][0] >= 0), raw=len(candidates), veto=int(point is not None and point.lower > LIMIT),
                   mark=mark, estimate=None, joint=None, independent=None)
        row.update(zip(Patch._fields, point or (None,) * len(Patch._fields)))
        if mark >= 0:
            for method in ("joint", "independent"):
                vector, cov = relative(slam.mean[0], slam.p[0], r["heading"], mark, method == "independent")
                row[method] = probability(vector, cov, draws)
            row["estimate"] = np.linalg.norm(vector)
        yield row


def controls():
    for film in ("open", "turn-room", "wall-0.5", "wall-0.75", "lit-1"):
        path = replay.CAPTURES.parent / "ranges-20261219" / f"{film}.npz"
        for i, frame in enumerate(eye.frames_of(path)):
            found = list(patches(frame, 16.9))
            yield dict(film=film, frame=i, raw=len(found), warning=int(any(p.lower > LIMIT for p in found)))
    frame = cv2.imread(str(replay.CAPTURES / "frames3/00126-0126.01.jpg"))
    sheet = [p for p in patches(frame, 19.) if 200 <= p.u <= 380 and 185 <= p.v <= 285]
    yield dict(film="sheet", frame=126, raw=len(sheet), warning=int(any(p.lower > LIMIT for p in sheet)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exp262", type=Path, help="exp262.zip from the wiki, for scoring only")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if mat_slam.SLAM != "6,0.10,0.008,2,0.15":
        parser.error("use SPIDER_MAT_SLAM=6,0.10,0.008,2,0.15")
    args.out.mkdir(exist_ok=True, parents=True)
    draws = qmc.MultivariateNormalQMC(np.zeros(2), seed=278).random(4096)
    rows = [r for w in range(1, 8) for r in examine(w, draws)]
    sensitivity = [r for w in (2, 4, 7) for r in examine(w, draws, sensitivity=True) if r["full"] or r["lie"]]
    negatives = list(controls())
    with ZipFile(args.exp262) as archive:
        with archive.open("rests.tsv") as f:
            labels = {(int(r["walk"]), int(r["lie_command_s"])): float(r["disc_radius_minus_distance_to_box_m"])
                      for r in csv.DictReader(io.TextIOWrapper(f), delimiter="\t")}
        with archive.open("frames.tsv") as f:
            fresh = {(int(r["walk"]), r["frame"]) for r in csv.DictReader(io.TextIOWrapper(f), delimiter="\t")}
    if fresh != {(r["walk"], r["frame"]) for r in rows if r["fresh"]}:
        raise ValueError("fresh frames differ from exp262")
    commands = [dict(r, rest=labels.pop((r["walk"], round(r["time"])))) for r in rows if r["lie"]]
    if labels:
        raise ValueError(f"missing commands: {labels}")
    for name, table in (("frames", rows), ("commands", commands), ("negatives", negatives),
                        ("timing", sensitivity)):
        replay.write(args.out / f"{name}.tsv", table)
    print(len(rows), "frames,", len(commands), "lie commands")
    print("patches on negative frames", sum(r["raw"] > 0 for r in negatives), "/", len(negatives))


if __name__ == "__main__":
    main()
