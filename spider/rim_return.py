"""Exp281: use the detectors' measured outputs on composite images in exp277's simulator."""
import argparse
import math
from pathlib import Path

import cv2
import numpy as np

from robot import mat_detector as eye, mat_replay as replay, rim_eval
from spider import forage2d, near_view
from spider.landing import DISC

STEP = 0.025
FIRST, BATCH = 281000, 256
X, Y = range(4, 45), range(-27, 28)
PITCHES = (45, 50, 55)


def background():
    path = replay.CAPTURES.parent / "camera-20261213/sweep/sweep_550_91_327.jpg"
    return cv2.resize(cv2.imread(str(path)), (640, 480))


def composite(floor, pitch, x, y):
    """Project a plain disc on the archived tape floor, preserving the conservative claw mask."""
    frame = floor.copy()
    a = np.linspace(0., math.tau, 240, endpoint=False)
    u, v = eye.ground_to_image(x + DISC * np.cos(a), y + DISC * np.sin(a), near_view.HEIGHT, math.radians(pitch))
    cv2.fillConvexPoly(frame, np.rint(np.column_stack((u, v))).astype(np.int32), (60, 150, 110))
    row, left, right = eye.CLAWS
    frame[row:, left:right] = floor[row:, left:right]
    return frame


def measure(directory):
    floor = background()
    rows = []
    tables = {}
    for pitch in PITCHES:
        for name in ("old", "rim"):
            tables[f"{name}{pitch}"] = np.full((len(X), len(Y), 2), np.nan)
        for i, xi in enumerate(X):
            for j, yi in enumerate(Y):
                point = np.array([xi, yi]) * STEP
                row = rim_eval.score(composite(floor, pitch, *point), 50., point)
                rows.append(dict(pitch=pitch, central=int(12 <= xi <= 22 and abs(yi) <= 4), **row))
                for name in ("old", "rim"):
                    tables[f"{name}{pitch}"][i, j] = row[name + "_x"], row[name + "_y"]
        print(pitch, "degrees", len(rows), "images so far")
    replay.write(directory / "grid.tsv", rows)
    np.savez_compressed(directory / "measurements.npz", **tables)


class PixelTrial(near_view.Trial):
    def __init__(self, n, pitch, slip, table):
        super().__init__(n, "D", slip)
        self.pitch = math.radians(pitch)
        self.table = table

    def view(self, t, view):
        # Table indices use the simulated scene. The controller only sees the fitted coordinates.
        _, angle, distance, _ = view
        x, y = distance * np.cos(angle), distance * np.sin(angle)
        seen, angle, distance, which = super().view(t, view)
        use = seen & self.down(t)
        i = np.rint(x / STEP).astype(int) - X.start
        j = np.rint(y / STEP).astype(int) - Y.start
        inside = (i >= 0) & (j >= 0) & (i < len(X)) & (j < len(Y))
        reading = np.full((len(x), 2), np.nan)
        reading[inside] = self.table[i[inside], j[inside]]
        seen[use] = np.isfinite(reading[use]).all(axis=1)
        ok = use & seen
        a, b = reading[ok].T
        angle[ok], distance[ok] = np.arctan2(b, a), np.hypot(a, b)
        return seen, angle, distance, np.where(seen, which, -1)


def returns(directory):
    tables = dict(np.load(directory / "measurements.npz"))
    rows = []
    for first in (FIRST, FIRST + BATCH):
        seeds = range(first, first + BATCH)
        for slip in (0, 1):
            for name in ("L", "D", *tables):
                trial = PixelTrial(BATCH, int(name[-2:]), slip, tables[name]) if name in tables else None
                sample, track = near_view.returns(seeds, name, slip, trial=trial)
                np.savez_compressed(directory / f"{first}-{slip}-{name}.npz", **track)
                rows.extend(sample)
                print(first, slip, name, sum(r["belly"] for r in sample))
    replay.write(directory / "returns.tsv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if not forage2d.MATS or forage2d.MAT_NOISE != (4., 0.08) or forage2d.MISS != 0.45:
        parser.error("use SPIDER_MATS=1 SPIDER_MAT_NOISE=4,0.08 SPIDER_MAT=0.15,1,0,0.45")
    args.out.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    measure(args.out)
    returns(args.out)
