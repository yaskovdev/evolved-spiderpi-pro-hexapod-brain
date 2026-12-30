#!/usr/bin/env python3
"""
A draft charging-mat detector for the claw camera (wiki experiment 245): from one frame, the mat's bearing and distance
as the tagless world tells them (spider/forage2d.py camera with SPIDER_MATS: from the eye, CAMERA_X ahead of the body,
the bearing off the heading in radians, + left).

The floor ahead is warped into a top view (CELL m a cell) by the floor's geometry (the camera h m high, pitch degrees
down, F px focal length, robot/eyes_video.py). There a mat-sized square's mean Lab colour is compared with the mean of
each of the four strips beside it (near, far, left, right), in units of the frame's own spread of such differences, the
lightness weighed less than the colour (the floor's boards and glare differ most in lightness; the foil is greyer than
the floor, darker in the usual light and brighter in dim light). The response is the weakest side's contrast, so a band
across the floor (a wall's foot) or along it (tape, glare) does not count; the frame's left or right edge may cut one
side off. Every side the frame sees must lie on the floor (floor-coloured pixels joined to those beside the claws, with
their holes filled), which rules out the foot of a wall or of furniture. The best square's centre is the mat's.

    python robot/mat_detector.py FILM.npz [...]          # per film: share of frames found, median distance, bearing
    python robot/mat_detector.py evaluate [OUT.png]      # the Mat session's films against their truth, films with no mat
"""
import functools
import glob
import json
import math
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from spider.forage2d import CAMERA_X, MAT_NEAR  # noqa: E402
from spider.world2d import SONAR_X  # noqa: E402

F = 505.0
CX, CY = 320, 240
CLAWS = (340, 170, 490)  # robot/eyes_video.py's, widened by its shadow and glare
MAT = 0.28
CELL = 0.02
NEAR, FAR, SIDE = 0.35, 3.6, 2.0
# Thresholds, set by looking at the score of the true mat and of the best false one on mat-c1.0-e100, c2.0-e100,
# c1.0-eauto, c2.0-eauto and the films with no mat open, turn-room, wall-0.5, wall-0.75 and lit-1 (wiki experiment 245).
SCORE = 4.5  # the weakest side's contrast a mat needs
COVER = 0.45  # the share of the mat's square (and of each side beside it) that must lie within the frame
FLOOR_LIKE = 6.0  # a pixel is floor-coloured within this Mahalanobis distance of the floor beside the claws
FLOOR_AROUND = 0.5  # the share of each side beside it that must be floor
WEIGHTS = np.float32([0.25, 1.0, 1.0])  # L, a, b
CLOSEST = MAT_NEAR  # m ahead: nearer, the robot's own legs and claws (the model's camera sees no nearer either)
# The green disc (Bambu PLA Matte Apple Green, 25 cm: robot/captures/disc-20261227) is greener than the parquet beside
# it: the square's mean a* (OpenCV's 8-bit Lab) at least GREEN below that of every floor side the frame sees. The disc
# reads 15-40 below, 9-12 only at 1 m and 30 degrees in the dark exposure (exposure=100); the parquet's false mats of
# ranges-20261219 (turn-room) about 0, those of a frame whose auto exposure is settling up to 11. Being a mean over the
# mat's square, it also asks for a green patch near a mat's size. Over the disc session's frames: 1143 true of 1184
# kept, every false mat of the films with no mat gone (robot/mat_eval.py).
GREEN = 10.0
SCALE = 2  # the frame is halved first


def ground_to_image(x, y, h, pitch):
    """The pixel (column, row) of the floor point x m ahead of the camera and y m to its left."""
    c, s = math.cos(pitch), math.sin(pitch)
    z = x * c + h * s
    return CX - F * y / z, CY + F * (h * c - x * s) / z


def image_to_ground(u, v, h, pitch):
    """Inverse floor projection in metres from the eye, +left. Rays at or above the horizon have no hit."""
    c, s = math.cos(pitch), math.sin(pitch)
    row = (np.asarray(v) - CY) / F
    depth = h / np.where(s + row * c > 0, s + row * c, np.nan)
    return depth * (c - row * s), depth * (CX - np.asarray(u)) / F


@functools.lru_cache(maxsize=16)
def geometry(h, pitch):
    """The homography from the top view's cells to the halved frame's pixels, and the cells the frame sees (not the
    claws)."""
    corners = [(FAR, SIDE), (FAR, -SIDE), (NEAR, -SIDE), (NEAR, SIDE)]
    cells = np.float32([[(SIDE - y) / CELL, (FAR - x) / CELL] for x, y in corners])
    pixels = np.float32([[v / SCALE for v in ground_to_image(x, y, h, pitch)] for x, y in corners])
    homography = cv2.getPerspectiveTransform(cells, pixels)
    seen = np.ones((480 // SCALE, 640 // SCALE), np.uint8)
    seen[CLAWS[0] // SCALE:, CLAWS[1] // SCALE:CLAWS[2] // SCALE] = 0
    seen[:2], seen[-2:], seen[:, :2], seen[:, -2:] = 0, 0, 0, 0
    size = (round(2 * SIDE / CELL), round((FAR - NEAR) / CELL))
    seen = cv2.warpPerspective(seen, homography, size, flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
    return homography, seen > 0, size


def floor_of(lab):
    """The floor in the halved frame (as robot/eyes_video.py tells it: Lab, Mahalanobis distance from the colour beside
    the claws): the floor-coloured pixels joined to those beside the claws, with the holes in it (the mat, glare)
    filled; and the floor's colour (mean, inverse covariance)."""
    pixels = np.concatenate([lab[200:225, 20:100].reshape(-1, 3), lab[200:225, 220:300].reshape(-1, 3)])
    mean = pixels.mean(0)
    inverse = np.linalg.inv(np.cov(pixels.T) + np.eye(3) * 4)
    diff = lab - mean
    like = (np.einsum("hwi,ij,hwj->hw", diff, inverse, diff) < FLOOR_LIKE ** 2).astype(np.uint8)
    like[CLAWS[0] // SCALE:, CLAWS[1] // SCALE:CLAWS[2] // SCALE] = 1
    like = cv2.morphologyEx(like, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    _, labels = cv2.connectedComponents(like)
    floor = np.isin(labels, np.unique(labels[200:225, 20:100])) & (labels > 0)
    n, holes = cv2.connectedComponents((~floor).astype(np.uint8))
    border = np.unique(np.concatenate([holes[0], holes[-1], holes[:, 0], holes[:, -1]]))
    floor |= ~np.isin(holes, border)
    return floor, mean, inverse


def box(image, size):
    return cv2.boxFilter(image, -1, size, normalize=False, borderType=cv2.BORDER_CONSTANT)


def mean_of(image, weight, size):
    """The mean of image over a box of size (cells across, cells deep) around each cell, over the cells seen."""
    total = box(image, size)
    count = np.maximum(box(weight, size), 1.0)
    return total / (count[..., None] if total.ndim == 3 else count)


def shifted(image, di, dj):
    """image[i + di, j + dj] at each cell (0 outside)."""
    out = np.zeros_like(image)
    h, w = image.shape[:2]
    out[max(-di, 0):h - max(di, 0), max(-dj, 0):w - max(dj, 0)] = \
        image[max(di, 0):h - max(-di, 0), max(dj, 0):w - max(-dj, 0)]
    return out


def detect(frame, h=0.39, pitch=16.9, debug=None, green=GREEN):
    """The mat seen in a BGR frame (640x480): (bearing rad + left, distance m from the camera, score), or None.
    green: how much greener (a*) than the floor beside it a mat must be (GREEN, the green disc), None for any colour
    (the foil mats of wiki experiment 245). debug: a dict that gets the top view, the response and the greenness."""
    pitch = math.radians(pitch)
    homography, seen, size = geometry(round(h, 4), round(pitch, 6))
    small = cv2.resize(frame, (640 // SCALE, 480 // SCALE), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(cv2.GaussianBlur(small, (3, 3), 0), cv2.COLOR_BGR2Lab)
    floor, mean, _ = floor_of(lab.astype(np.float32))
    if not 1 <= mean[0] <= 245:
        return None  # dark, or blinded by light: nothing to see
    top = cv2.warpPerspective(lab, homography, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    top = top.astype(np.float32) * seen[..., None]
    weight = seen.astype(np.float32)
    inner, side = round(MAT / CELL) | 1, round(MAT / CELL / 2) | 1
    inside = mean_of(top, weight, (inner, inner))
    cover_in = box(weight, (inner, inner)) / inner ** 2
    floor = cv2.warpPerspective(floor.astype(np.float32), homography, size,
                                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP) * weight
    away = (inner + side) // 2 + 1
    sides, covers, floors = [], [], []
    for size_, di, dj in (((inner, side), -away, 0), ((inner, side), away, 0), ((side, inner), 0, -away),
                          ((side, inner), 0, away)):
        sides.append(shifted(mean_of(top, weight, size_), di, dj))
        covers.append(shifted(box(weight, size_), di, dj) / (inner * side))
        floors.append(shifted(mean_of(floor, weight, size_), di, dj))
    ahead = FAR - (np.arange(size[1]) + 0.5) * CELL
    valid = (cover_in >= COVER) & (ahead >= CLOSEST)[:, None] & seen
    if not valid.any():
        return None
    # The frame's noise: how much a mat-sized square differs from the strip beyond it, over the cells seen.
    differences = [inside - m for m in sides]
    noise = 1.4826 * np.median(np.abs(differences[0][valid]), 0) + 1.0
    contrasts = np.stack([np.sqrt((((d / noise) * WEIGHTS) ** 2).sum(2)) for d in differences])
    covered = np.stack(covers) >= COVER
    on_floor = np.stack(floors) >= FLOOR_AROUND
    # The weakest side the frame sees: a band across the floor (a wall's foot, a shadow) or along it (tape, glare) is
    # like the floor on two sides. The left or right edge may cut one side off, not the claws (a mat under them is too
    # near to tell from the robot's glare and shadow); a side off the floor means a wall's or furniture's foot.
    good = covered & on_floor
    response = np.min(np.where(good, contrasts, np.inf), 0)
    framed = covered[0] & covered[1] & (covered[2] | covered[3])
    response = np.where((good == covered).all(0) & framed & valid, response, 0.0)
    # How much greener the square is than its greenest floor side (a* lower), over the sides the frame sees.
    greenness = np.min(np.where(good, np.stack([m[..., 1] for m in sides]) - inside[..., 1], np.inf), 0)
    if debug is not None:
        debug.update(any_colour=response.copy(), greenness=greenness)
    if green is not None:
        response = np.where(greenness >= green, response, 0.0)
    i, j = np.unravel_index(np.argmax(response), response.shape)
    score = float(response[i, j])
    if debug is not None:
        debug.update(top=top, response=response, seen=seen, peak=(i, j), contrasts=contrasts, floors=np.stack(floors))
    if score < SCORE:
        return None
    x, y = FAR - (i + 0.5) * CELL, SIDE - (j + 0.5) * CELL
    return math.atan2(y, x), math.hypot(x, y), score


def frames_of(path):
    """A film's frames (BGR) from camera_probe.py film's npz."""
    for f in np.load(path, allow_pickle=True)["frames"]:
        yield cv2.imdecode(f, cv2.IMREAD_COLOR) if f.ndim == 1 else f


FILM = re.compile(r"mat-(?:c([\d.]+)|f([\d.]+)-l([\d.]+)|([\d.]+)edge)")


def truth(name):
    """The mat's (bearing rad, distance m) from the camera for a Mat session film, from its name (notes.txt): the
    mat's centre D m ahead of the sonar's front (f: ahead and l: left; edge: the near edge, the centre 0.14 m on)."""
    m = FILM.match(name)
    if not m:
        return None
    ahead, left = (float(m[1]), 0.0) if m[1] else (float(m[2]), float(m[3])) if m[2] else (float(m[4]) + MAT / 2, 0)
    x = ahead + SONAR_X - CAMERA_X
    return math.atan2(left, x), math.hypot(x, left)


def film(path, h=0.39, pitch=16.9, green=None):
    """Per frame of a film: the detection (or None) and the time it took (s); green as detect's (None: the foil
    mats this CLI was tuned on)."""
    out = []
    for frame in frames_of(path):
        t = time.perf_counter()
        found = detect(frame, h, pitch, green=green)
        out.append((found, time.perf_counter() - t))
    return out


def summary(path, found):
    hits = [f for f, _ in found if f is not None]
    share = len(hits) / max(len(found), 1)
    distance = float(np.median([f[1] for f in hits])) if hits else math.nan
    bearing = math.degrees(float(np.median([f[0] for f in hits]))) if hits else math.nan
    return dict(film=Path(path).stem, frames=len(found), found=share, distance=distance, bearing=bearing,
                ms=1000 * float(np.median([t for _, t in found])), truth=truth(Path(path).stem))


def row(s):
    t = s["truth"]
    true = f"{t[1]:5.2f} {math.degrees(t[0]):5.1f}" if t else "    -     -"
    error = f"{100 * (s['distance'] / t[1] - 1):+6.1f}% {s['bearing'] - math.degrees(t[0]):+5.1f}" \
        if t and s["found"] > 0 else "      -     -"
    return (f"| {s['film']:<22} | {s['frames']:4d} | {100 * s['found']:5.1f} | {s['distance']:5.2f} | "
            f"{s['bearing']:+6.1f} | {true} | {error} | {s['ms']:4.1f} |")


HEADER = ("| film                   | frames | found % | distance m | bearing ° | truth m, ° | distance err, bearing err "
          "| ms |\n|---|---|---|---|---|---|---|---|")


def figure(paths, out):
    """One frame of each film with the detection drawn on it, in a grid: the middle one of the frames where a mat was
    found (else the film's middle one), with the share of frames where one was."""
    tiles = []
    for path in paths:
        frames = list(frames_of(path))
        hits = [k for k, frame in enumerate(frames) if detect(frame, green=None) is not None]
        frame = frames[hits[len(hits) // 2] if hits else len(frames) // 2].copy()
        found = detect(frame, green=None)
        view = frame if frame.mean() > 40 else cv2.convertScaleAbs(frame, alpha=3)
        if found is not None:
            x, y = found[1] * math.cos(found[0]), found[1] * math.sin(found[0])
            square = [ground_to_image(x + a, y + b, 0.39, math.radians(16.9))
                      for a, b in ((-MAT / 2, -MAT / 2), (-MAT / 2, MAT / 2), (MAT / 2, MAT / 2), (MAT / 2, -MAT / 2))]
            cv2.polylines(view, [np.int32(square)], True, (0, 255, 0), 2)
        text = f"{math.degrees(found[0]):+.1f} deg, {found[1]:.2f} m" if found else "no mat"
        cv2.putText(view, f"{Path(path).stem}: found in {100 * len(hits) / len(frames):.0f} %", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(view, text, (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0) if found else (0, 0, 255), 2)
        tiles.append(cv2.resize(view, (480, 360)))
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(out, np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]))


def evaluate(root, out=None):
    """The Mat session's films and the films with no mat (ranges-20261219): a table, and the figure if out."""
    mats = sorted(glob.glob(f"{root}/mat-20261224/mat-*.npz"))
    empty = sorted(glob.glob(f"{root}/ranges-20261219/*.npz"))
    print(HEADER)
    total, false = 0, 0
    for path in mats + empty:
        found = film(path)
        print(row(summary(path, found)), flush=True)
        if path in empty:
            total += len(found)
            false += sum(f is not None for f, _ in found)
    print(f"\nfalse mats: {false} of {total} frames with no mat ({100 * false / max(total, 1):.1f} %)")
    if out:
        pick = [f"{root}/mat-20261224/{n}.npz" for n in ("mat-c1.0-e100", "mat-c2.0-e100", "mat-c2.0-eauto",
                                                         "mat-c3.0-eauto", "mat-f1.3-l0.73-eauto",
                                                         "mat-c1.5-dim-eauto")]
        figure(pick + [f"{root}/ranges-20261219/{n}.npz" for n in ("open", "turn-room")], out)


if __name__ == "__main__":
    if sys.argv[1] == "evaluate":
        evaluate(str(Path(__file__).resolve().parent / "captures"), sys.argv[2] if len(sys.argv) > 2 else None)
    else:
        print(HEADER)
        for p in sys.argv[1:]:
            print(row(summary(p, film(p))))
