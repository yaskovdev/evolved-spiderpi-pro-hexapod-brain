"""Exp294: classify low progress from the change of rays left after a camera rotation."""
import argparse
import csv
import io
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from robot import mat_detector as eye, mat_replay, progress
from robot.lie_check import log_of

WIDTH, HEIGHT = 320, 240
FOCAL = eye.F / 2
V, U = np.mgrid[8:HEIGHT-8:8, 8:WIDTH-8:8]
GRID = np.column_stack((U.ravel(), V.ravel()))
WALKS = range(2, 8)
MODES = ("raw", "residual")


def rays(pixels):
    vectors = np.column_stack((pixels - [eye.CX / 2, eye.CY / 2], np.full(len(pixels), FOCAL)))
    return vectors / np.linalg.norm(vectors, axis=1)[:, None]


def changes(a, b):
    """Both statistics use exactly the same matches. Chord length avoids acos near one."""
    rotation, _ = Rotation.align_vectors(b, a)
    return tuple(2 * np.arcsin(np.minimum(1., np.linalg.norm(x - b, axis=1) / 2))
                 for x in (a, rotation.apply(a)))


def view(path):
    grey = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if grey is None or grey.shape != (480, 640):
        raise ValueError(f"missing or mis-sized frame: {path}")
    return cv2.resize(grey, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)


def detail(image):
    x = image.astype(np.float32)
    valid = cv2.blur(x * x, (9, 9)) - cv2.blur(x, (9, 9)) ** 2 >= 4. ** 2
    row, left, right = eye.CLAWS
    valid[row // 2:, left // 2:right // 2] = False
    return valid


def matches(previous, current):
    source = GRID[detail(previous)[V, U].ravel()]
    if not len(source):
        return source, source
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    forward = flow.calc(previous, current, None)
    backward = flow.calc(current, previous, None)
    target = source + forward[source[:, 1], source[:, 0]]
    inside = ((target >= 8) & (target < [WIDTH - 8, HEIGHT - 8])).all(axis=1)
    source, target = source[inside], target[inside]
    if not len(source):
        return source, target
    reverse = cv2.remap(backward, target.astype(np.float32)[:, None], None, cv2.INTER_LINEAR)[:, 0]
    x, y = np.rint(target).astype(int).T
    ok = detail(current)[y, x] & (np.linalg.norm(target + reverse - source, axis=1) <= 1.5)
    return source[ok], target[ok]


def observe(previous, current, odom):
    a, b = matches(previous, current)
    result = dict(matches=len(a), support=None, raw50=None, raw90=None, residual50=None, residual90=None)
    if len(a) < 24:
        return result
    for points in (a, b):
        if len(np.unique(points >= [WIDTH / 2, HEIGHT / 2], axis=0)) < 3:
            return result
    result["support"] = len(a) / len(GRID)
    for mode, angles in zip(MODES, changes(rays(a), rays(b)), strict=True):
        median, high = np.percentile(angles, [50, 90])
        result[mode + "50"], result[mode + "90"] = np.log1p(
            np.array([median, high]) * FOCAL * 0.1 / max(odom, 0.01))
    return result


def predict(rows, walk):
    train = [r for r in rows if r["walk"] != walk and r["eligible"] and r["truth"] is not None]
    test = [r for r in rows if r["walk"] == walk]
    slow, free = (np.median([r["truth"] / r["odom"] for r in train if r["low"] == low]) for low in (1, 0))
    for mode in MODES:
        keys = progress.BASE + (mode + "50", mode + "90", "support")
        for r, p in zip(test, progress.fit(train, test, keys), strict=True):
            if r["support"] is None:
                p = r["p_base"]
            r["p_" + mode] = p
            r[mode] = r["odom"] * (slow * p + free * (1. - p))


def score(walk, rows):
    result = progress.score(walk, rows)
    eligible = [r for r in rows if r["eligible"] and (not walk or r["walk"] == walk)]
    labelled = [r for r in eligible if r["truth"] is not None]
    result.update(flow=sum(r["support"] is not None for r in eligible),
                  scored_flow=sum(r["support"] is not None for r in labelled))
    for mode in ("base", "images", *MODES):
        prob = np.array([r["p_" + mode] for r in labelled])
        low = np.array([bool(r["low"]) for r in labelled])
        result["brier_" + mode] = np.mean((prob - low) ** 2)
        result["mae_" + mode] = np.mean([abs(r[mode] - r["truth"]) for r in labelled])
        result["true_" + mode] = int(((prob >= 0.5) & low).sum())
        result["false_" + mode] = int(((prob >= 0.5) & ~low).sum())
    return result


def replay(archive):
    with ZipFile(archive) as data, data.open("steps.tsv") as f:
        rows = [{k: v if k == "frame" else float(v) if v else None for k, v in row.items()}
                for row in csv.DictReader(io.TextIOWrapper(f), delimiter="\t")]
    for r in rows:
        for k in ("walk", "stalled", "eligible", "low", "delayed", "near", "no_echo", "has_pitch"):
            if r[k] is not None:
                r[k] = int(r[k])
    controls = ("p_base", "p_images", "base", "images")
    expected = [[r[k] for k in controls] for r in rows]
    for walk in WALKS:
        log = log_of(walk)
        pairs = {(a["time"], b["time"]): (a["frame"], b["frame"]) for a, b in zip(log, log[1:])}
        directory = mat_replay.CAPTURES / f"frames{walk}"
        progress.predict(rows, walk)
        for r in rows:
            if r["walk"] != walk:
                continue
            a, b = pairs[r["start"], r["time"]]
            if b != r["frame"]:
                raise ValueError(f"frame mismatch on walk {walk}: {b}")
            r.update(observe(view(directory / a), view(directory / b), r["odom"]))
    np.testing.assert_allclose([[r[k] for k in controls] for r in rows], expected, rtol=0., atol=1e-10)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="exp279.zip from the wiki")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    rows = replay(args.archive)
    for walk in WALKS:
        predict(rows, walk)
    scores = [score(walk, rows) for walk in (*WALKS, 0)]
    window = progress.window(rows, ("odom", "hold", "still", "base", "images", *MODES))
    args.out.mkdir(exist_ok=True, parents=True)
    for name, data in (("steps", rows), ("scores", scores), ("window", [window])):
        mat_replay.write(args.out / f"{name}.tsv", data)
    print(scores[-1], window)
