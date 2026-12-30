"""Exp279: a visual progress measurement and walk-held-out predictions. No overhead data in observe()."""
import argparse
import math
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from robot import mat_detector as eye, mat_replay as replay, pose_truth, room_check
from robot.lie_check import HEIGHT, log_of
from spider import forage2d

CELL, SEARCH = 0.01, 26
XY = np.mgrid[180:0:-1, 130:-130:-1].astype(np.float32) * CELL
BASE = ("odom", "turn", "stalled", "pitch", "has_pitch", "near", "no_echo")
VISUAL = ("visual_ratio", "peak", "still_advantage")


def floor(frame, pitch, yaw):
    """Band-pass floor detail in axes of the initial body, centred on this body. Mask off the robot."""
    half = cv2.resize(frame, (320, 240), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(cv2.GaussianBlur(half, (3, 3), 0), cv2.COLOR_BGR2Lab)
    valid, _, _ = eye.floor_of(lab.astype(np.float32))
    valid |= room_check.green_pixels(half) != 0
    row, left, right = eye.CLAWS
    valid[row // 2:, left // 2:right // 2] = False
    c, s = math.cos(yaw), math.sin(yaw)
    x = c * XY[0] + s * XY[1] - forage2d.CAMERA_X
    y = -s * XY[0] + c * XY[1]
    u, v = eye.ground_to_image(np.maximum(x, 0.), y, HEIGHT, math.radians(pitch))
    u, v = (u / 2).astype(np.float32), (v / 2).astype(np.float32)
    visible = cv2.remap(valid.astype(np.uint8), u, v, cv2.INTER_NEAREST)
    visible[(x < 0.35) | (x > 1.6)] = 0
    mask = cv2.erode(visible, np.ones((7, 7), np.uint8)).astype(np.float32)
    light = cv2.remap(lab[:, :, 0].astype(np.float32), u, v, cv2.INTER_LINEAR)
    detail = cv2.GaussianBlur(light, (0, 0), 0.8) - cv2.GaussianBlur(light, (0, 0), 3.)
    return np.clip(detail, -18., 18.) * mask, mask


def shifts(previous, current):
    """Cosine of the two sets of details on their *common* visible area at each possible displacement."""
    a, ma = previous
    b, mb = current

    def cross(left, right):
        return cv2.matchTemplate(np.pad(right, SEARCH), left, cv2.TM_CCORR)

    count = cross(ma, mb)
    aa, bb = cross(a * a, mb), cross(ma, b * b)
    norm = np.sqrt(np.maximum(aa * bb, 1.))
    score = cross(a, b) / norm
    score[(count < 600) | (norm < count)] = np.nan
    return score


def common_advantage(previous, current, di, dj):
    """Sensitivity check: use only floor cells visible under both the zero and odometry shifts."""
    a, ma = previous
    b, mb = current
    shifted, visible = (np.roll(x, (-di, -dj), axis=(0, 1)) for x in (b, mb))
    for axis, delta in enumerate((di, dj)):
        if delta:
            edge = slice(-delta, None) if delta > 0 else slice(None, -delta)
            visible.swapaxes(0, axis)[edge] = 0.
    keep = (ma * mb * visible) > 0
    n = int(keep.sum())
    if n < 600:
        return None
    x, y, z = a[keep], b[keep], shifted[keep]
    norm = np.linalg.norm(x)
    zero, full = norm * np.linalg.norm(y), norm * np.linalg.norm(z)
    if min(zero, full) < n:
        return None
    return float((x @ y) / zero - (x @ z) / full)


def match(previous, current, step):
    score = shifts(previous, current)
    i, j = np.rint(step / CELL).astype(int) + SEARCH
    if not (0 <= i < len(score) and 0 <= j < len(score)):
        return None
    zero, full = score[SEARCH, SEARCH], score[i, j]
    if not np.isfinite(zero + full):
        return None
    row, col = np.unravel_index(np.nanargmax(score), score.shape)
    peak = float(score[row, col])
    if peak < 0.20:
        return None
    return dict(dx=(row - SEARCH) * CELL, dy=(col - SEARCH) * CELL, peak=peak,
                still_advantage=float(zero - full), common=common_advantage(previous, current, i - SEARCH, j - SEARCH))


def observe(walk, log):
    pitch = 16.9 if walk <= 3 else 19.
    previous = None
    for i, b in enumerate(log):
        a = log[i - 1] if i else {}
        if not replay.fresh_frame(b, a) or not b["frame"]:
            previous = None
            continue
        frame = cv2.imread(str(replay.CAPTURES / f"frames{walk}" / b["frame"]))
        if previous is not None and 0.8 <= b["time"] - a["time"] <= 1.2:
            delta = np.subtract(b["pos"], a["pos"])
            c, s = math.cos(a["heading"]), math.sin(a["heading"])
            step = np.array([[c, s], [-s, c]]) @ delta
            turn = b["heading"] - a["heading"]
            d = np.linalg.norm(delta)
            echo = b["reading"]
            visual = match(floor(previous, pitch, 0.), floor(frame, pitch, turn), step)
            r = dict(walk=walk, start=a["time"], time=b["time"], frame=b["frame"], odom=d,
                     ox=delta[0], oy=delta[1], turn=abs(turn), stalled=int(b["stalled"]),
                     pitch=b["pitch_spread"] or 0., has_pitch=int(b["pitch_spread"] is not None),
                     near=int(echo is not None and echo < 0.60), no_echo=int(echo is None or echo >= 4.),
                     dx=None, dy=None, peak=None, still_advantage=None, visual_ratio=None, common=None)
            if visual is not None:
                r.update(visual)
                r["visual_ratio"] = min(2., math.hypot(r["dx"], r["dy"]) / max(0.01, d))
            yield i, r
        previous = frame


def labelled(walk):
    log = log_of(walk)
    rows = list(observe(walk, log))
    track = pose_truth.align(log, replay.CAPTURES / f"walk{walk}-pair.csv")
    for i, r in rows:
        a, b = track.at(r["start"]), track.at(r["time"])
        if a is not None and b is not None:
            moved = np.linalg.norm(track.positions[b] - track.positions[a])
        else:
            moved = None
        # A later timestamp excludes a possibly delayed decision from scoring only, never a feature.
        delayed = i + 1 < len(log) and log[i + 1]["time"] - r["time"] > 1.5
        usable = r["odom"] >= 0.08 and not delayed
        r.update(delayed=int(delayed), eligible=int(usable), truth=moved,
                 low=None if moved is None else int(moved < 0.5 * r["odom"]))
        yield r


def fit(train, test, keys):
    """L2 logistic calibration. Missing visual measurements give the training mean after centring."""
    def matrix(rows):
        return np.array([[r[k] for k in keys] for r in rows], float)

    x = matrix(train)
    mean, scale = np.nanmean(x, axis=0), np.maximum(1e-6, np.nanstd(x, axis=0))

    def design(values):
        return np.column_stack([np.ones(len(values)), np.nan_to_num((values - mean) / scale)])

    x = design(x)
    y = np.array([r["low"] for r in train])

    def objective(beta):
        z = x @ beta
        penalty = 5. * beta
        penalty[0] = 0.
        loss = (np.logaddexp(0., z) - y * z).sum() + 0.5 * beta @ penalty
        return loss, x.T @ (expit(z) - y) + penalty

    result = minimize(objective, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B")
    if not result.success:
        raise ValueError(result.message)
    return expit(design(matrix(test)) @ result.x)


def predict(rows, walk):
    train = [r for r in rows if r["walk"] != walk and r["eligible"] and r["truth"] is not None]
    test = [r for r in rows if r["walk"] == walk]
    slow, free = (np.median([r["truth"] / r["odom"] for r in train if r["low"] == low]) for low in (1, 0))
    base, images = fit(train, test, BASE), fit(train, test, BASE + VISUAL)
    for r, p, q in zip(test, base, images, strict=True):
        if r["peak"] is None:
            q = p
        r.update(p_base=p, p_images=q, base=r["odom"] * (slow * p + free * (1. - p)),
                 images=r["odom"] * (slow * q + free * (1. - q)), hold=r["odom"] * (1 - r["stalled"]), still=0.)


def score(walk, rows):
    eligible = [r for r in rows if r["eligible"] and (not walk or r["walk"] == walk)]
    group = [r for r in eligible if r["truth"] is not None]
    record = dict(walk=walk, eligible=len(eligible), truth=len(group), low=sum(r["low"] for r in group),
                  matched=sum(r["peak"] is not None for r in group))
    for key in ("base", "images"):
        record["brier_" + key] = np.mean([(r["p_" + key] - r["low"]) ** 2 for r in group])
    for key in ("odom", "still", "hold", "base", "images"):
        record["mae_" + key] = np.mean([abs(r[key] - r["truth"]) for r in group])
    return record


def sensitivity(rows):
    paired = [dict(r, still_advantage=r["common"], peak=r["peak"] if r["common"] is not None else None) for r in rows]
    for r in paired:
        if r["peak"] is None:
            r["visual_ratio"] = None
    walks = sorted({r["walk"] for r in rows})
    for walk in walks:
        predict(paired, walk)
    return [score(walk, paired) for walk in (*walks, 0)], window(paired)


def window(rows, methods=("odom", "hold", "base", "images")):
    """Score net travel, not the sum of lengths. Keep direction, adjust only the amount travelled."""
    group = [r for r in rows if r["walk"] == 7 and 64. <= r["start"] and r["time"] <= 70.1]
    if len(group) != 6 or any(a["time"] != b["start"] for a, b in zip(group, group[1:])):
        raise ValueError("missing observations in the walk 7 window")
    track = pose_truth.align(log_of(7), replay.CAPTURES / "walk7-pair.csv")
    a, b = track.at(group[0]["start"]), track.at(group[-1]["time"])
    if a is None or b is None:
        raise ValueError("missing endpoint on walk 7")
    result = dict(truth=np.linalg.norm(track.positions[b] - track.positions[a]))
    for key in methods:
        steps = [(r[key] / r["odom"]) * np.array([r["ox"], r["oy"]]) for r in group]
        result[key] = np.linalg.norm(np.sum(steps, axis=0))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    walks = range(2, 8)
    rows = [r for walk in walks for r in labelled(walk)]
    for walk in walks:
        predict(rows, walk)
    summary = [score(walk, rows) for walk in (*walks, 0)]
    args.out.mkdir(parents=True, exist_ok=True)
    check, interval = sensitivity(rows)
    for name, table in (("steps", rows), ("scores", summary), ("window", [window(rows)]),
                        ("common", check), ("common-window", [interval])):
        replay.write(args.out / f"{name}.tsv", table)
        if name != "steps":
            print(*table[0])
            for row in table:
                print(*(f"{value:.4f}" if isinstance(value, float) else value for value in row.values()))


if __name__ == "__main__":
    main()
