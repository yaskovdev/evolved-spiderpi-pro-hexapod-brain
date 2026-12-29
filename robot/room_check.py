"""Compare two visits using the room, not the disc (exp272). No overhead data enters the check.

    SPIDER_MAT_SLAM=6,0.10,0.008,2,0.15 python -m robot.room_check runs/exp272 --films
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist

from robot import mat_detector, mat_replay as replay, pose_truth
from spider import forage2d, mat_slam

WINDOW = 12.
DELAY = 5.
CELL = 0.15
HIT = 0.25
HALF_SECTOR = forage2d.FIELD / (forage2d.WALL_RAYS - 1)


def green_pixels(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, (30, 32, 40), (90, 255, 255))
    return cv2.morphologyEx(green, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))


def masked(frame, mats):
    """Veto whole rays near a reported disc or a green patch, even if the detector missed it (#74)."""
    angles = forage2d.WALL_ANGLES
    veto = np.zeros(len(angles), bool)
    for bearing, distance, _ in mats:
        radius = math.asin(0.18 / distance) if distance > 0.18 else math.pi
        veto |= abs(angles - bearing) <= HALF_SECTOR + radius
    columns = np.flatnonzero(green_pixels(frame).any(axis=0))
    bearings = np.arctan((mat_detector.CX - columns) / mat_detector.F)
    return veto | (abs(angles[:, None] - bearings) <= HALF_SECTOR).any(axis=1)


class Scan(NamedTuple):
    hits: np.ndarray
    free: np.ndarray
    masked: int


def scan(row, frame):
    """Logged floor boundaries and the space in front of them, in the raw odometry frame."""
    veto = masked(frame, row["mats"])
    d = np.asarray(row["walls"])
    near = forage2d.WALL_NEAR
    valid = ~veto & (d > near + 0.0005)  # log rounds near bounds to mm
    heading = row["heading"]
    eye = row["pos"] + forage2d.CAMERA_X * np.array([math.cos(heading), math.sin(heading)])
    a = heading + forage2d.WALL_ANGLES
    rays = np.column_stack((np.cos(a), np.sin(a)))
    hit = valid & (d < 1.98)
    steps = np.arange(0., 1.51, 0.10)
    free = valid[:, None] & (steps >= near[:, None]) & (steps <= d[:, None] - HIT)
    i, j = np.nonzero(free)
    return Scan(eye + d[hit, None] * rays[hit], eye + steps[j, None] * rays[i], int(veto.sum()))


def scans(log, frames):
    out = []
    for i, x in enumerate(log):
        if not replay.fresh_frame(x, log[i - 1] if i else {}) or x["walls"] is None or not x["frame"]:
            out.append(None)
            continue
        path = frames / x["frame"]
        frame = cv2.imread(str(path))
        if frame is None:
            raise ValueError(f"cannot read {path}")
        out.append(scan(x, frame))
    return out


def cells(points):
    """Choose representatives before testing translations: a shift cannot create extra votes."""
    _, indices = np.unique(np.floor(points / CELL), return_index=True, axis=0)
    return cKDTree(points[indices])


class Patch(NamedTuple):
    hits: cKDTree
    free: cKDTree


def elapsed(row, anchor):
    # The logger writes centiseconds. In particular, visits exactly 24 s apart still share a frame.
    return round(row["time"] - anchor["time"], 2)


def patch(log, views, anchor, after=0.):
    """Only use frames up to anchor + after seconds. No positions corrected by a mat filter."""
    centre = np.asarray(log[anchor]["pos"])
    use = [v for x, v in zip(log, views, strict=True) if v is not None and -WINDOW <= elapsed(x, log[anchor]) <= after]
    if not use:
        return Patch(cells(np.empty((0, 2))), cells(np.empty((0, 2))))
    return Patch(cells(np.concatenate([s.hits for s in use]) - centre),
                 cells(np.concatenate([s.free for s in use]) - centre))


class Fit(NamedTuple):
    pairs: int
    conflicts: int
    span: float

    @property
    def score(self):
        return self.pairs - self.conflicts / 2

    def beats(self, other):
        return self.pairs >= 3 and self.span >= 0.50 and self.score >= 2 and self.score >= other.score + 2


def conflicts(points, distance, free):
    far = points[distance > HIT]
    return far[free.query(far)[0] <= 0.10]


def evidence(reference, visit, shift):
    """Place the visit's origin at shift in the reference. A wall can match at most one other wall."""
    a, b = reference.hits, visit.hits
    before, after = a.data - shift, b.data + shift
    da, ib = b.query(before)
    db, ia = a.query(after)
    i = np.flatnonzero(da <= HIT)
    i = i[ia[ib[i]] == i]
    clashes = np.concatenate([conflicts(before, da, visit.free) + shift, conflicts(after, db, reference.free)])
    return a.data[i], after[ib[i]], clashes


def fit(reference, visit, shift):
    a, b, clashes = evidence(reference, visit, shift)
    span = min(pdist(points).max(initial=0.) for points in (a, b))
    return Fit(len(a), len(clashes), float(span))


def choose(a, b):
    """Index of the preferred translation, or -1 if the room does not decide."""
    return 0 if a.beats(b) else 1 if b.beats(a) else -1


def comparison(reference, visit, first, second, labels):
    choice = choose(first, second)
    if choose(second, first) != (1 - choice if choice >= 0 else -1):
        raise AssertionError("choice depends on the order of the proposals")
    return dict(reference_hits=reference.hits.n, visit_hits=visit.hits.n,
                pairs1=first.pairs, conflicts1=first.conflicts, span1=first.span, score1=first.score,
                pairs2=second.pairs, conflicts2=second.conflicts, span2=second.span, score2=second.score,
                choice="open" if choice == -1 else labels[choice])


def candidates(log, views):
    """Shadow N, leaving its subsequent positions and decisions alone even when the room disagrees."""
    decisions, last = [], {}
    estimates = replay.estimate(replay.measurements(log), "B", decisions)
    for i, (state, decision) in enumerate(zip(estimates, decisions, strict=True)):
        if ("which", 0) in decision:
            old, new = decision["which", 0]
            j = last[old.mark]
            shifts = [m.position - estimates[j].pos[0] for m in (old, new)]
            gap = elapsed(log[i], log[j])
            separate = gap > 2 * WINDOW
            ref = patch(log, views, j, min(WINDOW, gap))
            for delay in (0., DELAY):
                after = min(delay, elapsed(log[-1], log[i]))
                visit = patch(log, views, i, after)
                fits = [fit(ref, visit, d) if separate else Fit(0, 0, 0.) for d in shifts]
                result = comparison(ref, visit, *fits, ("old", "new"))
                yield dict(reference=j, reference_time=log[j]["time"], index=i, time=log[i]["time"],
                           delay=delay, available=after, overlap=not separate, old_weight=old.weight,
                           dx1=shifts[0][0], dy1=shifts[0][1],
                           dx2=shifts[1][0], dy2=shifts[1][1], **result), estimates[j], state, old, new
        if state.match[0] >= 0:
            last[state.match[0]] = i


def score_look(row, ref, state, old, new, pos, mat):
    """The scorer alone sees the overhead track. An abstention keeps N's last associated vector."""
    before = replay.errors(state, 0, pos, mat)
    result = dict(still=None if pos is None else np.linalg.norm(ref.pos[0] - pos),
                  pose=before["pose"], vector=before["vector"])
    for name, mode in (("old", old), ("new", new)):
        result[name + "_pose"] = None if pos is None else np.linalg.norm(mode.position - pos)
        result[name + "_vector"] = None if pos is None else np.linalg.norm(mode.point - mode.position - (mat - pos))
    chosen = "" if row["choice"] == "open" else row["choice"] + "_"
    result.update(selected_pose=result[chosen + "pose"], selected_vector=result[chosen + "vector"])
    return dict(row, **result)


def controls(log, views, positions):
    """Upper-bound probe: present the true displacement alongside eight wrong ones, one at a time."""
    visible = [i for i, (v, p) in enumerate(zip(views, positions, strict=True)) if v is not None and p is not None]
    references = {i: patch(log, views, i, WINDOW) for i in visible}
    angle = np.arange(8) * math.tau / 8
    offsets = np.column_stack((np.cos(angle), np.sin(angle)))
    for i in visible:
        visit = patch(log, views, i)
        for j in visible:
            if elapsed(log[i], log[j]) <= 2 * WINDOW:
                break
            delta = positions[i] - positions[j]
            if np.linalg.norm(delta) > 0.60:
                continue
            ref = references[j]
            right = fit(ref, visit, delta)
            for k, offset in enumerate(offsets):
                other = delta + offset
                result = comparison(ref, visit, right, fit(ref, visit, other), ("right", "wrong"))
                yield dict(reference=j, reference_time=log[j]["time"], index=i, time=log[i]["time"], direction=45 * k,
                           dx1=delta[0], dy1=delta[1], dx2=other[0], dy2=other[1], **result)


def run(out, films):
    out.mkdir(exist_ok=True, parents=True)
    looks, pairs, coverage = [], [], []
    for walk in range(2, 7):
        with (replay.CAPTURES / f"walk{walk}.jsonl").open() as f:
            log = [json.loads(line) for line in f]
        views = scans(log, replay.CAPTURES / f"frames{walk}")
        proposals = list(candidates(log, views))
        track = pose_truth.align(log, replay.CAPTURES / f"walk{walk}-pair.csv")
        positions = [None if (j := track.at(r["time"])) is None else track.local(track.positions[j]) for r in log]
        mat = track.local(track.disc)
        walk_looks = [score_look(dict(walk=walk, **row), ref, state, old, new, positions[row["index"]], mat)
                      for row, ref, state, old, new in proposals]
        walk_pairs = [dict(walk=walk, **row) for row in controls(log, views, positions)]
        looks.extend(walk_looks)
        pairs.extend(walk_pairs)
        counts = Counter(r["choice"] for r in walk_pairs)
        print(f"walk {walk}: {len(walk_pairs) // 8} visit pairs, controls {dict(counts)}")
        if films:
            from robot.room_film import examples
            examples(out, walk, log, views, walk_looks, walk_pairs)
        for i, view in enumerate(views):
            if view is not None:
                coverage.append(dict(walk=walk, index=i, time=log[i]["time"], masked=view.masked,
                                     endpoints=len(view.hits), free=len(view.free),
                                     visible=int(positions[i] is not None)))
    for name, rows in (("looks", looks), ("pairs", pairs), ("coverage", coverage)):
        replay.write(out / f"{name}.tsv", rows)
    totals = Counter(r["choice"] for r in pairs)
    print(f"controls: {len(pairs)}   right {totals['right'] / len(pairs):.2%}"
          f"   wrong {totals['wrong'] / len(pairs):.2%}")
    for delay in (0., DELAY):
        rows = [r for r in looks if r["delay"] == delay]
        visible = [r for r in rows if r["pose"] is not None]
        fields = ("still", "pose", "vector", "selected_pose", "selected_vector")
        errors = "  ".join(f"{key} {np.median([r[key] for r in visible]):.3f}" for key in fields)
        print(f"look +{delay:g} s: {dict(Counter(r['choice'] for r in rows))}   medians ({len(visible)}): {errors}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--films", action="store_true")
    args = parser.parse_args()
    if mat_slam.SLAM != "6,0.10,0.008,2,0.15" or mat_slam.EXPIRE != 10.:
        parser.error("use SPIDER_MAT_SLAM=6,0.10,0.008,2,0.15 with the default expiry (10 s)")
    cv2.setNumThreads(1)
    run(args.out, args.films)


if __name__ == "__main__":
    main()
