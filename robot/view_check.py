"""Exp274: compare masked images at the same two proposed displacements as exp272."""
import argparse
import hashlib
import math
from collections import Counter
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

from robot import mat_replay as replay, room_check as room
from robot.local_replay import walk_data
from spider import mat_slam

MODEL_SHA = "83141175ec78b4ff9a2bb58a4c7c264ba0054d1c2e122e5a8114b79a8d4179ea"


def without_mat(frame):
    mask = cv2.dilate(room.green_pixels(frame), np.ones((31, 31), np.uint8))
    return cv2.inpaint(frame, mask, 3, cv2.INPAINT_TELEA), mask.mean() / 255


def encoder(path, threads):
    import onnxruntime

    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != MODEL_SHA:
            raise ValueError("expected Xenova/dinov2-small c2bb04a, onnx/model.onnx")
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    return onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def encode(session, frames):
    rgb = np.stack([cv2.resize(f, (224, 224), interpolation=cv2.INTER_AREA)[:, :, ::-1] for f in frames])
    x = (rgb / 255. - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    data = np.ascontiguousarray(x.transpose(0, 3, 1, 2), np.float32)
    cls = session.run(["last_hidden_state"], {"pixel_values": data})[0][:, 0].astype(float)
    return cls / np.linalg.norm(cls, axis=1, keepdims=True)


def images(session, log, views, directory):
    frames, coverage = {}, []
    for i, v in enumerate(views):
        if v is not None:
            frame, share = without_mat(cv2.imread(str(directory / log[i]["frame"])))
            frames[i] = frame
            coverage.append(dict(index=i, time=log[i]["time"], masked=share))
    batch = list(frames.values())
    features = np.concatenate([encode(session, batch[i:i + 8]) for i in range(0, len(batch), 8)])
    return frames, coverage, features @ features.T


class Match(NamedTuple):
    count: int
    score: float
    ref: int | None
    visit: int | None


def decide(a, b):
    if max(a, b) < 0.80 or abs(a - b) < 0.03:
        return -1
    return int(b > a)


class Views:
    def __init__(self, log, indices, similarity):
        self.time = np.rint(np.array([r["time"] for r in log]) * 100).astype(int)
        self.pos = np.array([r["pos"] for r in log])
        self.indices = np.array(indices)
        self.similarity = similarity
        h = np.array([log[i]["heading"] for i in indices])
        self.aligned = np.cos(h[:, None] - h) >= math.cos(math.pi / 6)

    def compare(self, ref, visit, delay, shifts):
        window = int(room.WINDOW * 100)
        times = self.time[self.indices]
        blank = Match(0, 0., None, None)
        if self.time[visit] - self.time[ref] <= 2 * window:
            return blank, blank
        a = np.flatnonzero(abs(times - self.time[ref]) <= window)
        b = np.flatnonzero((times >= self.time[visit] - window) &
                           (times <= self.time[visit] + round(100 * delay)))
        i, j = np.nonzero(self.aligned[np.ix_(a, b)])
        first, later = self.indices[a[i]], self.indices[b[j]]
        delta = (self.pos[first] - self.pos[ref]) - (self.pos[later] - self.pos[visit])
        scores = self.similarity[a[i], b[j]]
        matches = []
        for shift in shifts:
            valid = np.flatnonzero(np.linalg.norm(delta - shift, axis=1) <= 0.45)
            if len(valid):
                k = valid[np.argmax(scores[valid])]
                matches.append(Match(len(valid), scores[k], first[k], later[k]))
            else:
                matches.append(blank)
        return tuple(matches)


def comparison(views, row, labels):
    shifts = np.array([[row[f"dx{k}"], row[f"dy{k}"]] for k in (1, 2)])
    args = row["reference"], row["index"], row.get("delay", 0.)
    a, b = views.compare(*args, shifts)
    if views.compare(*args, shifts[::-1]) != (b, a):
        raise AssertionError("match changed under proposal reversal")

    def choice(x, y):
        k = decide(x, y)
        if decide(y, x) != (-1 if k < 0 else 1 - k):
            raise AssertionError("choice depends on proposal order")
        return labels[k] if k >= 0 else "open"

    return dict(row, rays=row["choice"], comparable1=a.count, comparable2=b.count,
                ref1=a.ref, visit1=a.visit, cos1=a.score, ref2=b.ref, visit2=b.visit, cos2=b.score,
                constant=choice(int(a.count > 0), int(b.count > 0)), choice=choice(a.score, b.score))


def run(out, model, threads):
    out.mkdir(exist_ok=True, parents=True)
    cv2.setNumThreads(1)
    session = encoder(model, threads)
    pairs, looks, masks = [], [], []
    for walk in range(2, 7):
        log, positions, mat = walk_data(walk)
        directory = replay.CAPTURES / f"frames{walk}"
        scans = room.scans(log, directory)
        frames, coverage, similarity = images(session, log, scans, directory)
        masks.extend(dict(walk=walk, **r) for r in coverage)
        views = Views(log, list(frames), similarity)
        for row, ref, state, old, new in room.candidates(log, scans):
            scored = comparison(views, row, ("old", "new"))
            looks.append(dict(walk=walk, **room.score_look(scored, ref, state, old, new, positions[row["index"]], mat)))
        controls = [dict(walk=walk, **comparison(views, row, ("right", "wrong")))
                    for row in room.controls(log, scans, positions)]
        print(walk, len(frames), "frames", Counter(r["choice"] for r in controls), flush=True)
        pairs.extend(controls)
    for name, rows in (("pairs", pairs), ("looks", looks), ("mask", masks)):
        replay.write(out / f"{name}.tsv", rows)
    for arm in ("rays", "constant", "choice"):
        print(arm, Counter(r[arm] for r in pairs), Counter(r[arm] for r in looks if not r["delay"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if mat_slam.SLAM != "6,0.10,0.008,2,0.15":
        parser.error("use SPIDER_MAT_SLAM=6,0.10,0.008,2,0.15")
    run(args.out, args.model, args.threads)


if __name__ == "__main__":
    main()
