"""Exp281: compare camera-only measurements on frozen films. Only the scorer uses the overhead pose."""
import argparse
import math
from pathlib import Path

import cv2
import numpy as np

from robot import mat_detector as eye, mat_replay as replay, pose_truth, rim
from robot.lie_check import HEIGHT, log_of
from spider import forage2d


def measurements(frame, pitch):
    found = eye.detect(frame, HEIGHT, pitch)
    old = None if found is None else found[1] * np.array([math.cos(found[0]), math.sin(found[0])])
    return {"old": old, "rim": rim.detect(frame, pitch)}


def score(frame, pitch, truth=None, *, sheet=False):
    row = dict(x=None, y=None)
    if truth is not None:
        row["x"], row["y"] = truth
    for name, v in measurements(frame, pitch).items():
        if sheet and v is not None:
            u, w = eye.ground_to_image(*v, HEIGHT, math.radians(pitch))
            if not (200 <= u <= 380 and 185 <= w <= 285):
                v = None
        row[name + "_x"], row[name + "_y"] = (None, None) if v is None else v
        row[name + "_error"] = None if v is None or truth is None else np.linalg.norm(v - truth)
    return row


def controls():
    root = replay.CAPTURES.parent
    for film in ("disc-c0.5-e100", "disc-c0.5-eauto", "open", "turn-room", "wall-0.5", "wall-0.75", "lit-1"):
        positive = film.startswith("disc")
        folder = "disc-20261227" if positive else "ranges-20261219"
        for i, frame in enumerate(eye.frames_of(root / folder / f"{film}.npz")):
            row = score(frame, 16.9)
            for name in ("old", "rim"):
                x, y = row[name + "_x"], row[name + "_y"]
                row[name + "_pass"] = int(x is not None and (not positive or (
                    abs(math.hypot(x, y) - 0.5) <= 0.1 and abs(math.atan2(y, x)) <= math.radians(15))))
            yield dict(film=film, index=i, **row)
    sheet = cv2.imread(str(replay.CAPTURES / "frames3/00126-0126.01.jpg"))
    row = score(sheet, 19., sheet=True)
    yield dict(film="sheet", index=126, **row, old_pass=int(row["old_x"] is not None),
               rim_pass=int(row["rim_x"] is not None))


def walks():
    for walk in range(1, 8):
        log = log_of(walk)
        track = pose_truth.align(log, replay.CAPTURES / f"walk{walk}-pair.csv") if walk in (2, 4, 7) else None
        pitch = 16.9 if walk <= 3 else 19.
        for i, r in enumerate(log):
            if not r["frame"] or not replay.fresh_frame(r, log[i - 1] if i else {}):
                continue
            frame = cv2.imread(str(replay.CAPTURES / f"frames{walk}" / r["frame"]))
            t = r["time"] - r["frame_age"]
            truth = None
            near = False
            if track is not None and (j := track.at(t)) is not None:
                truth = forage2d.turned(track.disc - track.positions[j:j + 1], -track.headings[j])[0]
                truth[0] -= forage2d.CAMERA_X
                near = 0.2 <= truth[0] <= 0.8 and abs(math.atan2(truth[1], truth[0])) <= math.radians(30)
            yield dict(walk=walk, time=r["time"], frame=r["frame"], captured=t, pitch=pitch, near=int(near),
                       **score(frame, pitch, truth))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    directory = parser.parse_args().out
    directory.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    for name, rows in (("controls", controls()), ("walks", walks())):
        data = list(rows)
        replay.write(directory / f"{name}.tsv", data)
        print(name, len(data), "old / rim", *(sum(r[k + "_x"] is not None for r in data) for k in ("old", "rim")))
