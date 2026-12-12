"""
Tracks the robot in the phone's video of the command plan (plan.mp4) and puts it on the floor (floor-calibration-wide):
the background is the frames' median, the robot the largest dark change on the floor. Writes track.json: per frame its
video time and the floor position (m) of the blob's centroid (a few cm off the body's centre, as the body stands ~10 cm
high, but steady for the same pose), plus a contact-sheet image track.png.

    python robot/captures/live-20261212/track.py [name]   (name.mp4 -> name-track.json, name-track.png; default plan,
                                                          whose files are track.json and track.png)
"""
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SCALE = 0.5


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "plan"
    prefix = "" if name == "plan" else name + "-"
    H = np.array(json.load(open(os.path.join(HERE, "floor-calibration-wide.json")))["H_floor_to_image"])
    to_floor = np.linalg.inv(H)
    capture = cv2.VideoCapture(os.path.join(HERE, name + ".mp4"))
    frames, times = [], []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        times.append(capture.get(cv2.CAP_PROP_POS_MSEC) / 1000)
        frames.append(cv2.cvtColor(cv2.resize(frame, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA),
                                   cv2.COLOR_BGR2GRAY))
    background = np.median(np.stack(frames[::12]), axis=0).astype(np.uint8)
    floor = np.zeros_like(background)
    corners = np.array([[x, y, 1] for x in (-2.5, 1.5) for y in (-2.0, 2.5)], float) @ H.T
    region = (corners[:, :2] / corners[:, 2:] * SCALE).astype(np.int32)
    cv2.fillConvexPoly(floor, cv2.convexHull(region), 255)
    track, last = [], None
    for t, grey in zip(times, frames):
        change = cv2.subtract(background, grey)  # the robot is darker than the floor
        mask = ((change > 40) & (floor > 0)).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
        if count < 2:
            track.append([t, None, None, 0])
            continue
        best = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        ys, xs = np.nonzero(labels == best)
        u, v = xs.mean() / SCALE, ys.mean() / SCALE
        p = to_floor @ [u, v, 1]
        last = (p[:2] / p[2]).tolist()
        track.append([t, *last, int(stats[best, cv2.CC_STAT_AREA])])
    json.dump({"about": __doc__.strip().splitlines()[0], "columns": ["video_s", "x", "y", "area_px"], "track": track},
              open(os.path.join(HERE, prefix + "track.json"), "w"))
    picture = cv2.cvtColor(background, cv2.COLOR_GRAY2BGR)
    for t, x, y, a in track:
        if x is not None:
            q = H @ [x, y, 1]
            cv2.circle(picture, tuple(int(c) for c in q[:2] / q[2] * SCALE), 1, (0, 0, 255), -1)
    cv2.imwrite(os.path.join(HERE, prefix + "track.png"), picture)
    print(len(track), "frames,", sum(x is not None for _, x, _, _ in track), "tracked")


if __name__ == "__main__":
    main()
