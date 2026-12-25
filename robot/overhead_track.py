#!/usr/bin/env python3
"""
The robot's true path from the overhead camera's film (robot/overhead_rec.swift): the AprilTag (tag36h11) on its back
found in every frame, its centre (pixels) and heading (degrees, counter-clockwise as seen from above, unwrapped). A tag
tilted on the body is fine: seen from above, its outline turns with the body, so the heading is off by a constant only.

    python robot/overhead_track.py FILM.mov START OUT.csv [id=1] [every=1]

START is the film's first frame in Unix seconds (overhead_rec's "start" line). OUT has one row per frame looked at:
t (Unix s), found (0/1), x, y (pixels), heading (degrees). Each frame is searched near where the tag was last, the whole
frame when it was lost.
"""
import math
import sys

import cv2
import numpy as np

NEAR = 250


def main():
    film, start, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
    given = dict(a.split("=") for a in sys.argv[4:])
    want, every = int(given.get("id", 1)), int(given.get("every", 1))
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11), params)
    cap = cv2.VideoCapture(film)
    rows, last, turned, k = [], None, None, -1
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        k += 1
        if k % every:
            continue
        t = start + cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        x0 = y0 = 0
        if last is not None:
            x0, y0 = max(0, int(last[0]) - NEAR), max(0, int(last[1]) - NEAR)
            grey = grey[y0:int(last[1]) + NEAR, x0:int(last[0]) + NEAR]
        corners, ids, _ = detector.detectMarkers(grey)
        hit = None if ids is None else next((c[0] for c, i in zip(corners, ids.ravel()) if i == want), None)
        if hit is None:
            rows.append((t, 0, math.nan, math.nan, math.nan))
            last = None
            continue
        hit = hit + (x0, y0)
        centre = hit.mean(axis=0)
        # The top edge's direction; the image's y points down, so its angle is negated to turn counter-clockwise.
        edge = hit[1] - hit[0]
        angle = -math.degrees(math.atan2(edge[1], edge[0]))
        if turned is not None:
            angle = turned + (angle - turned + 180) % 360 - 180
        turned, last = angle, centre
        rows.append((t, 1, centre[0], centre[1], angle))
    rows = np.array(rows)
    np.savetxt(out, rows, delimiter=",", header="t,found,x,y,heading", comments="", fmt=["%.3f", "%d", "%.1f", "%.1f",
                                                                                          "%.2f"])
    found = rows[:, 1].mean() if len(rows) else 0
    print(f"{len(rows)} frames, the tag in {found:.1%}")


if __name__ == "__main__":
    main()
