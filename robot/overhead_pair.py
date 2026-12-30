#!/usr/bin/env python3
"""
The robot's true path from the overhead camera's film by the two AprilTags (tag36h11) on its back: id 2 on the body, id 1
on the arm, ahead of it. Only tag 2 tells the body, as the arm moves (folded while the robot lies, raised as it walks);
its place and angle on the body come from the first CALIBRATE seconds, while the robot lies with the arm folded: there
the tags' midpoint is the body's centre and the line from 2 to 1 its heading (the gyro and the disc's bearing agree with
them, exp262).

    python robot/overhead_pair.py FILM.mov START OUT.csv [every=2] [disc=0.25] [calibrate=3] [tag2=X,Y,TURN]

The first frame must show the whole green disc. The script prints the calibration as tag2=X,Y,TURN (metres and
degrees on the body). If the arm starts in a different position (body_server now rests it with tag 1 hidden),
take tag2 from a film that started with the arm folded.

START is the film's first frame in Unix seconds (overhead_rec's "start" line). OUT: t (Unix s), found (0 or 1: tag 2
seen), x, y (m, x right and y up in the picture), heading (degrees, counter-clockwise from the picture's right,
unwrapped); its first line a comment with the disc's centre (m) and the metres a pixel.
"""
import math
import sys

import cv2
import numpy as np


def disc_of(frame, diameter):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    # Glare washed out the disc in exp262 walk 7. The old mask scaled the room by a three-pixel speck.
    mask = cv2.inRange(hsv, (30, 32, 40), (90, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    height, width = mask.shape
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        (x, y), radius = cv2.minEnclosingCircle(contour)
        if radius < 0.01 * min(height, width) or cv2.contourArea(contour) < 0.75 * math.pi * radius ** 2:
            continue
        if radius <= min(x, y, width - 1 - x, height - 1 - y):
            return np.array([x, y]), diameter / (2 * radius)
    raise ValueError("no whole green disc for scale in the first frame")


def main():
    film, start, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
    given = dict(a.split("=") for a in sys.argv[4:])
    every, diameter = int(given.get("every", 2)), float(given.get("disc", 0.25))
    calibrate = float(given.get("calibrate", 3))
    tag2 = [float(v) for v in given["tag2"].split(",")] if "tag2" in given else None
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11), params)
    cap = cv2.VideoCapture(film)
    seen, k, disc, scale = [], -1, None, None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        k += 1
        if disc is None:
            disc, scale = disc_of(frame, diameter)
        if k % every:
            continue
        t = start + cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        corners, ids, _ = detector.detectMarkers(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        tags = {}
        for c, i in zip(corners, [] if ids is None else ids.ravel()):
            if i in (1, 2):
                c = c[0] * [1, -1]  # y up
                tags[int(i)] = (c.mean(0), math.atan2(*(c[1] - c[0])[::-1]))  # its centre and its top edge's angle
        seen.append((t, tags))
    # Tag 2's place and angle on the body, from the frames with both in the first seconds (the arm folded).
    if tag2 is None:
        first = [tags for t, tags in seen if t < seen[0][0] + calibrate and len(tags) == 2]
        if not first:
            raise SystemExit(f"no frame sees both tags in the first {calibrate} s: give tag2=X,Y,TURN")
        offsets, turns = [], []
        for tags in first:
            (p1, _), (p2, h2) = tags[1], tags[2]
            line = math.atan2(*(p1 - p2)[::-1])
            c, s = math.cos(-h2), math.sin(-h2)
            d = (p1 + p2) / 2 - p2
            offsets.append([c * d[0] - s * d[1], s * d[0] + c * d[1]])
            turns.append(math.remainder(line - h2, math.tau))
        o, turn = np.median(offsets, 0), float(np.median(turns))
        print(f"tag2={o[0] * scale:.4f},{o[1] * scale:.4f},{math.degrees(turn):.2f}")
    else:
        o, turn = np.array(tag2[:2]) / scale, math.radians(tag2[2])
    rows, last = [], None
    for t, tags in seen:
        if 2 not in tags:
            rows.append(f"{t:.3f},0,nan,nan,nan")
            continue
        p2, h2 = tags[2]
        c, s = math.cos(h2), math.sin(h2)
        mid = (p2 + [c * o[0] - s * o[1], s * o[0] + c * o[1]]) * scale
        heading = math.degrees(h2 + turn)
        if last is not None:
            heading = last + (heading - last + 180) % 360 - 180
        last = heading
        rows.append(f"{t:.3f},1,{mid[0]:.4f},{mid[1]:.4f},{heading:.2f}")
    with open(out, "w") as f:
        d = disc * [1, -1] * scale
        f.write(f"# disc {d[0]:.4f} {d[1]:.4f} m_per_px {scale:.6f}\nt,found,x,y,heading\n" + "\n".join(rows) + "\n")
    found = sum(1 for r in rows if not r.split(",")[1] == "0")
    print(f"{len(rows)} frames, the body in {100 * found / max(len(rows), 1):.1f}%, {scale * 1000:.2f} mm a pixel")


if __name__ == "__main__":
    main()
