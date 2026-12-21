#!/usr/bin/env python3
"""
How far and how slantwise the claw camera reads a tag, against forage2d's REACH and SLANT (assumed so far: wiki
experiment 173): reads the films of a tags session (robot/session.py --tags, copied into robot/captures/) with
tag_camera's detector, as robot/body_server.py reads the camera (scale 1), and with the frame enlarged first (scale 2).

    python robot/tag_reach.py robot/captures/<session> [size=0.16] [every=1]

Per still film (treading in place): the share of frames reading the tag at scale 1 and 2, and the median distance (m),
angle off the tag's face (the slant, degrees; tag_camera.posed), bearing (degrees, left positive) and width (pixels at
scale 1) read at scale 1 (at 2 if scale 1 never reads it). For tag-D-at-A[-...], also the truth: the sonar's front D m
from the tag and A° off its face, the robot facing it, so the camera D + SONAR_X - CAMERA_X m from it; and whether the
world reads it there (nearer than REACH and less slanted than SLANT, then at 1 - MISS of its looks). The folder's
truth.json ({film: [D, A]}) gives the truth of films otherwise named, or puts a name's right. A walking film (ahead in
its meta) gives the same each second, with the sonar's median (the tag's wall, if it walks at it squarely). Last, the
films named tag-D-at-A exactly as a table of the share read at scale 1 by D and A, and per A the farthest D reading the
tag in at least 1 - MISS of the frames. size: the tag's black square (m).
"""
import json
import math
import re
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import tag_camera  # noqa: E402
from spider.forage2d import CAMERA_X, MISS, REACH, SLANT  # noqa: E402
from spider.world2d import SONAR_X  # noqa: E402

TAG = re.compile(r"^tag-([\d.]+)-at-(\d+)(-.+)?$")


def truth(name, given=None):
    """The camera's distance from the tag (m) and the angle off the tag's face (degrees) of a film named
    tag-D-at-A[-...] (or given [D, A]), else None."""
    m = TAG.match(name)
    if given is None and not m:
        return None
    d, a = given if given is not None else (float(m[1]), float(m[2]))
    return d + SONAR_X - CAMERA_X, float(a)


def read(grey, detect, scale=1, size=tag_camera.SIZE):
    """The biggest tag a grey frame shows: (distance m, slant degrees, bearing degrees, width px at scale 1), or
    None."""
    if scale != 1:
        grey = cv2.resize(grey, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    found = detect(grey)
    if not found:
        return None
    corners = max((c for _, c in found), key=lambda c: cv2.contourArea(c.astype(np.float32)))
    bearing, distance, normal = tag_camera.posed(corners, grey.shape[1], size=size)
    slant = abs((normal - bearing) % (2 * math.pi) - math.pi)  # the tag's face against its line to the camera
    return distance, math.degrees(slant), math.degrees(bearing), np.ptp(corners[:, 0]) / scale


def film(path, detect, size, every=1):
    """The film's meta, per frame (every Nth) its time from the start and both scales' reads, and the sonar's
    [(time, m)]."""
    data = np.load(path, allow_pickle=True)
    meta = json.loads(str(data["meta"]))
    times, frames = data["times"][::every], data["frames"][::every]
    start = meta.get("start") or (times[0] if len(times) else 0.0)
    sonar = [(row[0], row[4]) for row in meta.get("log", []) if row[4] is not None and row[4] < 60]
    rows = []
    for t, jpeg in zip(times, frames):
        grey = cv2.imdecode(np.asarray(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
        rows.append((t - start, read(grey, detect, 1, size), read(grey, detect, 2, size)))
    return meta, rows, sonar


def summary(rows):
    """The frames, the shares read at scale 1 and 2, and the medians read (distance, slant, bearing, width)."""
    if not rows:
        return 0, math.nan, math.nan, None
    one, two = [r[1] for r in rows if r[1] is not None], [r[2] for r in rows if r[2] is not None]
    reads = one or two
    medians = np.median(np.array(reads), axis=0) if reads else None
    return len(rows), len(one) / len(rows), len(two) / len(rows), medians


def line(n, s1, s2, medians):
    read = "  ".join(f"{v:{w}.{p}f}" for v, w, p in zip(medians, (5, 4, 4, 4), (2, 0, 0, 0))) if medians is not None \
        else f"{'-':>5}  {'-':>4}  {'-':>4}  {'-':>4}"
    return f"{n:4d}  {s1:4.2f}  {s2:4.2f}  {read}"


def main(folder, size=tag_camera.SIZE, every=1):
    given = Path(folder) / "truth.json"
    given = json.loads(given.read_text()) if given.exists() else {}
    name, detect = tag_camera.detector()
    print(f"detector {name} (OpenCV {cv2.__version__}), the tag {size * 100:.0f} cm, every {every} frame(s); the world "
          f"reads it nearer than {REACH:g} m and less than {math.degrees(SLANT):.0f}° off its face, at "
          f"{1 - MISS:.0%} of its looks")
    print(f"\n{'film':>18}  {'n':>4}  {'s1':>4}  {'s2':>4}  {'m':>5}  {'off':>4}  {'bear':>4}  {'px':>4}  "
          f"{'true m':>6}  {'off':>4}  world")
    table = {}
    for path in sorted(Path(folder).glob("*.npz"), key=lambda p: p.stat().st_mtime):
        meta, rows, sonar = film(path, detect, size, every)
        true = truth(path.stem, given.get(path.stem))
        if not meta.get("ahead"):
            n, s1, s2, medians = summary(rows)
            tail = ""
            if true is not None:
                world = "reads" if true[0] < REACH and true[1] < math.degrees(SLANT) else "-"
                tail = f"  {true[0]:6.2f}  {true[1]:4.0f}  {world}"
                if TAG.match(path.stem) and not TAG.match(path.stem)[3] and path.stem not in given:
                    m = TAG.match(path.stem)
                    table[float(m[2]), float(m[1])] = (s1, s2)
            print(f"{path.stem:>18}  {line(n, s1, s2, medians)}{tail}")
            continue
        print(f"{path.stem:>18}  walking: each second, the sonar's median (m) last")
        for second in range(int(math.ceil(max((r[0] for r in rows), default=0.0)))):
            part = [r for r in rows if second <= r[0] < second + 1]
            near = [v for t, v in sonar if second <= t < second + 1]
            if part:
                ahead = f"  {np.median(near):6.2f}" if near else ""
                print(f"{f'{second}-{second + 1} s':>18}  {line(*summary(part))}{ahead}")
    if table:
        angles, distances = sorted({a for a, _ in table}), sorted({d for _, d in table})
        print(f"\nthe share of the frames reading the tag at scale 1 (scale 2) by the sonar's front's distance (m) and "
              f"the angle off its face (°)")
        print("     " + "".join(f"{d:>13g}" for d in distances))
        for a in angles:
            cells = [f"{table[a, d][0]:.2f} ({table[a, d][1]:.2f})" if (a, d) in table else "-" for d in distances]
            print(f"{a:4.0f}°" + "".join(f"{c:>13}" for c in cells))
        farthest = {a: [d for d in distances if table.get((a, d), (0,))[0] >= 1 - MISS] for a in angles}
        print(f"the farthest reading it in at least {1 - MISS:.0%} of the frames at scale 1: " + ", ".join(
            f"{a:.0f}° " + (f"{max(farthest[a]):g} m" if farthest[a] else "none") for a in angles))
    notes = Path(folder) / "notes.txt"
    if notes.exists():
        print("\nnotes:\n" + notes.read_text())


if __name__ == "__main__":
    given = {a.split("=", 1)[0]: a.split("=", 1)[1] for a in sys.argv[2:] if "=" in a}
    main(sys.argv[1], float(given.get("size", tag_camera.SIZE)), int(given.get("every", 1)))
