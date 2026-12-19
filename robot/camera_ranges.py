#!/usr/bin/env python3
"""
The claw camera as a range finder, as the brain would get it (forage2d's camera walls, issue #48), against the truth:
reads the films of a ranges session (robot/session.py --ranges, copied into robot/captures/) and prints, per film, its
WALL_RAYS rays (left first) as robot/eyes_video.py measures them: where the floor ends in each ray's column.

    python robot/camera_ranges.py robot/captures/<session> [h=0.39] [pitch=16.9] [video=1]

For a still film (treading in place) each ray's median over the frames, its spread (half the range between the 25th
and the 75th percentiles, in % of the median), the share of frames in which it saw no floor (only "this near or
nearer") and in which it saw floor up to WALL_REACH (nothing). For wall-D and wall-1-at-A, also the truth: the wall
D m straight across from the sonar's front (A° turned left from facing it), so the ray at angle a from the lens is
(D + SONAR_X - CAMERA_X cos A) / cos(A + a) long, nothing beyond WALL_REACH; and the error in % of it. Walking (ahead in
the film's meta) the middle ray against the sonar by the sonar's distance, while the wall ahead is flat. video=1
writes each film's eyes video beside it (eyes_video.py).
"""
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import eyes_video  # noqa: E402
from spider.forage2d import CAMERA_X, FIELD, WALL_RAYS, WALL_REACH  # noqa: E402
from spider.world2d import SONAR_X  # noqa: E402

WALL = re.compile(r"^wall-([\d.]+)(?:-at-(\d+))?$")


def truth(name):
    """The rays' true lengths (m; inf: nothing within WALL_REACH) for a film of a flat wall, else None."""
    m = WALL.match(name)
    if not m:
        return None
    d, turned = float(m[1]), math.radians(float(m[2] or 0))
    across = d + SONAR_X - CAMERA_X * math.cos(turned)
    out = []
    for a in np.linspace(-FIELD, FIELD, WALL_RAYS):
        c = math.cos(turned + a)
        length = across / c if c > 0 else math.inf
        out.append(length if length < WALL_REACH else math.inf)
    return np.array(out)


def measure(path, h, pitch):
    """Per frame: its time, the rays (eyes_video.rays: angle, column, row, length, bound, nothing) and the sonar."""
    data = np.load(path, allow_pickle=True)
    meta = json.loads(str(data["meta"]))
    times, frames = data["times"], data["frames"]
    log, start = meta["log"], meta["start"] or times[0]
    sonar_t = np.array([start + row[0] for row in log if row[4] is not None])
    sonar_v = np.array([row[4] if row[4] < 60 else np.nan for row in log if row[4] is not None])
    pitch_t, pitch_v = eyes_video.body_pitch(log, start) if log else (np.array([]), np.array([]))
    model = eyes_video.floor_model(frames)
    out = []
    for t, jpeg in zip(times, frames):
        frame = eyes_video.cv2.imdecode(jpeg, eyes_video.cv2.IMREAD_COLOR)
        p = math.radians(pitch) + (float(np.interp(t, pitch_t, pitch_v)) if len(pitch_t) else 0.0)
        k = np.searchsorted(sonar_t, t) - 1
        out.append((t, eyes_video.rays(frame, h, p, model), sonar_v[k] if k >= 0 else np.nan))
    return meta, out


def cell(x):
    return "none" if not np.isfinite(x) else f"{x:.2f}"


def still(name, found):
    lengths = np.array([[r[3] for r in rays] for _, rays, _ in found])
    bound = np.array([[r[4] for r in rays] for _, rays, _ in found])
    nothing = np.array([[r[5] for r in rays] for _, rays, _ in found])
    sonar = np.array([s for _, _, s in found], float)
    true = truth(name)
    angles = np.degrees(np.linspace(-FIELD, FIELD, WALL_RAYS))[::-1]
    print(f"\n{name}: {len(found)} frames, the sonar {np.nanmedian(sonar):.2f} m" if np.isfinite(sonar).any() else
          f"\n{name}: {len(found)} frames, no sonar")
    print(f"{'ray':>6} {'true':>5} {'median':>6} {'error':>6} {'spread':>6} {'near':>5} {'none':>5}")
    for k in range(WALL_RAYS)[::-1]:
        median = np.median(lengths[:, k])
        q1, q3 = np.percentile(lengths[:, k], [25, 75])
        seen = not nothing[:, k].mean() > 0.5
        t = true[k] if true is not None else np.nan
        error = f"{100 * (median / t - 1):+5.0f}%" if np.isfinite(t) and seen else (
            "  ok" if true is not None and not np.isfinite(t) and not seen else "     -" if true is None else " wrong")
        print(f"{angles[WALL_RAYS - 1 - k]:+5.1f}° {cell(t) if true is not None else '':>5} "
              f"{cell(median) if seen else 'none':>6} {error:>6} {100 * (q3 - q1) / 2 / median:5.1f}% "
              f"{100 * bound[:, k].mean():4.0f}% {100 * nothing[:, k].mean():4.0f}%")


def walking(name, found):
    """The middle ray against the sonar (a flat wall ahead), by the sonar's distance."""
    middle = WALL_RAYS // 2
    pairs = np.array([(s, rays[middle][3]) for _, rays, s in found
                      if np.isfinite(s) and not rays[middle][4] and not rays[middle][5]])
    print(f"\n{name}: {len(found)} frames; the middle ray against the sonar (+ SONAR_X - CAMERA_X)")
    if not len(pairs):
        print("  no frame with both")
        return
    lens = pairs[:, 0] + SONAR_X - CAMERA_X
    print(f"{'sonar':>9} {'frames':>6} {'median error':>12} {'90 % within':>11}")
    for lo, hi in ((0.4, 0.75), (0.75, 1.0), (1.0, 1.5), (1.5, 2.0), (2.0, 3.0)):
        pick = (lens >= lo) & (lens < hi)
        if pick.any():
            e = 100 * (pairs[pick, 1] / lens[pick] - 1)
            print(f"{lo:.2f}-{hi:.2f} {pick.sum():6d} {np.median(e):+11.0f}% {np.percentile(abs(e), 90):10.0f}%")


def main(folder, h=0.39, pitch=16.9, video=False):
    for path in sorted(Path(folder).glob("*.npz"), key=lambda p: p.stat().st_mtime):
        meta, found = measure(path, h, pitch)
        if not found:
            print(f"\n{path.stem}: no frames")
            continue
        (walking if meta.get("ahead") else still)(path.stem, found)
        if video:
            eyes_video.main(str(path), str(path.with_suffix(".mp4")), h, pitch)
    notes = Path(folder) / "notes.txt"
    if notes.exists():
        print("\nnotes:\n" + notes.read_text())


if __name__ == "__main__":
    given = {a.split("=", 1)[0]: a.split("=", 1)[1] for a in sys.argv[2:] if "=" in a}
    main(sys.argv[1], float(given.get("h", 0.39)), float(given.get("pitch", 16.9)), given.get("video", "0") == "1")
