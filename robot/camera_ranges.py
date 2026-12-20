#!/usr/bin/env python3
"""
The claw camera as a range finder, as the brain would get it (forage2d's camera walls, issue #48), against the truth:
reads the films of a ranges session (robot/session.py --ranges, copied into robot/captures/) and prints, per film, its
WALL_RAYS rays (left first) as robot/eyes_video.py measures them: where the floor ends in each ray's column.

    python robot/camera_ranges.py robot/captures/<session> [h=0.39] [pitch=16.9] [video=1] [detector=seg] [every=4]
        [tilt=0]

For a still film (treading in place) each ray's median over the frames, its spread (half the range between the 25th
and the 75th percentiles, in % of the median), the share of frames in which it saw no floor (only "this near or
nearer") and in which it saw floor up to WALL_REACH (nothing). For wall-D and wall-D-at-A, also the truth: the wall
D m straight across from the sonar's front (A° turned left from facing it), so the ray at angle a from the lens is
(D + SONAR_X - CAMERA_X cos A) / cos(A + a) long, nothing beyond WALL_REACH; and the error in % of it. The folder's
truth.json ({film: [D, A]}) gives the truth of films otherwise named, or puts a name's right. Walking (ahead in the
film's meta) the middle ray against the sonar by the sonar's distance, while the wall ahead is flat; still, the same
over the whole film (the truth if the sonar meets what the middle ray does: a box or a wall square ahead; along the ray
a wall turned by A is up to 1 / cos A - 1 farther). Last, the bench: the mean |error| of the rays of the films with a
truth (but those nearer than the frame's nearest floor), each ray's median against its truth, reading nothing where a
wall is counting 100 %, a wall where none is its shortfall in % of WALL_REACH.

detector=seg: the floor by SegFormer with the colour model's near the claws (robot/floor_seg.py; export its model
first). every=N: every Nth frame only. tilt=0: the pitch fixed, not following the body's. video=1 writes each film's
eyes video beside it (eyes_video.py).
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


def truth(name, given=None):
    """The rays' true lengths (m; inf: nothing within WALL_REACH) for a film of a flat wall (named wall-D[-at-A], or
    given [D, A]), else None."""
    m = WALL.match(name)
    if given is None and not m:
        return None
    d, turned = given if given is not None else (float(m[1]), float(m[2] or 0))
    turned = math.radians(turned)
    across = d + SONAR_X - CAMERA_X * math.cos(turned)
    out = []
    for a in np.linspace(-FIELD, FIELD, WALL_RAYS):
        c = math.cos(turned + a)
        length = across / c if c > 0 else math.inf
        out.append(length if length < WALL_REACH else math.inf)
    return np.array(out)


def measure(path, h, pitch, detector="colour", every=1, tilt=True, seg=None):
    """Per frame (every Nth): its time, the rays (eyes_video.rays: angle, column, row, length, bound, nothing) and the
    sonar. The floor's colour model is the whole film's."""
    data = np.load(path, allow_pickle=True)
    meta = json.loads(str(data["meta"]))
    times, frames = data["times"], data["frames"]
    log, start = meta["log"], meta["start"] or times[0]
    sonar_t = np.array([start + row[0] for row in log if row[4] is not None])
    sonar_v = np.array([row[4] if row[4] < 60 else np.nan for row in log if row[4] is not None])
    pitch_t, pitch_v = eyes_video.body_pitch(log, start) if log and tilt else (np.array([]), np.array([]))
    if detector == "seg":
        import floor_seg

        model = floor_seg.Learned(frames, seg, h=h)
    else:
        model = eyes_video.floor_model(frames)
    out = []
    for t, jpeg in list(zip(times, frames))[::every]:
        frame = eyes_video.cv2.imdecode(jpeg, eyes_video.cv2.IMREAD_COLOR)
        p = math.radians(pitch) + (float(np.interp(t, pitch_t, pitch_v)) if len(pitch_t) else 0.0)
        k = np.searchsorted(sonar_t, t) - 1
        out.append((t, eyes_video.rays(frame, h, p, model), sonar_v[k] if k >= 0 else np.nan))
    return meta, out


def cell(x):
    return "none" if not np.isfinite(x) else f"{x:.2f}"


def bench(true, lengths):
    """Each ray's |error| (%) as the bench counts it: its median over the frames against its truth; reading nothing
    where a wall is 100, a wall where none is its shortfall in % of WALL_REACH."""
    out = []
    for t, median in zip(true, np.median(lengths, 0)):
        if np.isfinite(t):
            out.append(abs(100 * (median / t - 1)) if median < WALL_REACH else 100.0)
        else:
            out.append(0.0 if median >= 0.99 * WALL_REACH else 100 * (1 - median / WALL_REACH))
    return np.array(out)


def still(name, found, true):
    lengths = np.array([[r[3] for r in rays] for _, rays, _ in found])
    bound = np.array([[r[4] for r in rays] for _, rays, _ in found])
    nothing = np.array([[r[5] for r in rays] for _, rays, _ in found])
    sonar = np.array([s for _, _, s in found], float)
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
    rows = ahead(found)
    if len(rows):
        print(f"the middle ray against the sonar (+ SONAR_X - CAMERA_X), {np.median(rows[:, 0]):.2f} m:\n{AHEAD}\n"
              f"{against(rows)}")
    return lengths


AHEAD = f"{'frames':>6} {'median error':>12} {'90 % within':>11} {'within 20':>9} {'none':>5} {'near':>5}"


def ahead(found):
    """The middle ray against the sonar (+ SONAR_X - CAMERA_X), in the frames with a sonar: per frame the truth, the
    ray's length, bound and nothing."""
    middle = WALL_RAYS // 2
    return np.array([(s + SONAR_X - CAMERA_X, rays[middle][3], rays[middle][4], rays[middle][5])
                     for _, rays, s in found if np.isfinite(s)], float).reshape(-1, 4)


def against(rows):
    """A row under AHEAD: the median and the 90th percentile of the middle ray's error (%), and the share of the frames
    within 20 %, as the brain's map takes the ray: reading nothing reads WALL_REACH (free up to there), seeing no floor
    the nearest floor's distance, and the truth beyond WALL_REACH is WALL_REACH. Then the share of the frames reading
    nothing and seeing no floor."""
    e = 100 * (rows[:, 1] / np.minimum(rows[:, 0], WALL_REACH) - 1)
    return (f"{len(rows):6d} {np.median(e):+11.0f}% {np.percentile(abs(e), 90):10.0f}% "
            f"{100 * (abs(e) <= 20).mean():8.0f}% {100 * rows[:, 3].mean():4.0f}% {100 * rows[:, 2].mean():4.0f}%")


def walking(name, found, true=None):
    """The middle ray against the sonar (a flat wall ahead), by the sonar's distance."""
    rows = ahead(found)
    print(f"\n{name}: {len(found)} frames; the middle ray against the sonar (+ SONAR_X - CAMERA_X)")
    if not len(rows):
        print("  no frame with the sonar")
        return
    print(f"{'sonar':>9} {AHEAD}")
    for lo, hi in ((0.4, 0.75), (0.75, 1.0), (1.0, 1.5), (1.5, 2.0), (2.0, 3.0)):
        pick = (rows[:, 0] >= lo) & (rows[:, 0] < hi)
        if pick.any():
            print(f"{lo:.2f}-{hi:.2f} {against(rows[pick])}")


def main(folder, h=0.39, pitch=16.9, video=False, detector="colour", every=1, tilt=True):
    given = Path(folder) / "truth.json"
    given = json.loads(given.read_text()) if given.exists() else {}
    seg = None
    if detector == "seg":
        import floor_seg

        seg = floor_seg.FloorSeg()
    nearest = eyes_video.floor_distance(eyes_video.CLAWS[0], h, math.radians(pitch))
    errors = {}
    for path in sorted(Path(folder).glob("*.npz"), key=lambda p: p.stat().st_mtime):
        meta, found = measure(path, h, pitch, detector, every, tilt, seg)
        if not found:
            print(f"\n{path.stem}: no frames")
            continue
        true = truth(path.stem, given.get(path.stem))
        lengths = (walking if meta.get("ahead") else still)(path.stem, found, true)
        if lengths is not None and true is not None and true.min() > nearest:
            errors[path.stem] = bench(true, lengths)
        if video:
            eyes_video.main(str(path), str(path.with_suffix(".mp4")), h, pitch, tilt, detector)
    if errors:
        print(f"\nthe bench ({detector}, every {every}, tilt {int(tilt)}): the films' mean |error| of the rays")
        for name, e in errors.items():
            print(f"{name:>14} {e.mean():5.1f}%  " + " ".join(f"{x:3.0f}" for x in e[::-1]))
        print(f"{'all':>14} {np.mean(list(errors.values())):5.1f}%")
    notes = Path(folder) / "notes.txt"
    if notes.exists():
        print("\nnotes:\n" + notes.read_text())


if __name__ == "__main__":
    given = {a.split("=", 1)[0]: a.split("=", 1)[1] for a in sys.argv[2:] if "=" in a}
    main(sys.argv[1], float(given.get("h", 0.39)), float(given.get("pitch", 16.9)), given.get("video", "0") == "1",
         given.get("detector", "colour"), int(given.get("every", 1)), given.get("tilt", "1") == "1")
