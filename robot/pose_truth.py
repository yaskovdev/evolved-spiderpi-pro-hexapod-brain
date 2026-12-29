#!/usr/bin/env python3
"""
What live_brain.py believed against the overhead camera's truth (robot/overhead_pair.py's track): the position the
brain's mat filter believed (or the dead-reckoned one) and its spread against the true one, in the frame of the robot's
start (x forward, y left), and the gait's true speeds against the model's (live_brain.FORWARD, the gyro's turn), from
the decisions the track covers at both ends.

    python robot/pose_truth.py WALK.jsonl TRACK.csv [--every 10]

Prints the position's error over time, the share of decisions with the true position inside the claimed 95 % circle
(2.45 spreads), the mats mapped against the disc's true place, and the forward, sideways and turning speeds: commanded
(the model's) against true, as medians over the seconds walked straight, sideways or turning in place.
"""
import argparse
import csv
import json
import math
import os
import sys
from collections import namedtuple

import numpy as np

FORWARD, BACK, SIDE = 0.150, 0.128, 0.070  # live_brain's
CAMERA_X = 0.1  # spider.forage2d's


def fit_camera(shots):
    """The mat detector's camera height and pitch that read the true distances best, over the frames that saw a mat."""
    sys.path.insert(0, os.path.dirname(__file__))
    import cv2
    import mat_detector
    frames = [(cv2.imread(f), b, d) for f, b, d in shots if os.path.exists(f)]

    def errors(h, pitch):
        e = []
        for frame, b, d in frames:
            found = mat_detector.detect(frame, h, pitch)
            if found is not None and abs(math.remainder(found[0] - b, math.tau)) < 0.35:
                e.append((math.log(found[1] / d), math.remainder(found[0] - b, math.tau)))
        return np.array(e).reshape(-1, 2)
    e = errors(0.39, 16.9)
    print(f"the detector as set (h 0.39 m, pitch 16.9°): {len(e)} of {len(frames)} frames, distance off "
          f"{100 * (math.exp(np.median(e[:, 0])) - 1):+.0f} % (sd {100 * np.std(e[:, 0]):.0f} %)" if len(e) else
          "the detector as set finds no mat")
    best = None
    for pitch in np.arange(14.0, 26.01, 0.5):
        for h in (0.39,):
            e = errors(h, pitch)
            if len(e) >= max(3, len(frames) // 3):
                cost = float(np.median(abs(e[:, 0])))
                if best is None or cost < best[0]:
                    best = (cost, h, pitch, e)
    if best:
        _, h, pitch, e = best
        print(f"best fit: h {h} m, pitch {pitch}°: {len(e)} frames, distance off "
              f"{100 * (math.exp(np.median(e[:, 0])) - 1):+.0f} % (sd {100 * np.std(e[:, 0]):.0f} %), bearing off "
              f"{math.degrees(np.median(e[:, 1])):+.1f}° (sd {math.degrees(np.std(e[:, 1])):.1f}°)")


def replay(log, frames, used, config, truth, verbose=False):
    """The mat filter run again over the walk: the odometry rescaled from the speeds it was walked with (used: times
    FORWARD's of 2026-12-12) to config's, the mats found again in the saved frames with config's camera, and no lying
    taken for a mat's evidence (live_brain's charge is counted from the believed place). truth(t): the true position
    from the start or None. Prints the believed position's errors against the truth and the share inside its 95 %
    circle."""
    sys.path.insert(0, os.path.dirname(__file__))
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    import cv2
    import mat_detector
    from spider import mat_slam
    speed, pitch, bearing, distance, scale_sd, q_walk, q_turn = list(config) + [mat_slam.Q_WALK,
                                                                            math.degrees(mat_slam.Q_TURN ** 0.5)][len(config) - 5:]
    mat_slam.BEARING, mat_slam.DISTANCE, mat_slam.SCALE_SD = math.radians(bearing), distance, scale_sd
    mat_slam.Q_WALK, mat_slam.Q_TURN = q_walk, math.radians(q_turn) ** 2
    slam = mat_slam.MatSlam(1, 4)

    class Memory:
        known = np.zeros((1, 4), bool)
        food = np.zeros((1, 4, 3))
    pos, last, errors, inside = np.zeros(2), np.zeros(2), [], 0
    for x in log:
        step = np.array(x["pos"]) - last
        last = np.array(x["pos"])
        pos = pos + step * speed / used
        o = dict(pos=pos[None].copy(), heading=np.array([x["heading"]]), which=np.array([-1]),
                 bearing=np.zeros(1), distance=np.zeros(1), docked=np.array([False]))
        if x.get("frame") and not (x["lying"] or x.get("getting_up") or x["lie"]):
            found = mat_detector.detect(cv2.imread(os.path.join(frames, x["frame"])), 0.39, pitch)
            if found is not None:
                o.update(which=np.array([0]), bearing=np.array([found[0]]), distance=np.array([found[1]]))
        out = slam(o, Memory)
        true = truth(x["time"])
        if true is not None:
            e = float(np.linalg.norm(out["pos"][0] - true))
            errors.append(e)
            inside += e < 2.45 * slam.spread()[0]
            if verbose and len(errors) % 6 == 1:
                print(f"  {x['time']:6.1f} s believed {out['pos'][0].round(2)} true {true.round(2)} error {e:.2f} spread "
                      f"{slam.spread()[0]:.3f} scale {slam.mean[0, 3]:+.2f}"
                      + (f" mat {slam.mark(0, 0).round(2)}" if slam.known[0, 0] else "") + (" SEEN" if o["which"][0] >= 0 else ""))
    e = np.array(errors)
    mark = slam.mark(0, 0) if slam.known[0, 0] else None
    print(f"replay {config}: error median {np.median(e):.2f} m, p90 {np.percentile(e, 90):.2f}, inside the 95 % circle "
          f"{inside}/{len(e)}, the scale learnt {slam.mean[0, 3]:+.2f}, the mat at "
          f"{None if mark is None else mark.round(2)}, refused {slam.refused[0]}")


def in_view(v, heading, h=0.39, pitch=19.0):
    """Where the disc's centre v (m from the eye, in the start's frame) lies for the mat detector at the true heading:
    "view" where it looks (in the frame, not under the claws, mat_detector.CLOSEST to its FAR ahead), "near" in its
    blind zone ahead (within the frame's width, nearer than CLOSEST: under the claws, or below the frame), else "out"."""
    sys.path.insert(0, os.path.dirname(__file__))
    import mat_detector as m
    x = math.cos(heading) * v[0] + math.sin(heading) * v[1]
    y = -math.sin(heading) * v[0] + math.cos(heading) * v[1]
    if x <= 0.05:
        return "out"
    u, w = m.ground_to_image(x, y, h, math.radians(pitch))
    if not 0 <= u < 640:
        return "out"
    claws = w >= m.CLAWS[0] and m.CLAWS[1] <= u < m.CLAWS[2]
    if x < m.CLOSEST or w >= 480 or claws:
        return "near"
    return "view" if x <= m.FAR else "out"


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("walk")
    parser.add_argument("track")
    parser.add_argument("--every", type=int, default=10)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--replay", type=float, metavar="USED",
                        help="run the mat filter again (needs --frames): USED the speed the walk was walked with, times "
                             "FORWARD's of 2026-12-12")
    parser.add_argument("--config", action="append", default=[],
                        help="the replay's SPEED,PITCH,BEARING,DISTANCE,SCALE_SD[,Q_WALK,Q_TURN] (times 2026-12-12's "
                             "FORWARD, degrees, degrees, a fraction, a fraction, m² a metre, degrees a root metre); "
                             "again for more")
    parser.add_argument("--frames", help="the walk's frames (live_brain's --frames): fit the mat detector's camera to "
                                         "the truth")
    return parser.parse_args()


Alignment = namedtuple("Alignment", "at local disc positions headings lag start yaw")


def align(log, track):
    """Pair decision times with the overhead track and tie its axes to the start. For scoring only."""
    t0 = log[0]["wall"] - log[0]["time"]
    with open(track) as f:
        head = f.readline().split()
        disc = np.array([float(head[2]), float(head[3])])
        rows = [r for r in csv.DictReader(f) if r["found"] != "0"]
    T = np.array([float(r["t"]) - t0 for r in rows])
    P = np.array([[float(r["x"]), float(r["y"])] for r in rows])
    H = np.radians([float(r["heading"]) for r in rows])

    lag = 0.0

    def at(t, tolerance=0.15):
        j = int(np.argmin(abs(T - t - lag)))
        return j if abs(T[j] - t - lag) <= tolerance else None

    # The film's lag behind the Mac's clock: the shift that best fits the gyro's heading to the true one.
    def misfit(shift):
        nonlocal lag
        lag = shift
        d = [(H[j] - x["heading"]) for x in log if (j := at(x["time"], 0.05)) is not None]
        d = np.unwrap(np.array(d))
        return float(np.median(abs(d - np.median(d)))) if len(d) > 10 else math.inf
    shifts = np.arange(-1.0, 2.01, 0.05)
    lag = float(shifts[int(np.argmin([misfit(x) for x in shifts]))])

    moved = next((x["time"] for x in log if x["pos"] != [0.0, 0.0] or abs(x["heading"]) > 0.02), log[-1]["time"])
    still = [j for j in range(len(T)) if T[j] < moved - 0.3]
    if not still:
        raise SystemExit("the track does not see the robot before it moves")
    # The start's heading: the gyro's heading (the brain's, from its start) against the true one over the first
    # seconds (the gyro's own drift and scale grow later), as the tags' line may be read askew while the robot lies.
    d = np.unwrap([H[j] - x["heading"] for x in log if x["time"] < moved + 10 and (j := at(x["time"], 0.05)) is not None])
    p0, h0 = P[still].mean(0), math.remainder(float(np.median(d)), math.tau)
    c, s = math.cos(-h0), math.sin(-h0)

    def local(p):
        d = np.asarray(p) - p0
        return np.array([c * d[..., 0] - s * d[..., 1], s * d[..., 0] + c * d[..., 1]]).T

    return Alignment(at, local, disc, P, H, lag, p0, h0)


def main():
    args = arguments()
    with open(args.walk) as f:
        log = [json.loads(line) for line in f]
    at, local, disc, P, H, lag, p0, h0 = align(log, args.track)
    print(f"the film lags the Mac by {lag:.2f} s")
    print(f"start {p0.round(3)} m, heading {math.degrees(h0):.1f}°; the disc at {local(disc).round(3)} from the start")
    errors, inside = [], 0
    for x in log:
        j = at(x["time"])
        if j is None:
            continue
        believed = np.array(x.get("believed") or x["pos"])
        error = float(np.linalg.norm(believed - local(P[j])))
        spread = x.get("spread") or 0.0
        errors.append((x["time"], believed, local(P[j]), error, spread, x["lying"]))
        inside += error < 2.45 * spread
    for t, b, true, e, sp, lying in errors[::args.every]:
        print(f"{t:6.1f} s believed {b.round(2)} true {true.round(2)} error {e:.2f} spread {sp:.3f}"
              + (" lying" if lying else ""))
    if errors:
        e = np.array([r[3] for r in errors])
        print(f"error median {np.median(e):.2f} m, p90 {np.percentile(e, 90):.2f}, inside the 95 % circle "
              f"{inside}/{len(errors)}")
    print("mats mapped at the end:", {k: v[1] for k, v in log[-1]["map"].items()})

    # Each mat sighting against the truth at the frame's moment (the decision's less the frame's age): the detector's
    # own errors, and the world bearing's error as the brain took it (its heading at the decision, not at the frame).
    eye = CAMERA_X
    rows_, shots, looks = [], [], []
    for x in log:
        if x["lying"] or x.get("getting_up"):
            continue
        shot = x["time"] - (x.get("frame_age") or 0.0)
        j = at(shot)
        if j is None:
            continue
        true_h = H[j] - h0
        e = local(P[j]) + eye * np.array([math.cos(true_h), math.sin(true_h)])
        v = local(disc) - e
        true_b = math.remainder(math.atan2(v[1], v[0]) - true_h, math.tau)
        # The frames the disc lies in, as far as the detector looks (its CLOSEST to 2 m, the camera's ±25°).
        if args.frames and x.get("frame") and 0.6 < np.linalg.norm(v) < 2.0 and abs(true_b) < math.radians(25):
            shots.append((os.path.join(args.frames, x["frame"]), true_b, float(np.linalg.norm(v))))
        if x.get("frame") and (x.get("frame_age") or 0.0) < 0.5 and x.get("mats") is not None:
            looks.append((float(np.linalg.norm(v)), true_b, in_view(v, true_h), bool(x["mats"])))
        for b_, d_, _ in x.get("mats") or ():
            rows_.append((x["time"], math.remainder(b_ - true_b, math.tau), d_ / np.linalg.norm(v) - 1,
                          np.linalg.norm(v), math.remainder(x["heading"] - true_h, math.tau)))
    if rows_:
        r = np.array(rows_)
        if args.verbose:
            for t, eb, ed, dist, eh in r:
                print(f"sighting {t:6.1f} s at {dist:.2f} m: bearing off {math.degrees(eb):+5.1f}°, distance off "
                      f"{100 * ed:+4.0f} %, the brain's heading off {math.degrees(eh):+5.1f}°")
        eh = r[:, 4] - np.median(r[:, 4])
        print(f"mat sightings {len(r)}: bearing error sd {math.degrees(np.std(r[:, 1])):.1f}° (median "
              f"{math.degrees(np.median(r[:, 1])):+.1f}°), distance error sd {100 * np.std(r[:, 2]):.0f} % (median "
              f"{100 * np.median(r[:, 2]):+.0f} %), the brain's heading at them sd {math.degrees(np.std(eh)):.1f}°")

    if looks:
        # The detector's recall against the truth: of the fresh frames the disc lay where it looks, the share it found,
        # by the distance; and how often the disc lay in its blind zone ahead.
        bins = ((0.6, 1.0), (1.0, 1.5), (1.5, 2.0), (2.0, 3.6))
        parts = []
        for lo, hi in bins:
            n = [found for d, _, where, found in looks if where == "view" and lo <= d < hi]
            parts.append(f"{lo}-{hi} m {sum(n)}/{len(n)}")
        near = [found for _, _, where, found in looks if where == "near"]
        print(f"mat recall where the detector looks: {', '.join(parts)}; in its blind zone ahead {len(near)} frames, "
              f"found in {sum(near)}; out of view {sum(1 for *_, w, _ in looks if w == 'out')}")

    if shots and args.replay is None:
        fit_camera(shots)
    if args.replay is not None:
        def truth(t):
            j = at(t)
            return None if j is None else local(P[j])
        for given in args.config or ["1.25,19.0,6,0.10,0.15"]:
            replay(log, args.frames, args.replay, [float(v) for v in given.split(",")], truth, args.verbose)

    kinds = {"forward": [], "back": [], "side": [], "turn": []}
    for a, b in zip(log, log[1:]):
        dt = b["time"] - a["time"]
        if a["lying"] or b["lying"] or a["lie"] or dt > 1.3:
            continue
        i, j = at(a["time"]), at(b["time"])
        if i is None or j is None:
            continue
        turn, forward, side = a["command"]
        d = P[j] - P[i]
        h = (H[i] + H[j]) / 2
        along = math.cos(h) * d[0] + math.sin(h) * d[1]
        across = -math.sin(h) * d[0] + math.cos(h) * d[1]
        if abs(turn) < 0.15 and abs(side) < 0.15 and abs(forward) > 0.9:
            kinds["forward" if forward > 0 else "back"].append((along / dt / forward, abs(forward)))
        elif abs(turn) < 0.15 and abs(forward) < 0.15 and abs(side) > 0.9:
            kinds["side"].append((across / dt / side, abs(side)))
        elif abs(forward) < 0.15 and abs(side) < 0.15 and abs(turn) > 0.9:
            gyro = b["heading"] - a["heading"]
            kinds["turn"].append(((H[j] - H[i]) / gyro if abs(gyro) > 0.05 else math.nan, abs(turn)))
            if args.verbose:
                print(f"turn {a['time']:.1f}-{b['time']:.1f}: gyro {math.degrees(gyro):.1f}°, true {math.degrees(H[j] - H[i]):.1f}°")
    model = {"forward": FORWARD, "back": BACK, "side": SIDE, "turn": 1.0}
    for kind, v in kinds.items():
        if not v:
            continue
        r = np.array([x[0] for x in v])
        r = r[np.isfinite(r)]
        if not len(r):
            continue
        if kind == "turn":
            print(f"turning in place: true/gyro {np.median(r):.2f} over {len(r)} s")
        else:
            print(f"{kind}: true {np.median(r):.3f} m/s (quartiles {np.percentile(r, 25):.3f}-"
                  f"{np.percentile(r, 75):.3f}) against the model's {model[kind]:.3f}, {np.median(r) / model[kind]:.2f}x,"
                  f" over {len(r)} s")


if __name__ == "__main__":
    main()
