"""Exp350. A low echo at the pitch of the recorded step, not a change to the live sonar."""
import argparse
import json
import math
from itertools import product
from pathlib import Path

import numpy as np

from robot import echo_clock, echo_poses, echo_room, eyes_video, gap_replay, guard_report, mat_echo
from robot import motion_replay, paired_report
from robot.mat_replay import write
from spider import landing, world2d

PRIMARY = (.11, 16)
ALIGNMENTS = tuple(product(echo_poses.HEIGHTS, motion_replay.SHIFTS))


def pitches(log):
    times, angles = eyes_video.body_pitch(log, 0.)
    np.testing.assert_array_equal(times, [r[0] for r in log])
    step = slice(None, None, echo_clock.EVERY)
    return dict(level=np.zeros_like(angles[step]), nod=angles[step], shift=np.roll(angles, echo_clock.HZ)[step])


def predict(high, distance, bearing, height, width, pitch):
    """The nearest top edge and the lowest ray to the floor, in the vertical plane."""
    z = height - world2d.SONAR_X * np.sin(pitch) + .01 * (np.cos(pitch) - 1.)
    alpha = math.radians(width)
    down = np.arctan2(z - mat_echo.TOP, distance - landing.DISC)
    visible = (np.abs(bearing) <= alpha) & (np.abs(down - pitch) <= alpha)
    edge = np.where(visible, np.hypot(distance - landing.DISC, z - mat_echo.TOP), world2d.SONAR_MAX)
    bottom = np.sin(pitch + alpha)
    floor = np.divide(z, bottom, out=np.full_like(z, world2d.SONAR_MAX), where=bottom > 0.)
    rim, ground = np.minimum(high, edge), np.minimum(high, floor)
    return dict(high=high, rim=rim, floor=ground, both=np.minimum(rim, ground))


def counts(echo, prediction, valid, previous, first):
    actual, alarm = mat_echo.short(echo), mat_echo.short(prediction)
    # Do not join two readings across a lost track, or across walks.
    starts = valid & previous & np.roll(valid & ~actual, 1) & actual
    calls = valid & previous & np.roll(valid & ~alarm, 1) & alarm
    close = np.abs(prediction - echo) <= echo_room.TOL
    tp, fn, fp, tn = (np.count_nonzero(valid & label & called)
                      for label in (actual, ~actual) for called in (alarm, ~alarm))
    error = .5 * (fn / (tp + fn) + fp / (fp + tn)) if (tp + fn) and (fp + tn) else None
    return dict(timed=tp + fn + fp + tn, tp=tp, fn=fn, fp=fp, tn=tn, balanced=error,
                warnings=sum(valid & first), matched=sum(valid & first & close),
                short_matched=sum(valid & actual & close), onsets=sum(starts), called=sum(calls),
                caught=sum(starts & calls))


def target(r):
    if not int(r["timed"]):
        return np.nan, np.nan, np.nan
    position, heading = echo_room.origin(np.array([float(r[k]) for k in ("x", "y", "heading")]))
    delta = np.array([float(r[k]) for k in ("disc_x", "disc_y")]) - position
    return float(r["cast"]), np.linalg.norm(delta), math.remainder(math.atan2(*delta[::-1]) - heading, math.tau)


def walks(root):
    rows = guard_report.read(root / "exp312/poses.tsv")
    table = {(r["walk"], int(r["tick"]), float(r["height"]), float(r["shift"])): r for r in rows}
    keys, logs, angles = [], [], []
    for folder in paired_report.approaches(root / "exp297"):
        log = paired_report.decisions(folder)[0]["log"]
        angles.append(pitches(log))
        for tick in range(0, len(log), echo_clock.EVERY):
            keys.append((folder.name, tick))
            logs.append(log[tick])
    if len(keys) != 642 or len(rows) != len(table) or len(rows) != len(keys) * len(ALIGNMENTS):
        raise ValueError("incomplete pose table")
    pitch = {k: np.concatenate([p[k] for p in angles]) for k in angles[0]}
    echo = np.array([r[4] for r in logs], float)
    previous = np.array([k > 0 for _, k in keys])
    poses = {}
    first = np.array([bool(int(table[key + ALIGNMENTS[0]]["first"])) for key in keys])
    for alignment in ALIGNMENTS:
        source = [table[key + alignment] for key in keys]
        np.testing.assert_array_equal([float(r["time"]) for r in source], [r[0] for r in logs])
        np.testing.assert_array_equal([float(r["echo"]) for r in source], echo)
        np.testing.assert_array_equal([int(r["first"]) for r in source], first)
        poses[alignment] = np.array([target(r) for r in source]).T
    common = np.logical_and.reduce([np.isfinite(p[0]) for p in poses.values()])
    samples = [dict(walk=w, tick=k, time=r[0], echo=e, first=int(f), common=int(c), pitch_deg=math.degrees(a))
               for (w, k), r, e, f, c, a in zip(keys, logs, echo, first, common, pitch["nod"], strict=True)]
    summary = []
    for (projection, shift), (high, distance, bearing) in poses.items():
        timed = np.isfinite(high)
        for h, width, clock in product(mat_echo.HEIGHTS, mat_echo.ANGLES, pitch):
            signals = predict(high, distance, bearing, h, width, pitch[clock])
            if (projection, shift) == ALIGNMENTS[0] and (h, width) == PRIMARY:
                for i, row in enumerate(samples):
                    row.update({f"{clock}_{k}": a[i] if timed[i] else None for k, a in signals.items()})
            for model, values in signals.items():
                if model == "high" and (clock != "level" or (h, width) != PRIMARY):
                    continue
                for scope, valid in (("timed", timed), ("common", common)):
                    stats = counts(echo, values, valid, previous, first)
                    summary.append(dict(projection=projection, shift=shift, scope=scope, height=h, degrees=width,
                                        clock=clock, model=model, **stats))
    return samples, summary


def controls():
    paths = sorted((echo_clock.CAPTURES / "disc-20261227").glob("disc-*.npz"))
    if len(paths) != 22:
        raise ValueError("incomplete taped placements")
    paths.extend(echo_clock.CAPTURES / f"stall-20261227/{w}.npz" for w in gap_replay.FREE)
    samples, trials = [], []
    for path in paths:
        with np.load(path) as z:
            log = json.loads(str(z["meta"]))["log"]
        taped = path.stem.startswith("disc-")
        readings = log[::echo_clock.EVERY]
        echo = np.array([r[4] for r in readings], float)
        pitch = pitches(log)
        real = mat_echo.describe(echo)
        key = dict(walk=path.stem, group="free", n=len(echo), short=real["short"], burst=real["burst"])
        distance, bearing = np.inf, 0.
        if taped:
            if len(log) != 100 or any(any(r[5]) for r in log):
                raise ValueError("expected a four-second treading control")
            x, y = mat_echo.placement(path.stem)
            key["group"] = "near" if path.stem.startswith("disc-c0.5-") else "other"
            distance, bearing = math.hypot(x, y), math.atan2(y, x)
            m, d = mat_echo.scene(x, y)
        high = np.full(len(echo), world2d.SONAR_MAX)
        slots = [dict(walk=path.stem, tick=i * echo_clock.EVERY, time=r[0], echo=echo[i],
                      pitch_deg=math.degrees(pitch["nod"][i])) for i, r in enumerate(readings)]
        for h, width, clock in product(mat_echo.HEIGHTS, mat_echo.ANGLES, pitch):
            signals = predict(high, distance, bearing, h, width, pitch[clock])
            if taped and clock == "level":
                fixed = mat_echo.predictions(m, d, h, width)
                for name, old in zip(signals, ("horizontal", "edge", "floor", "both"), strict=True):
                    np.testing.assert_array_equal(mat_echo.short(signals[name]), 0. < fixed[old] < .6)
            for model, values in signals.items():
                if not taped and model != "floor":
                    continue
                if (h, width) == PRIMARY:
                    for slot, value in zip(slots, values, strict=True):
                        slot[clock + "_" + model] = value
                described = mat_echo.describe(values)
                trials.append(dict(**key, height=h, degrees=width, clock=clock, model=model,
                                   predicted=described["short"], predicted_burst=described["burst"],
                                   longest=described["longest"],
                                   wrong=sum(mat_echo.short(echo) != mat_echo.short(values))))
        samples.extend(slots)
    return samples, trials


def main(root, out):
    samples, summary = walks(root)
    slots, trials = controls()
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("samples", samples), ("summary", summary), ("slots", slots), ("trials", trials)):
        write(out / f"{name}.tsv", rows)
    for r in summary:
        if (r["projection"], r["shift"], r["scope"], r["height"], r["degrees"]) == (*ALIGNMENTS[0], "timed", *PRIMARY):
            print(*(r[k] for k in ("clock", "model", "timed", "short_matched", "matched", "onsets", "caught",
                                   "tp", "fn", "fp", "tn", "balanced")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="parent of exp297 and exp312")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    main(args.root, args.out)
