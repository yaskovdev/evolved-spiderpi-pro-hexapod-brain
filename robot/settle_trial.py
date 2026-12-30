"""Exp306. Replay the real motor targets, then measure only the residual motion into rest.

    python -m robot.settle_trial runs/exp297 runs/exp306 --measured
"""
import argparse
import math
from pathlib import Path

import cv2
import mujoco
import numpy as np

from robot import paired_report, rest_replay
from robot.mat_replay import write
from robot.sim_robot import B, K
from spider import model, walker

PERIOD = 1. / walker.CONTROL_HZ
RELEASE = 2.3
HEIGHTS = (np.inf, 1.3, 1.8, 2.3)
CENTRE = np.array([960., -720.])


def pose(height):
    # finish sends integer pulses in model leg order, as do the recorded gait targets.
    angles = np.array(model.stand_pose(height)).ravel()
    return (np.rint(K * angles + B) - B) / K


def demands(log, times, ramp):
    stamps = np.array([row[0] for row in log])
    if not np.all(np.diff(stamps) > 0.):
        raise ValueError("unordered gait clock")
    angles = (np.array([row[2] for row in log]) - B) / K
    stand, down = pose(model.STAND_HEIGHT), pose(.03)
    index = np.searchsorted(stamps - stamps[-1], times - model.SERVO_DELAY, side="right")
    result = np.vstack([stand, angles])[index]
    elapsed = times - PERIOD - model.SERVO_DELAY
    for start, duration, a, b in ((0., .5, angles[-1], stand), (.6, 1.5, stand, down)):
        mask = elapsed >= start
        fraction = np.minimum(1., (elapsed[mask, None] - start) / duration) if ramp else 1.
        result[mask] = a + (b - a) * fraction
    return result


def steps(m, d, ticks, targets):
    """Yield the tick before applying its target, so a replay can branch at a measured pose."""
    dt = m.opt.timestep
    limit = model.SERVO_SPEED * dt
    lag = min(1., dt / model.SERVO_TAU)
    for tick, target in zip(ticks, targets, strict=True):
        yield tick
        if tick == round((PERIOD + RELEASE) / dt):
            m.actuator_gainprm[:, 0] = 0.
            m.actuator_biasprm[:, 1] = 0.
        d.ctrl[:] += np.clip((target - d.ctrl) * lag, -limit, limit)
        mujoco.mj_step(m, d)


def start(log, ramp):
    legged = walker.Walker()
    m, d = legged.model, legged.data
    d.qpos[2] = .15
    d.qpos[7:] = d.ctrl[:] = legged.stand
    mujoco.mj_forward(m, d)
    dt = m.opt.timestep
    first = -math.ceil((log[-1][0] + .5) / dt)
    ticks = np.arange(first, round(4. / dt) + 1)
    return m, d, ticks, demands(log, ticks * dt, ramp)


def replay(log, ramp):
    """Return the last half second and the complete lowering, on the last gait sample's clock."""
    m, d, ticks, targets = start(log, ramp)
    dt = m.opt.timestep
    keep = round(.5 / dt)
    frames = np.empty((keep + round(4. / dt) + 1, m.nq))
    for tick in steps(m, d, ticks, targets):
        if tick >= -keep:
            frames[tick + keep] = d.qpos
    if not np.isfinite(frames).all() or frames[keep, 2] < .04:
        raise ValueError("invalid gait replay")
    return (np.arange(len(frames)) - keep) * dt, frames


def heading(q):
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, np.ascontiguousarray(q[3:7]))
    return math.degrees(walker.heading(matrix.reshape(3, 3)))


def rotate(v, degrees):
    theta = math.radians(degrees)
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s], [s, c]]) @ v


def predict(start, q0, q1):
    """Use only an increment from MuJoCo. Accumulated walk drift must not affect this comparison."""
    angle = start[2] - heading(q0)
    return np.r_[start[:2] + rotate(q1[:2] - q0[:2], angle), heading(q1) + angle]


def projected(fix, scale, height, tag):
    result = fix.copy()
    result[:2] += (CENTRE * scale - fix[:2]) * (tag / height)
    return result


def observe(folder, out, measured):
    body, decisions = paired_report.decisions(folder)
    track, disc, scale = paired_report.track(folder)
    offsets = [row["wall"] - row["robot_clock"] for row in decisions]
    stop = body["began"] + body["log"][-1][0] + np.median(offsets)
    good = track[track[:, 1] == 1]
    fix = good[np.argmin(abs(good[:, 0] - stop))]
    late = good[good[:, 0] >= track[-1, 0] - .5]
    dt = fix[0] - stop
    px = np.array([scale, -scale])
    first, last = paired_report.rims(folder, disc / px, True)
    shift, support = paired_report.rim_shift(first, last)
    final = disc + shift * px
    evidence = dict(walk=folder.name, requested=int(decisions[-1]["lie"] and not body["stop"]),
                    fix_s=dt, last_s=good[-1, 0] - stop, clock_ms=1000 * np.ptp(offsets),
                    late=len(late), scale=scale, final_support=support, disc_x=final[0], disc_y=final[1],
                    fix_support=None, rim_move_cm=None)
    if abs(dt) > .20 or not len(late):
        return evidence, None
    path = out / f"{folder.name}-last-stride.png"
    if measured:
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise ValueError(f"missing rim mask {path}")
    else:
        mask = rest_replay.mask_at(folder, fix[0], disc / px)
        if not cv2.imwrite(str(path), mask):
            raise ValueError(f"cannot save {path}")
    try:
        previous, support = paired_report.rim_shift(first, mask)
    except ValueError:
        pass
    else:
        evidence.update(fix_support=support, rim_move_cm=100 * np.linalg.norm((previous - shift) * px))
    return evidence, (body["log"], fix[2:], np.median(late[:, 2:], axis=0), final)


def compare(evidence, measured, out):
    log, fix, late, disc = measured
    trace = {}
    for name in ("step", "ramp"):
        times, q = replay(log, name == "ramp")
        trace[name] = q
    at = int(np.argmin(np.abs(times - evidence["fix_s"])))
    film = np.arange(0, len(times), round(PERIOD / (times[1] - times[0])))
    np.savez_compressed(out / f"{evidence['walk']}.npz", time=times[film], fix=fix, late=late, disc=disc,
                        origin=trace["ramp"][at], ramp=trace["ramp"][film], step=trace["step"][film])
    for height in HEIGHTS:
        start = projected(fix, evidence["scale"], height, .16)
        end = projected(late, evidence["scale"], height, .09)
        observed = paired_report.signed_cm(end, disc)
        for name in ("freeze", "step", "ramp"):
            pred = start if name == "freeze" else predict(start, trace[name][at], trace[name][-1])
            overlap = paired_report.signed_cm(pred, disc)
            delta = rotate(pred[:2] - start[:2], -start[2])
            real = rotate(end[:2] - start[:2], -start[2])
            yield dict(walk=evidence["walk"], fix_s=evidence["fix_s"], height=height, model=name,
                       real_f_cm=100 * real[0], real_l_cm=100 * real[1], f_cm=100 * delta[0], l_cm=100 * delta[1],
                       error_cm=100 * np.linalg.norm(pred[:2] - end[:2]),
                       real_turn=math.remainder(end[2] - start[2], 360),
                       turn=math.remainder(pred[2] - start[2], 360),
                       error_deg=abs(math.remainder(pred[2] - end[2], 360)),
                       observed_cm=observed, predicted_cm=overlap, overlap_error_cm=abs(observed - overlap),
                       wrong=int((overlap >= 0) != (observed >= 0)), lost=int(overlap >= 0 > observed))


def summary(rows):
    for tolerance in (.20, .10):
        for height in HEIGHTS:
            group = [r for r in rows if abs(r["fix_s"]) <= tolerance and r["height"] == height]
            base = {r["walk"]: r["error_cm"] for r in group if r["model"] == "freeze"}
            for name in ("freeze", "step", "ramp"):
                part = [r for r in group if r["model"] == name]
                if not part:
                    continue
                yield dict(tolerance=tolerance, height=height, model=name, n=len(part),
                           **{k: np.median([r[k] for r in part]) for k in
                              ("error_cm", "error_deg", "overlap_error_cm")},
                           wins=sum(r["error_cm"] < base[r["walk"]] for r in part),
                           wrong=sum(r["wrong"] for r in part), lost=sum(r["lost"] for r in part),
                           wrong_far=sum(r["wrong"] for r in part if abs(r["observed_cm"]) > 2.5))


def main(directory, out, measured):
    out.mkdir(parents=True, exist_ok=True)
    observations, rows = [], []
    for folder in paired_report.approaches(directory):
        evidence, sample = observe(folder, out, measured)
        observations.append(evidence)
        if sample is not None:
            rows.extend(compare(evidence, sample, out))
        print(folder.name, round(evidence["fix_s"], 3), "matched" if sample else "no pair", flush=True)
    write(out / "evidence.tsv", observations)
    write(out / "motion.tsv", rows)
    write(out / "summary.tsv", list(summary(rows)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--measured", action="store_true", help="use archived masks instead of private films")
    args = parser.parse_args()
    main(args.directory, args.out, args.measured)
