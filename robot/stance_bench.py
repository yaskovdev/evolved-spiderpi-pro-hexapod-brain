"""Exp387. Measure the realised lateral envelope and velocity at the same gait commands on clear floor."""
import argparse
from collections import Counter
from pathlib import Path

import mujoco
import numpy as np

from robot import gait_envelope, return_body, stance_body, stance_trial
from robot.mat_replay import write

HZ = return_body.HZ


def velocity(q):
    w, x, y, z = q[:, 3:7].T
    yaw = np.unwrap(np.arctan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z)))
    delta = np.diff(q[:, 0] + 1j * q[:, 1]) * np.exp(-1j * yaw[:-1])
    speed = HZ * delta.mean()
    return np.array([speed.real * 1000, speed.imag * 1000, np.degrees(np.diff(yaw).mean()) * HZ])


def reach(m, q):
    d = mujoco.MjData(m)
    geoms = np.flatnonzero(m.geom_contype == 2)
    names = [m.geom(i).name or m.body(m.geom_bodyid[i]).name for i in geoms]
    maxima = np.zeros(len(names))
    for pose in q:
        d.qpos[:] = pose
        mujoco.mj_fwdPosition(m, d)
        x, y = d.body("body").xmat.reshape(3, 3)[:2, 0]
        axes = np.array([[x, y, 0.], [-y, x, 0.]]) / np.hypot(x, y)
        for j, i in enumerate(geoms):
            offset = axes[1] @ (d.geom_xpos[i] - pose[:3])
            span = gait_envelope.extent(m.geom_type[i], m.geom_size[i], axes @ d.geom_xmat[i].reshape(3, 3))
            maxima[j] = max(maxima[j], (abs(offset) + span[1]) * 1000)
    feet = [name.endswith("_foot") for name in names]
    return dict(reach_mm=maxima.max(), part=names[maxima.argmax()], feet_mm=maxima[feet].max(),
                other_mm=maxima[~np.asarray(feet)].max())


def evaluate(out, calibration):
    out.mkdir(parents=True, exist_ok=False)
    with np.load(calibration) as z:
        np.testing.assert_array_equal(z["commands"], gait_envelope.COMMANDS)
        original = z["poses"]
    rows, paths = [], {}
    for arm, inset in {"still": None, "omni5": 0., **stance_trial.INSETS}.items():
        speeds, group, paths[arm] = [], [], []
        for i, command in enumerate(gait_envelope.COMMANDS):
            room = return_body.Room(dict(dx=3., dy=0., heading=0.), 3520000, "clear", "ordinary")
            body = stance_body.Body(room, gait_envelope.SECONDS, inset=inset or 0.)
            for _ in range(gait_envelope.SECONDS * HZ):
                if inset is None:
                    for _ in range(body.steps):
                        body.advance(body.stand)
                else:
                    body.walk(command)
            q = np.array(body.frames)
            if arm == "omni5":
                np.testing.assert_array_equal(q, original[i])
            if body.touch.any() or body.belly.any() or not np.isfinite(q).all():
                raise ValueError("invalid empty floor motion")
            paths[arm].append(q)
            sample = q[-3 * HZ - 1:]
            speed = velocity(sample)
            speeds.append(speed)
            fall = (q[:, 2] < .04) | (1 - 2 * (q[:, 4]**2 + q[:, 5]**2) < .3)
            group.append(dict(arm=arm, index=i, turn=command[0], ahead=command[1], aside=command[2],
                              vx_mm_s=speed[0], vy_mm_s=speed[1], yaw_deg_s=speed[2], fall=int(fall.any()),
                              joint_clips=body.joint_clips, pulse_clips=body.pulse_clips, **reach(body.m, sample)))
        rows.extend(group)
        widths = [r["reach_mm"] for r in group]
        print(arm, "median/max mm", np.median(widths), max(widths), Counter(r["part"] for r in group))
        if arm == "omni5":
            reference = np.array(speeds)
        elif arm in stance_trial.INSETS:
            squared = (speeds - reference) ** 2
            print("RMS change mm/s, deg/s", np.sqrt(squared[:, :2].sum(axis=1).mean()), np.sqrt(squared[:, 2].mean()))
    write(out / "bench.tsv", rows)
    np.savez_compressed(out / "bench.npz", **paths)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("calibration", type=Path, help="exp352/calibration.npz")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    evaluate(args.out, args.calibration)
