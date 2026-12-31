"""Exp352. Measure horizontal bounds on an empty floor, separately from the passage trials."""
import argparse
from itertools import product
from pathlib import Path

import mujoco
import numpy as np

from robot import return_body
from spider import model

NAMES = ("body", "mast", "claw", *(leg[0] for leg in model.LEGS))
COMMANDS = tuple(product((-1., 0., 1.), (-.5, 0., .5), (-.5, 0., .5)))
SECONDS = 5


def shapes(m):
    for i in np.flatnonzero(m.geom_contype == 2):
        name = m.geom(i).name
        if name not in ("mast", "claw"):
            name = m.body(m.geom_bodyid[i]).name.split("_")[0]
        yield i, NAMES.index(name)


def extent(kind, size, axes):
    if kind == mujoco.mjtGeom.mjGEOM_BOX:
        return np.abs(axes) @ size
    if kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
        return np.abs(axes[:, 2]) * size[1] + size[0]
    if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
        return np.full(2, size[0])
    raise ValueError("unsupported contact geometry")


def bounds(m, poses):
    d = mujoco.MjData(m)
    base = m.body("body").id
    groups = list(shapes(m))
    lower = np.full((len(NAMES), 2), np.inf)
    upper = -lower.copy()
    for q in poses:
        d.qpos[:] = q
        mujoco.mj_fwdPosition(m, d)
        forward = d.xmat[base].reshape(3, 3)[:2, 0]
        x, y = forward / np.linalg.norm(forward)
        axes = np.array([[x, y, 0.], [-y, x, 0.]])
        for i, part in groups:
            centre = axes @ (d.geom_xpos[i] - d.xpos[base])
            span = extent(m.geom_type[i], m.geom_size[i], axes @ d.geom_xmat[i].reshape(3, 3))
            lower[part] = np.minimum(lower[part], centre - span)
            upper[part] = np.maximum(upper[part], centre + span)
    if not (lower < upper).all():
        raise ValueError("missing or empty part")
    return np.stack((lower, upper), axis=1)


def calibrate(out):
    out.mkdir(parents=True, exist_ok=True)
    tracks = []
    for command in COMMANDS:
        room = return_body.Room(dict(dx=3., dy=0., heading=0.), 3520000, "clear", "ordinary")
        body = return_body.Body(room, SECONDS)
        for _ in range(SECONDS * return_body.HZ):
            body.walk(command)
        if body.touch.any() or body.belly.any() or np.min(np.array(body.frames)[:, 2]) < .04:
            raise ValueError("invalid free-floor walk")
        tracks.append(body.frames)
    boxes = bounds(body.m, np.concatenate(tracks))
    np.savez_compressed(out / "calibration.npz", commands=COMMANDS, poses=tracks, names=NAMES, boxes=boxes)
    for part, box in zip(NAMES, boxes, strict=True):
        print(part, "mm", np.round(1000 * box.ravel(), 1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    calibrate(parser.parse_args().out)
