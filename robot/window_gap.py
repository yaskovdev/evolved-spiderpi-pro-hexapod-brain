"""Exp369. Sample clearance to furniture through the descent, independently of contact forces."""
import mujoco
import numpy as np

from robot import gait_envelope
from robot.echo_clock import HZ


class Clearance:
    def __init__(self, model):
        if model.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_NATIVECCD:
            raise ValueError("signed distances require native collision detection")
        self.model, self.data = model, mujoco.MjData(model)
        obstacles = [i for i in range(model.ngeom) if model.geom(i).name.startswith("arena_")]
        self.pairs = [(i, j, gait_envelope.NAMES[p]) for i, p in gait_envelope.shapes(model) for j in obstacles]

    def closest(self, q):
        m, d = self.model, self.data
        d.qpos[:] = q
        mujoco.mj_fwdPosition(m, d)
        nearest = min((mujoco.mj_geomDistance(m, d, i, j, 5., None), part, i, j) for i, j, part in self.pairs)
        dist, part, i, j = nearest
        if not np.isfinite(dist) or dist >= 5.:
            raise ValueError("no measured clearance")
        return dist, part, m.geom(i).name or m.body(m.geom_bodyid[i]).name, m.geom(j).name.removeprefix("arena_")

    def lowering(self, poses):
        if len(poses) != 4 * HZ + 1:
            raise ValueError("missing descent")
        gaps = [self.closest(q) for q in poses]
        tick = min(range(len(gaps)), key=lambda k: gaps[k][0])
        gap, group, part, obstacle = gaps[tick]
        travel = np.linalg.norm(poses[:, :2] - poses[0, :2], axis=1)
        return dict(start_m=gaps[0][0], start_part=gaps[0][2], min_m=gap, when=tick, group=group,
                    part=part, obstacle=obstacle, loss_m=gaps[0][0] - gap, max_travel_m=travel.max(),
                    final_travel_m=travel[-1])
