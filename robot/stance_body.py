"""Exp387. Move the neutral feet, not the collision shapes or the controller's sensors."""
import math

import numpy as np

from robot import return_body, weak_post
from robot.sim_robot import B, K
from spider import model

RAMP = 20


def neutral(inset):
    pose = []
    for _, hip, foot in model.LEGS:
        target = foot[0], foot[1] - math.copysign(inset, foot[1])
        yaw = model.leg_yaw(hip, target) - model.leg_yaw(hip, foot)
        angles = model.leg_ik(math.dist(hip, target) - model.COXA, -model.STAND_HEIGHT)
        pose.extend((math.remainder(yaw, math.tau), *angles))
    return np.asarray(pose)


class Body(weak_post.Body):
    def __init__(self, room, seconds, *, inset, scan=None):
        super().__init__(room, seconds)
        self.scan = scan
        self.begin = None
        self.wide = self.stand.copy()
        self.delta = neutral(inset) - self.wide
        self.targets = []
        self.joint_clips = self.pulse_clips = 0

    def walk(self, command):
        k = self.tick // self.steps
        # A zero bend is a straight departure, not an unfinished scan.
        if self.begin is None and (self.scan is None or np.isfinite(self.scan.offset[0])):
            self.begin = k
        if self.begin is not None and k < self.begin + RAMP:
            self.stand = self.wide + self.delta * ((k - self.begin + 1) / RAMP)
        return super().walk(command)

    def motor_target(self, angles):
        target = super().motor_target(angles)
        bounded = np.clip(angles, self.bounds[:, 0], self.bounds[:, 1])
        self.joint_clips += np.count_nonzero(angles != bounded)
        self.pulse_clips += np.count_nonzero(target != np.rint(K * bounded + B))
        self.targets.append(target)
        return target

    def record(self, row, track):
        super().record(row, track)
        row.update(change=self.begin, joint_clips=self.joint_clips, pulse_clips=self.pulse_clips)
        track["targets"] = np.asarray(self.targets, dtype=np.int16).reshape(-1, len(self.stand))
