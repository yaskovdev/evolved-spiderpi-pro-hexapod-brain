"""Exp321. Record disc contact onset and vertical travel for the scorer, not the controller."""
import numpy as np

from robot import return_body


class Body(return_body.Body):
    def __init__(self, room, seconds):
        super().__init__(room, seconds)
        m = self.m
        self.height = np.zeros(len(self.touch))
        self.movable_z = room.mat_friction is not None
        pairs = np.zeros_like(self.labels, bool)
        pairs[m.geom_contype == 2, m.geom("mat").id] = True
        self.disc_pairs = pairs | pairs.T
        self.first_mat = None

    def contacts(self):
        super().contacts()
        if self.movable_z:
            self.height[self.tick] = self.d.qpos[27]
        if self.first_mat is None:
            pairs = self.d.contact.geom
            if self.disc_pairs[pairs[:, 0], pairs[:, 1]].any():
                self.first_mat = self.tick

    def record(self, row, track):
        z = self.height[:self.tick] * 1000
        row.update(disc_tick=self.first_mat, bottom_mm=z.min(), lift_mm=z.max())
        track.update(height_mm=z)
