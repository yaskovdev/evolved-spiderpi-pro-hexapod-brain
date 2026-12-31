"""Exp374. A second upright only in the camera's obstacle reports, not in physics or mat visibility."""
from types import SimpleNamespace

import numpy as np

from robot import return_body
from spider import forage2d, landing


class Room(return_body.Room):
    def __init__(self, start, seed, layout, condition, *, posts):
        super().__init__(start, seed, layout, condition, posts=posts)
        self.sector_posts = np.array(start["sector_posts"])[None]

    def sector_view(self, t):
        visible = np.column_stack((.025 * ~self.missed_posts, landing.DISC * self.ghost[t]))
        eye = SimpleNamespace(pos=self.body.pos, heading=self.body.heading, half=self.half, radii=visible,
                              centres=np.concatenate((self.sector_posts, self.disc[:, None]), axis=1))
        return forage2d.wall_ranges(eye, self.rng, True, self.camera, sector=9)
