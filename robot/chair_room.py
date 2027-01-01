"""Exp459. Three arrangements of the same two chairs. The bypass is only for the scorer."""
from itertools import product

import numpy as np

from robot import apartment, echo_room

LAYOUTS = ("open", "left", "right")
RADIUS = .32


class Furniture(echo_room.Furniture):
    def __init__(self, seed, layout):
        if layout not in LAYOUTS:
            raise ValueError(layout)
        rng = np.random.default_rng([seed, 459])

        def draw(low, high):
            # Keep the two roundings of the scoring PCs. ARM uniform can fuse the multiply and add.
            return low + (high - low) * rng.random()

        d = draw(1.18, 1.68)
        self.start = dict(walk="away" if seed % 2 else "ahead", dx=d, dy=0.,
                          heading=180 * (seed % 2) + draw(-45., 45.))
        self.patch = np.array([[-1., -1.6], [d + 1., 1.6]])
        legs = []
        for name, side in (("left", 1), ("right", -1)):
            row, far, width, near = draw(.16, .21), draw(.69, .85), draw(.32, .44), draw(.035, .19)
            y = near if layout == name else far
            legs.extend(product((d / 2 - row, d / 2 + row), (side * y, side * (y + width))))
        self.legs = np.array(legs)
        front, width, offset = draw(.44, .65), draw(.55, 1.), draw(-.25, .25)
        self.boxes = (echo_room.Box(np.array([d + front, offset + width / 2]),
                                   np.array([d + front, offset - width / 2]), .25),)

    def paths(self):
        d = self.start["dx"]
        mid = (self.legs[0, 1] + self.legs[4, 1]) / 2
        return np.array([[[0., 0.], [.10, y], [d - .10, y], [d, 0.]] for y in (0., mid)])

    def gaps(self):
        from robot.width_pair import segment_gaps

        lines = self.paths()
        legs = segment_gaps(self.legs, lines, cap=np.inf).min(axis=1) - echo_room.LEG
        # The box starts beyond every path point and its front spans the goal's y.
        box = self.boxes[0].gap(lines[0, -1:])
        straight, bypass = np.minimum(legs, box)
        if bypass < RADIUS:
            raise ValueError("no certified bypass")
        return straight, bypass


class Room(apartment.Apartment):
    def __init__(self, furniture, seed, layout):
        self.furniture = furniture
        self.bounds = furniture.patch
        self.prepare(furniture.start, seed, layout, "ordinary")


def boundary(q, stop, disc, scale, initial, watch, delay):
    if delay or initial[1] or watch not in LAYOUTS:
        raise ValueError("not a chair room")
    x, y = q[1:, :2].T
    out = np.flatnonzero((x <= -1.) | (x >= initial[0] + 1.) | (np.abs(y) >= 1.6))
    if (len(out) and out[0] != len(x) - 1) or (stop == "edge") != (bool(len(out)) and stop != "fall"):
        raise ValueError("wrong chair-room exit")
