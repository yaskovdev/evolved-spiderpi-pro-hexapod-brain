"""Exp461. Change the first segment in the goal frame, not the estimated goal or the search."""
from robot import chair_turn

SHAPES = ("diagonal", "side")
OPTIONS = ("straight", "diagleft", "diagright", "sideleft", "sideright")


def select(shape, joint):
    if shape not in SHAPES:
        raise ValueError(shape)
    if not joint:
        return "straight"
    return ("side" if shape == "side" else "diag") + ("left" if joint > 0. else "right")


class Scan(chair_turn.Scan):
    def __init__(self, arm, speeds):
        if arm not in (*OPTIONS, *SHAPES):
            raise ValueError(arm)
        super().__init__("joint", speeds)
        self.entry = arm
        self.first_remaining = 1. if arm.startswith("side") else .75
        self.second_fraction = 1.

    def choose(self, i, points):
        joint = super().choose(i, points)
        path = select(self.entry, joint) if self.entry in SHAPES else self.entry
        if path == "straight":
            return 0.
        return .36 if path.endswith("left") else -.36
