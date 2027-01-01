"""Exp460. Change the offsets, not the search, selected goal or observations."""
from robot import route_menu, target_search

ARMS = ("joint", "wide", "level", "both")


class Scan(target_search.BeforeMark, route_menu.Scan):
    def __init__(self, arm, speeds):
        if arm not in ARMS:
            raise ValueError(arm)
        super().__init__("search", "residual", speeds)
        self.wide = arm in ("wide", "both")
        self.second_fraction = 1. if arm in ("level", "both") else .5

    def choose(self, i, points):
        bend = super().choose(i, points)
        # A visual detour can be as wide as the sonar proposal but was never halved.
        return 2 * bend if self.wide and self.reduced else bend
