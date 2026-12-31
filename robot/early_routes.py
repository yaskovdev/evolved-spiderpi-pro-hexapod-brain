"""Exp359. Vary only the two offsets after the SpinHold search, scan and endpoint choice."""
from robot import route_menu, target_search


def paths():
    yield "straight", (0., 0.)
    for family, widths in (("taper", (12, 24, 36, 48)), ("hold", (24, 36, 48)), ("wide", (60, 72, 84))):
        for cm in widths:
            for side in (cm, -cm):
                first = side / 100
                yield f"{family}{side:+d}", (first, first / 2 if family == "taper" else first)


PATHS = dict(paths())


class Fixed(target_search.BeforeMark, route_menu.Scan):
    def __init__(self, speeds, arm):
        super().__init__("spin", "residual", speeds, hold=True)
        self.first_offset, second = PATHS[arm]
        self.second_fraction = second / self.first_offset if self.first_offset else 0.

    def choose(self, i, points):
        super().choose(i, points)
        return self.first_offset
