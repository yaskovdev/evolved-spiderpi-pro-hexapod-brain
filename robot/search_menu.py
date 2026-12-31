"""Exp428. Commit to a check and side, not to crossing an unobserved patch."""
from robot import recheck_search

SIDES = {"left": 1, "right": -1, "pause": 0}
SCHEDULES = {"turn": (None, None), **{f"{name}{delay}": (delay, side)
                                     for delay in range(recheck_search.CHECKS + 1)
                                     for name, side in SIDES.items()}}
FIXED = tuple(name for name, (_, side) in SCHEDULES.items() if side != 0)


def available(offers):
    """Distinct actions to simulate. A vetoed schedule executes Turn."""
    result = {"turn": None}
    for delay, offer in enumerate(offers):
        if delay != offer["delay"] or delay > recheck_search.CHECKS:
            raise ValueError("missing or extra search check")
        for name in ("left", "right"):
            if offer[name] is not None:
                result[f"{name}{delay}"] = offer["tick"]
        if offer["left"] is not None or offer["right"] is not None:
            result[f"pause{delay}"] = offer["tick"]
    return result


class Scan(recheck_search.Scan):
    def __init__(self, speeds, schedule, predict=None):
        super().__init__(speeds, "retry", predict)
        self.delay, self.requested = SCHEDULES[schedule]
        self.offers = []

    def select_step(self, samples, camera, arcs):
        delay = len(self.offers)
        self.offers.append(self.gaps)
        if self.delay == delay and self.gaps and (self.requested == 0 or self.requested in self.gaps):
            return self.requested
        return None
