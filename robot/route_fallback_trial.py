"""Exp434. Vary only the first post between four matched walks on each flank."""
from functools import partial

from robot import paired_question_trial, route_fallback_lock, route_forest_trial, view_route_trial

SEEDS = range(4340000, 4340128)
PILOT = range(4349000, 4349002)
ENDS = view_route_trial.ROOMS
INSIDE = ("quarter", "threequarters")
ROOMS = (*ENDS, *INSIDE)


def draw(room, seed, layout):
    if room in ENDS:
        return view_route_trial.draw(room, seed, layout, population=SEEDS, pilot=PILOT)
    if room not in INSIDE:
        raise ValueError("unknown post position")
    start, posts, mask, ghost = draw("gate", seed, layout)
    x, y = posts[0]
    moved = x, y * (.75 if room == "quarter" else .25)
    return start, (moved, *posts[1:]), mask, ghost


def loader(seeds):
    if not seeds or not (set(seeds) <= set(PILOT) or set(seeds) <= set(SEEDS)):
        raise ValueError("unregistered or mixed pilot and main draws")
    return partial(route_fallback_lock.policies, switches=seeds[0] in PILOT)


if __name__ == "__main__":
    directory, out, seeds, workers = view_route_trial.arguments(__doc__, population=SEEDS, pilot=PILOT)
    paired_question_trial.main(directory, out, seeds, workers, sample=draw, load=loader(seeds),
                               record=route_forest_trial.record, filename=route_fallback_lock.FROZEN, rooms=ROOMS)
