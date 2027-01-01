"""Exp431. Test the frozen decisions after Retry on matched six-leg walks."""
from functools import partial

from robot import paired_question_trial as prior, route_forest_lock, view_route_trial

SEEDS = range(4310000, 4310128)
PILOT = range(4319000, 4319002)
FROZEN = "exp431-frozen.zip"
draw = partial(view_route_trial.draw, population=SEEDS, pilot=PILOT)


def record(scan, checks):
    from robot import paired_question as policy, route_forest

    features = votes = None
    if scan.inputs is not None:
        x = policy.features(scan.inputs, bool(checks), scan.side is not None)
        features = ",".join(map(float.hex, x))
        if isinstance(scan.policy, route_forest.Rule):
            counts = scan.policy.forest.decisions(x)[-1]
            votes = int(counts[policy.ROUTES.index(scan.request)])
    return dict(features=features, votes=votes)


if __name__ == "__main__":
    args = view_route_trial.arguments(__doc__, population=SEEDS, pilot=PILOT)
    prior.main(*args, sample=draw, load=route_forest_lock.policies, record=record, filename=FROZEN)
