"""Exp435. Change two clock inputs independently, never the actual 24-second deadline."""
from itertools import product
from typing import NamedTuple

from robot import early_trial, gain_choices, late_trial, paired_question, route_support

HORIZONS = (early_trial.SECONDS, late_trial.SECONDS)
PLANNERS = {f"{planner}{h}": (planner, h) for h in HORIZONS for planner in ("gain", "solo")}
SWITCHES = {f"f{s}-{p}": (s, p) for s, p in product(HORIZONS, repeat=2)}
PRIMARY = "f24-24"


class Choice(NamedTuple):
    source: str
    request: str
    path: str


def source(arm, observed, floor):
    if arm in PLANNERS:
        return arm
    switch, planner = SWITCHES[arm]
    if observed is None:
        return f"gain{planner}"
    x = observed.copy()
    x[paired_question.QUESTIONS.index("seconds")] += switch - early_trial.SECONDS
    use = floor.condition.accepts(x)
    return f"{floor.condition.delegate if use else 'gain'}{planner}"


def decide(arm, inputs, floor, predict):
    observed = paired_question.features(inputs, False, False)
    selected = source(arm, observed, floor)
    planner, horizon = PLANNERS[selected]
    x = inputs.copy()
    x[:, 0] += horizon - early_trial.SECONDS
    request = "gain" if planner == "gain" else floor.delegate.decide(paired_question.features(x, False, False))[1]
    path = gain_choices.compare(*predict(x))["gain"] if request == "gain" else request
    return Choice(selected, request, path)


class Scan(route_support.Scan):
    def __init__(self, speeds, arm, floor, predict):
        super().__init__(speeds, False, lambda x: decide(arm, x, floor, predict), "paired")
        self.selection = None

    def select(self, selection):
        self.selection = selection
        return selection.path
