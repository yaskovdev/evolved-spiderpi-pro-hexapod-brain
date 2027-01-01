"""Exp434. Keep Retry except for an observable condition learnt on complete walks."""
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from robot import paired_question, route_forest

DELEGATES = ("flat", "forest", "solo")
METHODS = ("floor", "pool", "shuffle", "short")


@dataclass(frozen=True)
class Test:
    feature: str
    cut: float
    above: bool

    def matches(self, x):
        value = x[..., paired_question.QUESTIONS.index(self.feature)]
        return value > self.cut if self.above else value <= self.cut


@dataclass(frozen=True)
class Condition:
    delegate: str
    tests: tuple[Test, ...] = ()

    def accepts(self, x):
        return self.delegate != "retry" and all(test.matches(x) for test in self.tests)


@dataclass(frozen=True, eq=False)
class Rule:
    condition: Condition
    delegate: object
    search = "retry"
    question = "delegate"

    def decide(self, x):
        if self.condition.accepts(x):
            return True, self.delegate.decide(x)[1]
        return False, "gain"


def conditions(x, departed):
    yield (), departed
    tests = []
    cuts = np.quantile(x[departed], [0., .25, .5, .75], axis=0, method="lower")
    for name, column in zip(paired_question.QUESTIONS, cuts.T, strict=True):
        for cut in np.unique(column):
            for above in (False, True):
                test = Test(name, float(cut), above)
                tests.append((test, test.matches(x) & departed))
    for test, use in tests:
        yield (test,), use
    for (a, left), (b, right) in combinations(tests, 2):
        yield (a, b), left & right


def fit(x, changes):
    """Axes: draw, room/stream, flank, then feature or (delegate, signed improvement)."""
    if (x.shape[1:] != (4, 2, len(paired_question.QUESTIONS))
            or changes.shape != (*x.shape[:3], len(DELEGATES), 4)):
        raise ValueError("expected complete draws")
    departed = np.isfinite(x[..., 0])
    if (not np.isfinite(x[departed]).all() or not np.isnan(x[~departed]).all()
            or changes[~departed].any() or not np.issubdtype(changes.dtype, np.integer)):
        raise ValueError("invalid features or change without a departure")
    rng = np.random.default_rng(434)
    labels = np.array([rng.permutation(4) for _ in x])
    # Invert the relabelling to gather both flanks of a draw into their new cell.
    inverse = labels.argsort(axis=1)
    draws = np.arange(len(x))[:, None]
    best = {method: ((0,) * 6, Condition("retry")) for method in METHODS}
    for tests, use in conditions(x, departed):
        if tests and min(s.any(axis=(1, 2)).sum() for s in (use, departed & ~use)) < 16:
            continue
        short = all(paired_question.QUESTIONS.index(t.feature) < route_forest.PLAN for t in tests)
        n = int(use.sum())
        delta = (changes * use[..., None, None]).sum(axis=2)
        cells = delta.sum(axis=0)
        permuted = delta[draws, inverse].sum(axis=0)
        for j, name in enumerate(DELEGATES):
            saved, hit, clean, ms = map(int, cells[:, j].sum(axis=0))
            floor = int(cells[:, j, :3].min())
            minima = {"floor": floor, "pool": min(saved, hit, clean), "shuffle": int(permuted[:, j, :3].min())}
            if short:
                minima["short"] = floor
            for method, minimum in minima.items():
                score = minimum, clean, saved, hit, ms, -n
                # Iteration order resolves ties by test count, tests, then delegate.
                if score > best[method][0]:
                    best[method] = score, Condition(name, tests)
    return best
