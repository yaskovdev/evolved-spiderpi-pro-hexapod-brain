"""Exp430. Choose one approach from the observations available at departure."""
from dataclasses import dataclass

import numpy as np

from robot import rank_routes, recheck_search, search_menu, view_route

POLICIES = ("pair", "point", "flat", "clock", "same")
REACTIVE = ("reveal", "retry")
SEARCHES = ("turn", *REACTIVE, *search_menu.FIXED[1:])
ROUTES = ("spinhold", *view_route.ROUTES)
CLOCK = ("blank", "stepped", "seconds")
QUESTIONS = (*CLOCK, "range", "bearing", "goal_x", "goal_y", "bend", "magnitude",
             *(f"{field}_{i}" for field in ("echo", "echo_seen", "camera", "camera_seen") for i in range(7)))


def features(inputs, blank, stepped):
    # The original proposal and observation bins precede the gaps for the candidate routes.
    row = inputs[0]
    x = np.r_[blank, stepped, row[:6], abs(row[5]), row[rank_routes.PLAN:rank_routes.PLAN + 28]]
    if x.shape != (len(QUESTIONS),) or not np.isfinite(x).all():
        raise ValueError("invalid departure observations")
    return x


@dataclass(frozen=True)
class Rule:
    search: str
    question: str
    cut: float | None
    yes: str
    no: str

    def __post_init__(self):
        if self.search not in SEARCHES or self.yes not in ROUTES:
            raise ValueError("unknown search or route")
        if self.question:
            if (self.question not in QUESTIONS or self.cut is None or not np.isfinite(self.cut)
                    or self.no not in ROUTES):
                raise ValueError("invalid split")
        elif self.cut is not None or self.no:
            raise ValueError("unexpected second branch")

    def decide(self, x):
        if not self.question:
            return None, self.yes
        answer = bool(x[QUESTIONS.index(self.question)] <= self.cut)
        return answer, self.yes if answer else self.no


def read(path):
    from robot import guard_report

    rules = {}
    for name, row in zip(POLICIES, guard_report.read(path), strict=True):
        if row.pop("policy") != name:
            raise ValueError("missing or reordered rule")
        row["cut"] = float(row["cut"]) if row["cut"] else None
        rules[name] = Rule(**row)
    return rules


class Scan(search_menu.Scan):
    def __init__(self, speeds, rule, predict):
        reactive = rule.search in REACTIVE
        super().__init__(speeds, "turn" if reactive else rule.search, predict)
        if reactive:
            self.recovery = rule.search
        self.policy = rule
        self.answer = self.request = None

    def select_step(self, samples, camera, arcs):
        if self.policy.search in REACTIVE:
            self.offers.append(self.gaps)
            return recheck_search.Scan.select_step(self, samples, camera, arcs)
        return super().select_step(samples, camera, arcs)

    def select(self, scores):
        x = features(self.inputs, bool(self.checks), self.side is not None)
        self.answer, self.request = self.policy.decide(x)
        if self.request == "gain":
            if scores is None:
                raise ValueError("missing Gain forecast")
            return super().select(scores)
        return self.request
