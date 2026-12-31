"""Exp356. Score the offered route on the last report, before dispatching a new command."""
from collections import deque
from functools import lru_cache

import numpy as np

from robot import closer_route, guard_report, look_value, mirror_trial, passage_trial, region_report
from robot import return_body, return_scan, width_pair
from spider import belief_step


def training(closer, prefixes):
    groups = {}
    for r in guard_report.read(closer / "returns.tsv"):
        if r["arm"] in ("look", "lookplan"):
            key = region_report.key(r)
            if not passage_trial.FIRST <= key[2] < passage_trial.FIRST + passage_trial.COUNT:
                raise ValueError("non-training start")
            group = groups.setdefault(key, {})
            if r["arm"] in group:
                raise ValueError("duplicate continuation")
            group[r["arm"]] = r
    x, delta, seeds = [], [], []
    with np.load(prefixes / "histories.npz") as z:
        for key, group in groups.items():
            old, new = group["look"], group["lookplan"]
            history = (z[f"{mirror_trial.filename(key)}_{k}"] for k in ("signal", "decision", "rest"))
            _, features = look_value.features(*history, int(new["departure"]), new)
            if not new["new_goal"]:
                continue
            x.append(features)
            seeds.append(key[2])
            delta.append([int(new[k]) - int(old[k]) for k in region_report.METRICS])
    if len(groups) != 257 or np.shape(x) != (249, 35) or not np.isfinite(x).all():
        raise ValueError("changed training population")
    return dict(x=np.asarray(x), delta=np.asarray(delta), seeds=np.asarray(seeds))


@lru_cache(maxsize=1)
def load(path):
    with np.load(path) as z:
        if not np.all((z["seeds"] >= passage_trial.FIRST) & (z["seeds"] < passage_trial.FIRST + passage_trial.COUNT)):
            raise ValueError("test draw in the frozen model")
        return width_pair.Predictor(z["x"], z["delta"])


class Finish(closer_route.Approach):
    def __init__(self, speeds, predict):
        super().__init__(speeds, "look")
        self.predict = predict
        seconds = 2 * len(self.looks) + 2
        self.reports = deque(maxlen=seconds * return_scan.RATE)
        self.images = deque(maxlen=seconds)
        self.inputs = self.change = self.offer = None

    def decide(self, o, teacher, previous, proposed):
        t = len(self.records)
        target = belief_step.confirmed(teacher.memory)[0][0]
        self.images.append(((t + 1) * return_body.HZ, 0., 0., 0., *o["walls"][0], *target))
        if (self.interrupt is not None and t == self.interrupt + len(self.looks)
                and np.isfinite(target[0]) and proposed[0, 3] <= 0.):
            n, k = len(self.looks), return_scan.BLOCK
            s, v = np.asarray(self.reports), np.asarray(self.images)
            plan, bend = look_value.proposal(s[-k:], v[-n:])
            self.offer = plan.goal, bend
            self.inputs = np.r_[look_value.window(s[:-k], v[:-n], self.goal),
                                look_value.window(s[-k:], v[-n:], plan.goal), bend]
            self.change, = self.predict(self.inputs[None])
            self.replan = bool(look_value.prefer(self.change))
        return super().decide(o, teacher, previous, proposed)
