"""Exp419. Pool predictions for whole paths, never the motions themselves."""
from fractions import Fraction
from itertools import combinations, pairwise

import numpy as np
from scipy.special import expit

from robot import mat_shadow, rank_routes

RULES = ("blend", "short", "half", "flip", "low")
METHODS = (*mat_shadow.EXPERTS, "distinct", *RULES)


def mix(lane, loose, weight):
    return (1. - weight) * lane + weight * loose


def decisions(lane, loose, grouped):
    weight = float(expit(grouped))
    values = mix(lane, loose, weight)
    experts = [rank_routes.select(s) for s in (lane, loose)]
    short = values.copy()
    short[[a not in experts for a in rank_routes.MENU]] = values[0]
    return dict(weight=weight, blend=rank_routes.select(values), short=rank_routes.select(short),
                half=rank_routes.select(mix(lane, loose, .5)), flip=rank_routes.select(mix(loose, lane, weight)),
                low=rank_routes.select(np.minimum(lane, loose)))


class Scan(mat_shadow.Scan):
    def forecast(self, inputs):
        lane, loose = (self.experts[name](inputs) for name in mat_shadow.EXPERTS)
        self.weight = float(expit(self.evidence["grouped"]))
        return mix(lane, loose, self.weight)


def reachable(lane, loose):
    """Exact masks of checked and unchecked winners, including isolated ties."""
    # Binary64 denominators are powers of two. One scale makes every endpoint integral.
    ratios = [float(v).as_integer_ratio() for v in np.stack((lane, loose)).flat]
    scale = max(d for n, d in ratios)
    left, right = np.array([n * (scale // d) for n, d in ratios], object).reshape(2, -1, 4)
    a, b = left - left[0], right - right[0]
    cuts = {Fraction(0), Fraction(1)}

    def cross(x, y):
        if x * y < 0:
            cuts.add(Fraction(x, x - y))

    for x, y in zip(a.flat, b.flat, strict=True):
        cross(x, y)
    for i, j in combinations(range(1, len(a)), 2):
        cross(a[i, 2] - a[j, 2], b[i, 2] - b[j, 2])

    lines = [(*x, *y) for x, y in zip(a.tolist(), b.tolist(), strict=True)]
    checked = unchecked = 0
    # The mediant lies strictly between successive cuts, even when no float does.
    points = [(p.denominator - p.numerator, p.numerator) for p in sorted(cuts)]
    probes = points + [(x + u, y + v) for (x, y), (u, v) in pairwise(points)]
    for x, y in probes:
        best = top = winner = raw = 0
        for i, (c, h, k, l, d, j, m, n) in enumerate(lines):
            clean = x * k + y * m
            if clean > top:
                top, raw = clean, i
            if clean > best and x * c + y * d > 0 and x * h + y * j >= 0 and x * l + y * n >= 0:
                best, winner = clean, i
        checked |= 1 << winner
        unchecked |= 1 << raw
    return checked, unchecked


def grid_check(lane, loose, checked, unchecked):
    values = mix(lane, loose, np.linspace(0., 1., 101)[:, None, None])
    clear, hit, clean, load = np.moveaxis(values - values[:, :1], -1, 0)
    passed = (clear > 0) & (hit >= 0) & (clean > 0) & (load >= 0)
    for scores, mask in ((np.where(passed, clean, 0.), checked), (clean, unchecked)):
        if not np.all((1 << scores.argmax(axis=1)) & mask):
            raise ValueError("sampled winner outside exact set")
