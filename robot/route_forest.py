"""Exp431. Partition on one set of draws and pool the complete route outcomes of the other."""
from dataclasses import dataclass

import numpy as np

from robot import paired_question as policy

METHODS = ("forest", "vote", "solo", "plan")
TREES, DEPTH = 128, 3
PLAN = policy.QUESTIONS.index("echo_0")


def examples(menus):
    clean, touch, duration = menus.outcomes.transpose(3, 0, 1, 2)
    departed = np.isfinite(menus.observed[..., 0])
    if not np.isfinite(menus.observed[departed]).all() or clean[~departed].any():
        raise ValueError("invalid observation or clean hit without a departure")
    # A partner that never left still counts against this request's joint success.
    scores = np.stack((clean * clean[:, ::-1], -touch, clean, -duration), axis=-1)
    return np.broadcast_to(menus.draws[:, None], departed.shape)[departed], menus.observed[departed], scores[departed]


def partitions(draws):
    rng = np.random.default_rng(431)
    ids = np.unique(draws)
    for _ in range(TREES):
        yield np.split(rng.permutation(ids), 2)


def best(values):
    return np.lexsort(-np.moveaxis(values[..., ::-1], -1, 0))[..., 0]


def split(ids, x, scores, grow, estimate):
    total = scores[grow].sum(axis=0)
    high = tuple(total[best(total)])
    choice = None
    cuts = np.quantile(x[grow], [0., .25, .5, .75], axis=0, method="lower")
    for feature, column in enumerate(cuts.T):
        for cut in np.unique(column):
            yes = x[:, feature] <= cut
            left, right = grow[yes[grow]], grow[~yes[grow]]
            if min(len(np.unique(ids[left])), len(np.unique(ids[right]))) < 8:
                continue
            a, b = estimate[yes[estimate]], estimate[~yes[estimate]]
            if min(len(np.unique(ids[a])), len(np.unique(ids[b]))) < 4:
                continue
            first = scores[left].sum(axis=0)
            second = total - first
            value = tuple(first[best(first)] + second[best(second)])
            if value > high:
                high, choice = value, (feature, cut, (left, a), (right, b))
    return choice


@dataclass
class Forest:
    feature: np.ndarray
    cut: np.ndarray
    size: np.ndarray
    totals: np.ndarray

    def leaves(self, x):
        trees = np.arange(len(self.feature))
        nodes = np.zeros(len(trees), dtype=int)
        for _ in range(DEPTH):
            columns = self.feature[trees, nodes]
            go = columns >= 0
            right = x[columns[go]] > self.cut[trees[go], nodes[go]]
            nodes[go] = 2 * nodes[go] + 1 + right
        counts = self.size[trees, nodes]
        if np.any(counts <= 0):
            raise ValueError("no estimation examples in a reached leaf")
        return self.totals[trees, nodes], counts

    def decisions(self, x):
        totals, counts = self.leaves(x)
        mean = np.round((totals / counts[:, None, None]).mean(axis=0), 12)
        votes = np.bincount(best(totals), minlength=len(policy.ROUTES))
        return int(best(mean)), int(votes.argmax()), int(best(mean[:, [2, 1, 3]])), votes


def fit(menus, width):
    ids, x, scores = examples(menus)
    shape = (TREES, 2 ** (DEPTH + 1) - 1)
    forest = Forest(np.full(shape, -1, dtype=np.int16), np.zeros(shape), np.zeros(shape, dtype=np.int32),
                    np.zeros((*shape, *scores.shape[1:]), dtype=np.int64))

    def grow_node(tree, node, grow, estimate):
        split_at = None
        if 2 * node + 1 < shape[1]:
            split_at = split(ids, x[:, :width], scores, grow, estimate)
        if split_at is None:
            forest.size[tree, node] = len(estimate)
            forest.totals[tree, node] = scores[estimate].sum(axis=0)
        else:
            column, cut, left, right = split_at
            forest.feature[tree, node] = column
            forest.cut[tree, node] = cut
            grow_node(tree, 2 * node + 1, *left)
            grow_node(tree, 2 * node + 2, *right)

    for tree, (grow, estimate) in enumerate(partitions(menus.draws)):
        grow_node(tree, 0, np.flatnonzero(np.isin(ids, grow)), np.flatnonzero(np.isin(ids, estimate)))
    return forest


@dataclass(frozen=True, eq=False)
class Rule:
    method: str
    forest: Forest
    search = "retry"
    question = ""

    def decide(self, x):
        pooled, vote, solo, _ = self.forest.decisions(x)
        index = {"forest": pooled, "vote": vote, "solo": solo, "plan": pooled}[self.method]
        return None, policy.ROUTES[index]
