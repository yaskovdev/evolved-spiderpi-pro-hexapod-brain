"""Exp430. Search over both leaf actions together, including pairs that take different branches."""
from dataclasses import dataclass

import numpy as np

from robot import paired_question as policy


@dataclass
class Menus:
    draws: np.ndarray
    observed: np.ndarray
    outcomes: np.ndarray

    def splits(self):
        yield "", None, np.ones(self.observed.shape[:2], dtype=bool)
        departed = np.isfinite(self.observed[:, :, 0])
        if not departed.any():
            return
        for i, name in enumerate(policy.QUESTIONS):
            x = self.observed[:, :, i]
            cuts = np.quantile(x[departed], [0, .25, .5, .75], method="lower")
            for cut in np.unique(cuts):
                yes = x <= cut
                if all(len(np.unique(self.draws[b.any(axis=1)])) >= 16 for b in (yes, departed & ~yes)):
                    yield name, float(cut), yes

    def scores(self, yes):
        """Rows are the true action and columns the false action. Count each walk once."""
        total = self.outcomes[yes].sum(axis=0)[:, None] + self.outcomes[~yes].sum(axis=0)[None, :]
        clean = self.outcomes[..., 0]
        left, right = yes.T
        together = clean[:, 0] * clean[:, 1]
        pairs = together[left & right].sum(axis=0)[:, None] + together[~left & ~right].sum(axis=0)[None, :]
        # Opposite answers couple the two leaves, in both possible orders.
        lr, rl = left & ~right, right & ~left
        pairs += clean[lr, 0].T @ clean[lr, 1] + clean[rl, 1].T @ clean[rl, 0]
        return np.stack((pairs, -total[..., 1], total[..., 0], -total[..., 2]), axis=-1)


def best(search, question, cut, scores, fields):
    candidates = scores if question else scores[:, :1]
    rows = candidates.reshape(-1, 4)[:, fields]
    winner = np.lexsort(-rows.T[::-1])[0]
    i, j = divmod(winner, candidates.shape[1])
    rule = policy.Rule(search, question, cut, policy.ROUTES[i], policy.ROUTES[j] if question else "")
    return tuple(rows[winner]), rule


def fit(training):
    results = []
    for search, menus in training.items():
        for question, cut, yes in menus.splits():
            scores = menus.scores(yes)
            pair = best(search, question, cut, scores, (0, 1, 2, 3))
            point = best(search, question, cut, scores, (2, 1, 3))
            results.append((pair, point))
    # max keeps the first registered candidate on ties.
    (_, pair), (_, same) = max(results, key=lambda r: r[0][0])
    _, point = max((b for _, b in results), key=lambda b: b[0])
    _, flat = max((a for a, _ in results if not a[1].question), key=lambda a: a[0])
    clock = [a for a, _ in results if a[1].search == pair.search and a[1].question in ("", *policy.CLOCK)]
    return dict(pair=pair, point=point, flat=flat, clock=max(clock, key=lambda a: a[0])[1], same=same)
