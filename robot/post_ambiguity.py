"""Exp432. Which of four archived walks can be required to take the same two offsets?"""
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.sparse.csgraph import connected_components

BOUNDS = ("one", "post", "flank", "clock", "echo", "camera", "both", "history", "free")


@dataclass
class Approach:
    room: str
    flank: str
    clock: tuple
    prefix: tuple | None
    status: str
    clean: set


def overlap(choices, groups):
    """Require one winning action per component, not just per edge."""
    return all(set.intersection(*(choices[i] for i in np.flatnonzero(groups == k))) for k in np.unique(groups))


def ties(walks):
    from robot import post_pair_report

    same = {name: np.eye(len(walks), dtype=bool) for name in ("clock", "echo", "camera", "both", "history")}
    for i, j in combinations(range(len(walks)), 2):
        a, b = walks[i], walks[j]
        if a.prefix is None or b.prefix is None:
            continue
        identical = post_pair_report.same_inputs(a.prefix, b.prefix)
        if a.clock != b.clock:
            if identical:
                raise ValueError("different search clock on identical inputs")
            continue
        echo = np.max(np.abs(a.prefix[0][:, 3] - b.prefix[0][:, 3]))
        camera = np.max(np.abs(a.prefix[1][:, 4:11] - b.prefix[1][:, 4:11]))
        if not np.isfinite([echo, camera]).all():
            raise ValueError("missing range code")
        same["clock"][i, j] = True
        same["echo"][i, j] = echo < .10
        same["camera"][i, j] = camera < .10
        same["both"][i, j] = max(echo, camera) < .10
        same["history"][i, j] = identical
    # Intersect links before taking the closure. The separate graphs can connect via different walks.
    return {name: connected_components(graph, directed=False)[1] for name, graph in same.items()}


def compare(walks):
    if len(walks) != 4 or len({(w.room, w.flank) for w in walks}) != 4:
        raise ValueError("expected four different layouts")
    choices = [w.clean for w in walks]
    groups = dict(one=np.zeros(4, int), post=np.array([w.room for w in walks]),
                  flank=np.array([w.flank for w in walks]), **ties(walks), free=np.arange(4))
    solved = {name: int(overlap(choices, labels)) for name, labels in groups.items()}
    if (not solved["one"] <= min(solved.values()) <= max(solved.values()) <= solved["free"]
            or not all(solved["clock"] <= solved[k] <= solved["both"] <= solved["history"]
                       for k in ("echo", "camera"))):
        raise ValueError("inconsistent information bounds")
    pairwise = all(a & b for a, b in combinations(choices, 2))
    return dict(**solved, pairwise_only=int(pairwise and not solved["one"]),
                shared=",".join(sorted(set.intersection(*choices))))
