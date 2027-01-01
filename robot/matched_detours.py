"""Exp433. Fit outcomes and their differences, but predict from one departure alone."""
from collections import defaultdict

import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist

METHODS = ("motion", "echo", "camera", "matched", "broken", "rows", "constant")


def features(clock, prefix):
    side, start, leave = clock
    reports, views, actions = prefix
    if (len(views) < 5 or len(reports) < 25 or views[-1, 0] != int(leave)
            or len(actions) != int(leave) or int(start or 0) >= int(leave)):
        raise ValueError("incomplete departure scan")
    yaw, sonar = reports[-25:, 2:4].T
    walls = views[-5:, 4:11].ravel()
    motion = np.r_[side or 0, int(start or 0), int(leave), views[-1, 11:13], yaw - yaw[-1]]
    echo = np.r_[sonar, (sonar > 0.) & (sonar < 4.)]
    camera = np.r_[walls, (walls > 0.) & (walls < 2.)]
    if not np.isfinite(np.concatenate((motion, echo, camera))).all():
        raise ValueError("missing reading or final mat fix")
    return motion, echo, camera


def matches(keys, *, broken=False):
    lookup = {key: i for i, key in enumerate(keys)}
    if len(lookup) != len(keys):
        raise ValueError("duplicate departure")
    groups = defaultdict(list)
    for (room, layout, seed), i in lookup.items():
        other = "centre", layout, seed
        if room == "gate" and other in lookup:
            groups[layout].append((seed, i, lookup[other]))
    pairs = []
    for group in groups.values():
        if broken and len(group) < 2:
            raise ValueError("cannot rotate a single matched draw")
        _, gate, centre = zip(*sorted(group))
        if broken:
            centre = centre[1:] + centre[:1]
        pairs.extend(zip(gate, centre, strict=True))
    return np.asarray(pairs, dtype=int).reshape(-1, 2)


def distances(train, test):
    mean, scale = train.mean(axis=0), train.std(axis=0)
    scale[np.ptp(train, axis=0) == 0.] = 1.
    scale *= np.sqrt(train.shape[1])
    x, z = (train - mean) / scale, (test - mean) / scale
    return cdist(x, x, "sqeuclidean"), cdist(z, x, "sqeuclidean")


def predict(kernel, cross, y, pairs, *, audit=False):
    n = len(y)
    if (pairs.shape != (len(pairs), 2) or np.unique(pairs).size != pairs.size
            or np.any((pairs < 0) | (pairs >= n))):
        raise ValueError("expected disjoint training pairs")
    scale = 1 + 2 * len(pairs) / n
    # Inverse of I + D.T @ D for disjoint pairs: subtract one third of each difference block.
    inverse = np.eye(n)
    i, j = pairs.T
    inverse[i, i] = inverse[j, j] = 2 / 3
    inverse[i, j] = inverse[j, i] = 1 / 3
    result = cross @ solve(kernel + scale * inverse, y, assume_a="pos")
    if audit:
        rows = np.eye(n)
        design = np.vstack((rows, rows[i] - rows[j]))
        system = design @ kernel @ design.T + scale * np.eye(len(design))
        explicit = cross @ design.T @ np.linalg.solve(system, design @ y)
        np.testing.assert_allclose(result, explicit, atol=1e-10, rtol=0.)
        np.testing.assert_array_equal(winner(result), winner(explicit))
    return result


def winner(scores):
    return np.round(scores, 12).argmax(axis=-1)


def fit(keys, observations, y, held):
    same = matches(keys)
    broken = matches(keys, broken=True)
    empty = np.empty((0, 2), int)
    blocks = [distances(np.stack(train), np.stack(test)) for train, test in
              zip(zip(*observations, strict=True), zip(*held, strict=True), strict=True)]
    scores = {}
    for name, indices in (("motion", (0,)), ("echo", (0, 1)), ("camera", (0, 2)), ("matched", (0, 1, 2))):
        kernel, cross = (np.exp(-.5 * sum(blocks[b][k] for b in indices)) for k in (0, 1))
        scores[name] = predict(kernel, cross, y, same, audit=name == "matched")
        if name == "matched":
            scores["broken"] = predict(kernel, cross, y, broken)
            scores["rows"] = predict(kernel, cross, y, empty)
    scores["constant"] = np.broadcast_to(y.mean(axis=0), (len(held), y.shape[1]))
    return np.stack([scores[name] for name in METHODS], axis=1), len(same)
