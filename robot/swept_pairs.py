"""Exp415. One clean-vs-contact ranking score per informative departure, with draw-level intervals."""
from collections import defaultdict
from itertools import product

import numpy as np


def fraction(scores, clean, contact):
    if not clean.any() or not contact.any():
        return None
    left, right = scores[..., clean, None], scores[..., None, contact]
    return ((left > right) + .5 * (left == right)).mean(axis=(-2, -1))


def flags(paths):
    clean = np.array([int(r["clean"]) for r in paths], bool)
    posts = np.array([r["obstacle"].startswith("leg") for r in paths], bool)
    walls = np.array([int(r["touch"]) for r in paths], bool) & ~posts
    if (clean & (posts | walls)).any():
        raise ValueError("contact counted as clean")
    return clean, posts, walls


def compare(row, paths, observed, survey):
    from robot import swept_clearance

    clean, posts, walls = flags(paths)
    scores = fraction(np.stack((observed, survey)), clean, posts) if paths else None
    result = dict(row, clean=clean.sum(), post=posts.sum(), wall=walls.sum(),
                  pairs=clean.sum() * posts.sum())
    for i, source in enumerate(("reported", "survey")):
        for j, method in enumerate(swept_clearance.METHODS):
            result[source + "_" + method] = None if scores is None else scores[i, j]
    return result


def surveyed(out, name, keys):
    from robot import rank_routes, swept_clearance

    with np.load(out / f"{name}-survey.npz") as z:
        np.testing.assert_array_equal(z["keys"], list(keys))
        np.testing.assert_array_equal(z["methods"], swept_clearance.METHODS)
        np.testing.assert_array_equal(z["menu"], rank_routes.MENU[1:])
        gaps = z["gaps"]
        if not np.isfinite(gaps).all():
            raise ValueError("invalid surveyed gap")
    return dict(zip(keys, gaps, strict=True))


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["condition"], r["room"], r["search"]].append(r)
    rng = np.random.default_rng(415)
    for (condition, room, search), group in groups.items():
        seeds = sorted({r["seed"] for r in group})
        index = {s: i for i, s in enumerate(seeds)}
        if len(seeds) != 128 or len(group) != 256:
            raise ValueError("incomplete draw set")
        columns = [key for key in group[0] if key.startswith(("reported_", "survey_"))]
        values = np.zeros((len(seeds), len(columns)))
        counts = np.zeros(len(seeds))
        for r in group:
            if r["pairs"]:
                j = index[r["seed"]]
                values[j] += [r[k] for k in columns]
                counts[j] += 1
        if not counts.any():
            raise ValueError("no informative departures")
        stats = dict(zip(columns, values.T, strict=True))
        for source, (a, b) in product(("reported", "survey"), (("parts", "line"), ("parts", "follow"),
                                                               ("follow", "line"))):
            stats[f"{source}_{a}-{b}"] = stats[f"{source}_{a}"] - stats[f"{source}_{b}"]
        for method in ("line", "follow", "parts"):
            stats[f"survey-reported_{method}"] = stats[f"survey_{method}"] - stats[f"reported_{method}"]
        weights = rng.multinomial(len(seeds), np.full(len(seeds), 1 / len(seeds)), 10000)
        n = weights @ counts
        if not n.all():
            raise ValueError("empty bootstrap sample")
        for metric, total in stats.items():
            low, high = np.percentile((weights @ total) / n, [2.5, 97.5])
            yield dict(condition=condition, room=room, search=search, starts=len(group), draws=len(seeds),
                       departures=sum(r["departure"] for r in group), informative=int(counts.sum()),
                       contributing_draws=np.count_nonzero(counts), pairs=sum(r["pairs"] for r in group),
                       walls=sum(r["wall"] for r in group), metric=metric, mean=total.sum() / counts.sum(),
                       low=low, high=high)
