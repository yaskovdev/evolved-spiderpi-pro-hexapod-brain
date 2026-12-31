"""Exp416. Evaluate the locked forecasts on the same fixed alternatives as exp415."""
from collections import defaultdict

import numpy as np

from robot import clearance_fit, swept_pairs, swept_report


def measure(row, paths, scores, positive, reported, surveyed):
    clean, posts, walls = swept_pairs.flags(paths)
    result = dict(row, clean=clean.sum(), post=posts.sum(), wall=walls.sum(), pairs=clean.sum() * posts.sum())
    if paths:
        clear, _, success, _ = np.moveaxis(scores[:, 1:], -1, 0)
        order = swept_pairs.fraction(clear, clean, posts)
        contact_error = ((1 - clear - (posts | walls))**2).mean(axis=1)
        clean_error = ((success - clean)**2).mean(axis=1)
    for i, name in enumerate(clearance_fit.METHODS):
        result[f"rank_{name}"] = order[i] if paths and order is not None else None
        result[f"contact_{name}"] = contact_error[i] if paths else None
        result[f"clean_{name}"] = clean_error[i] if paths else None
    for name in ("bands", "shuffle", "line"):
        result[f"gap_{name}"] = None
    if paths and surveyed is not None:
        estimates = np.vstack((positive[:, 1:], reported > 0.))
        errors = ((estimates - (surveyed > 0.))**2).mean(axis=1)
        result.update(zip(("gap_bands", "gap_shuffle", "gap_line"), errors, strict=True))
    return result


def records(root, runs, sets, originals, transfer):
    from robot import early_routes, guard_report, rank_routes, region_report, swept_clearance

    previous = root / "exp415"
    observed, surveys = {}, {}
    i = swept_clearance.METHODS.index("line")
    for name, (histories, _, _, _) in runs.items():
        if name == "old":
            continue
        surveys[name] = swept_pairs.surveyed(previous, name, histories)
        with np.load(previous / f"{name}.npz") as z:
            np.testing.assert_array_equal(z["keys"], list(histories))
            np.testing.assert_array_equal(z["methods"], swept_clearance.METHODS)
            np.testing.assert_array_equal(z["menu"], rank_routes.MENU[1:])
            observed[name] = dict(zip(histories, z["gaps"][:, i], strict=True))
    menus = swept_report.menus(sets, originals)
    for (source, key, row, paths), old in zip(menus, guard_report.read(previous / "pairs.tsv"), strict=True):
        if bool(paths) != (key in surveys[source]):
            raise ValueError("different survey population")
        scores, positive = runs[source][2:]
        truth = surveys[source][key][i] if paths else None
        result = measure(row, paths, scores.get(key), positive.get(key), observed[source].get(key), truth)
        if any(str(result[k]) != old[k] for k in (*row, "clean", "post", "wall", "pairs")):
            raise ValueError("different informative menu")
        yield result
    for (condition, subset), batch in transfer.items():
        if subset != "all":
            continue
        for group in batch:
            key = region_report.key(group["spinhold"])
            active = bool(group["spinhold"]["bend"])
            row = dict(condition=condition, room="old", search="spinhold", layout=key[1], seed=key[2],
                       step=0, departure=int(active))
            paths = [group[a] for a in early_routes.PATHS] if active else []
            yield measure(row, paths, runs["old"][2].get(key), None, None, None)


def summarize(rows, *, seed=416, primary="bands", forecasts=clearance_fit.METHODS,
              metrics=("rank", "contact", "clean", "gap")):
    groups = defaultdict(list)
    for row in rows:
        groups[row["condition"], row["room"], row["search"]].append(row)
    rng = np.random.default_rng(seed)
    for (condition, room, search), batch in groups.items():
        seeds = sorted({r["seed"] for r in batch})
        n = len(seeds)
        if len(batch) != 256 or n != (256 if room == "old" else 128):
            raise ValueError("incomplete draw set")
        index = {s: j for j, s in enumerate(seeds)}
        weights = rng.multinomial(n, np.full(n, 1 / n), size=10000).astype(float)
        for metric in metrics:
            if metric == "gap" and room == "old":
                continue
            methods = ("bands", "shuffle", "line") if metric == "gap" else forecasts
            values = np.zeros((n, len(methods)))
            counts = np.zeros(n)
            for r in batch:
                if r["pairs" if metric == "rank" else "departure"]:
                    j = index[r["seed"]]
                    values[j] += [r[f"{metric}_{name}"] for name in methods]
                    counts[j] += 1
            totals = dict(zip(methods, values.T, strict=True))
            for other in methods:
                if other != primary:
                    totals[f"{primary}-{other}"] = totals[primary] - totals[other]
            denom = weights @ counts
            if not denom.all():
                raise ValueError("empty bootstrap draw")
            for method, v in totals.items():
                low, high = np.percentile((weights @ v) / denom, [2.5, 97.5])
                pairs = dict(pairs=sum(r["pairs"] for r in batch)) if "pairs" in batch[0] else {}
                yield dict(condition=condition, room=room, search=search, metric=metric, method=method,
                           starts=len(batch), draws=n, menus=int(counts.sum()), contributing=np.count_nonzero(counts),
                           **pairs, mean=v.sum() / counts.sum(), low=low, high=high)
