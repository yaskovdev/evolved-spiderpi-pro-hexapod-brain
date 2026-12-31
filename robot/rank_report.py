"""Exp360. Check the sealed decisions first, then score their complete walks, including non-departures."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from robot import early_report, early_trial, frozen_sweep_report, leg_trial, rank_choices, rank_fit, rank_trial

METRICS = frozen_sweep_report.METRICS


def checked(out, source, name, models):
    from robot import guard_report, post_pair_report, rank_routes, region_report

    histories = post_pair_report.load(source / "histories.npz")
    rows, x, scores = rank_choices.choose(histories, models)
    saved = guard_report.read(out / f"{name}-choices.tsv")
    for r, old in zip(rows, saved, strict=True):
        if {k: str(v) for k, v in r.items()} != old:
            raise ValueError("choice does not match the recorded observations")
    with np.load(out / f"{name}-scores.npz") as z:
        for field, value in dict(keys=list(histories), inputs=x, scores=scores, methods=rank_fit.METHODS,
                                 menu=rank_routes.MENU, targets=rank_routes.TARGETS).items():
            np.testing.assert_array_equal(z[field], value, err_msg=field)
    return {region_report.key(r): r for r in rows}


def assign(groups, choices, *, methods=rank_fit.METHODS):
    from robot import rank_routes

    if choices.keys() != {k for k, g in groups.items() if g["spinhold"]["bend"]}:
        raise ValueError("a decision is needed exactly at each departure")
    for key, g in groups.items():
        ref = g["spinhold"]
        r = choices.get(key)
        if r and (r["bend"] != float(ref["bend"]) or r["goal"] != int(ref["goal"])):
            raise ValueError("changed baseline proposal")
        for method in methods:
            arm = r[method] if r else "spinhold"
            if arm not in rank_routes.MENU:
                raise ValueError("unavailable path")
            g[method] = g[arm]


def rate(batch):
    """Uniform permutation across departures in one layout and sensor condition, in expectation."""
    counts = Counter(g["rank"]["arm"] for g in batch if g["spinhold"]["bend"])
    for g in batch:
        if not g["spinhold"]["bend"]:
            g["rate"] = g["spinhold"]
            continue
        g["rate"] = {k: sum(n * float(g[a][k]) for a, n in counts.items()) / counts.total() for k in METRICS}


def collect(groups, challenge):
    sets = defaultdict(list)
    for (condition, layout, _), g in groups.items():
        mode = condition.split("-")[-1]
        shape = layout.split("-")[-1]
        if challenge:
            sets[mode, "original" if shape == "pinch" else "shift"].append(g)
        else:
            for setting in (mode, "both+mixed") if mode in ("both", "mixed") else (mode,):
                for section in (shape, "all"):
                    sets[setting, section].append(g)
    for (mode, shape), batch in sets.items():
        if mode != "both+mixed" and shape != "all":
            rate(batch)
    return sets


def outcome(r):
    if int(r["touch"]):
        return "touched_hit" if int(r["hit"]) else "touched_miss"
    if int(r["hit"]):
        return "clean"
    return "safe_stop" if r["stop"] in ("near", "decline", "timeout") else "other_miss"


def trades(batch, method):
    return Counter((outcome(g["spinhold"]), outcome(g[method])) for g in batch)


def totals(batch, arm):
    return np.array([[float(g[arm][k]) for k in METRICS] for g in batch])


def shuffled(batch, weights):
    """Recompute the route frequencies within every resample, retaining matched sonar repeats."""
    cells = defaultdict(list)
    for i, g in enumerate(batch):
        ref = g["spinhold"]
        if ref["bend"]:
            cells[ref["condition"], ref["layout"].split("-")[-1]].append(i)
    result = weights @ totals(batch, "spinhold")
    for indices in cells.values():
        w = weights[:, indices]
        rows = [batch[i] for i in indices]
        chosen = np.array([g["rank"]["arm"] for g in rows])
        base = totals(rows, "spinhold")
        n = np.maximum(1., w.sum(axis=1))
        for a in np.unique(chosen):
            if a != "spinhold":
                frequency = w[:, chosen == a].sum(axis=1) / n
                result += frequency[:, None] * (w @ (totals(rows, a) - base))
    return result


def intervals(sets, arms):
    rng = np.random.default_rng(360)
    weights = {}
    for (mode, shape), batch in sets.items():
        seeds, index = np.unique([g["spinhold"]["seed"] for g in batch], return_inverse=True)
        n = len(seeds)
        if n not in weights:
            weights[n] = rng.multinomial(n, np.full(n, 1. / n), size=10000).astype(float)
        w = weights[n][:, index]
        rank = totals(batch, "rank")
        for a in arms:
            if a == "rank":
                continue
            delta = rank - totals(batch, a)
            if a == "rate":
                expected = shuffled(batch, np.ones((1, len(batch))))
                np.testing.assert_allclose(expected[0], totals(batch, a).sum(axis=0), atol=1e-10, rtol=0.)
                sample = w @ rank - shuffled(batch, w)
            else:
                sample = w @ delta
            low, high = np.percentile(sample, [2.5, 97.5], axis=0)
            for metric, net, lo, hi in zip(METRICS, delta.sum(axis=0), low, high, strict=True):
                yield dict(condition=mode, layout=shape, base=a, arm="rank", unit="seed", draws=n,
                           n=len(batch), metric=metric, net=net, low=lo, high=hi)


def summarize(sets, challenge):
    from robot import early_routes, rank_routes

    arms = (*early_trial.prior.CONTROLS, *early_routes.PATHS, *rank_fit.METHODS, "rate")
    summary, flows, coverage = [], [], []
    for (mode, shape), batch in sets.items():
        start = dict(condition=mode, layout=shape, n=len(batch))
        for a in arms:
            scores = dict(zip(METRICS, totals(batch, a).sum(axis=0), strict=True))
            summary.append(dict(**start, arm=a, **scores))
        for method in rank_fit.METHODS:
            for (before, after), count in sorted(trades(batch, method).items()):
                flows.append(dict(**start, method=method, before=before, after=after, count=count))
            coverage.append(dict(**start, method=method,
                                 departed=sum(bool(g["spinhold"]["bend"]) for g in batch),
                                 selected=sum(g[method]["arm"] != "spinhold" for g in batch),
                                 changed=None if challenge else sum(bool(g[method]["audit"]["change_tick"])
                                                                    for g in batch),
                                 possible=sum(any(int(g[a]["clean"]) for a in rank_routes.MENU) for g in batch),
                                 gained=sum(int(g[method]["clean"]) > int(g["spinhold"]["clean"]) for g in batch),
                                 lost=sum(int(g[method]["clean"]) < int(g["spinhold"]["clean"]) for g in batch)))
    return dict(summary=summary, flows=flows, coverage=coverage, intervals=list(intervals(sets, arms)))


def online(out, groups):
    from robot import guard_report, region_report

    tested = defaultdict(set)
    for row in guard_report.read(out / "online.tsv"):
        key = region_report.key(row)
        method = row["method"]
        selected = groups[key][method]
        changed = bool(selected["audit"]["change_tick"])
        if row[method] != selected["arm"] or int(row["changed"]) != changed:
            raise ValueError("online test does not match the selected walk")
        if changed:
            tested[method, key[1].split("-")[-1]].add(key[2])
    print("changed paths verified live on distinct draws:", {k: len(v) for k, v in tested.items()})


def report(directory, out):
    leg_trial.controller(directory)
    from robot import early_routes
    from robot.mat_replay import write

    models = rank_choices.predictors(out)
    for name, source in (("test", out / "test"), ("challenge", out.parent / "exp359")):
        choices = checked(out, source, name, models)
        challenge = name == "challenge"
        groups = early_report.index(source) if challenge else rank_trial.index(source, "test")
        frozen_sweep_report.join(source, groups, extras=early_routes.PATHS)
        assign(groups, choices)
        if not challenge and (out / "online.tsv").exists():
            online(out, groups)
        tables = summarize(collect(groups, challenge), challenge)
        for key, rows in tables.items():
            write(out / f"{name}-{key}.tsv", rows)
        for r in tables["summary"]:
            if challenge or r["condition"] == "both+mixed" and r["layout"] == "all":
                print(name, r["layout"], r["arm"], *(round(r[k], 2) for k in METRICS))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297")
    parser.add_argument("out", type=Path, help="exp360 alongside exp359")
    args = parser.parse_args()
    report(args.directory, args.out)
