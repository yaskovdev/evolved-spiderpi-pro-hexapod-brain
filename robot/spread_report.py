"""Exp375. Score a veto against keeping just as many changes independently of the readings."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from robot import decoy_trial, frozen_sweep_report, leg_trial, rank_fit, rank_report, rank_trial
from robot import spread_choices as choices

METHODS = (*rank_fit.METHODS, *choices.VETOES)
ARMS = (*decoy_trial.CONTROLS, *METHODS)
METRICS = rank_report.METRICS


def checked(out, pilot):
    from robot import guard_report, region_report

    root = out.parent
    prefixes = choices.histories(root, pilot)
    predictors = choices.models(root)
    rows, _ = choices.choose(prefixes, predictors)
    for name, expected in (("choices", rows), ("online", [rows[i] for i in choices.examples(rows)])):
        path = out / f"{name}.tsv"
        if expected or path.exists():
            recorded = guard_report.read(path)
            if recorded != [{k: str(v) for k, v in r.items()} for r in expected]:
                raise ValueError(f"{name} does not reproduce")
    index = {region_report.key(r): r for r in rows}
    if not pilot:
        source = root / "exp360"
        original = rank_report.checked(source, source / "test", "test", predictors)
        if original.keys() != {k for k in index if not decoy_trial.alternatives(k)}:
            raise ValueError("different exp360 departures")
        for k, old in original.items():
            if any(index[k][a] != value for a, value in old.items()):
                raise ValueError("changed exp360 predictions")
    return prefixes, index


def walks(root, pilot, selected, rules):
    test, rooms = choices.sources(root, pilot)
    groups = rank_trial.index(test, "pilot" if pilot else "test")
    twins = decoy_trial.index(rooms, pilot)
    for path, batch in ((test, groups), (rooms, twins)):
        frozen_sweep_report.join(path, batch, extras=())
    groups = {k: g for k, g in groups.items() if not k[1].endswith("scatter")}
    groups.update({k: g for k, g in twins.items() if decoy_trial.alternatives(k)})
    rank_report.assign(groups, selected)
    for key, g in groups.items():
        for rule in rules:
            g[rule] = g[selected[key][rule]] if key in selected else g["spinhold"]
    return groups


def collect(out, pilot):
    prefixes, selected = checked(out, pilot)
    return walks(out.parent, pilot, selected, choices.VETOES), prefixes


def cells(groups):
    sets = defaultdict(list)
    for (condition, layout, _), g in groups.items():
        mode, family = condition.split("-")[-1], layout.split("-")[-1]
        for setting in (mode, "both+mixed") if mode in ("both", "mixed") else (mode,):
            sets[setting, family].append(g)
            if family != "twin":
                sets[setting, "test"].append(g)
    return sets


def retained(batch, weights):
    proposed = np.array([g["rank"]["arm"] != "spinhold" for g in batch])
    accepted = np.array([g["spread"]["arm"] != "spinhold" for g in batch])
    if np.any(accepted & ~proposed):
        raise ValueError("accepted without a proposal")
    return (weights @ accepted) / np.maximum(1., weights @ proposed)


def thin(batch, weights):
    strata = defaultdict(list)
    for i, g in enumerate(batch):
        r = g["spinhold"]
        strata[r["condition"], r["layout"].split("-")[-1]].append(i)
    base = rank_report.totals(batch, "spinhold")
    delta = rank_report.totals(batch, "rank") - base
    result = weights @ base
    for ids in strata.values():
        w = weights[:, ids]
        rate = retained([batch[i] for i in ids], w)
        result += rate[:, None] * (w @ delta[ids])
    return result


def estimates(sets, *, seed=375, arms=ARMS, target="spread", include_thin=True):
    rng = np.random.default_rng(seed)
    draws = {}
    for (mode, family), batch in sets.items():
        seeds, index = np.unique([g["spinhold"]["seed"] for g in batch], return_inverse=True)
        n = len(seeds)
        if n not in draws:
            draws[n] = rng.multinomial(n, np.full(n, 1. / n), size=10000).astype(float)
        w = np.vstack((np.ones(n), draws[n]))[:, index]
        scores = {a: w @ rank_report.totals(batch, a) for a in arms}
        if include_thin:
            scores["thin"] = thin(batch, w)
        info = dict(mode=mode, family=family, draws=n, n=len(batch))
        for a, sample in scores.items():
            fields = dict(**info, arm=a)
            yield "summary", dict(**fields, **dict(zip(METRICS, sample[0], strict=True)))
            if a != target:
                diff = scores[target] - sample
                low, high = np.percentile(diff[1:], [2.5, 97.5], axis=0)
                for j, metric in enumerate(METRICS):
                    yield "intervals", dict(**info, arm=target, base=a, metric=metric,
                                            net=diff[0, j], low=low[j], high=high[j])


def transitions(sets, methods=METHODS):
    for (mode, family), batch in sets.items():
        for method in methods:
            info = dict(mode=mode, family=family, arm=method, n=len(batch))
            yield "coverage", dict(**info, departures=sum(bool(g["spinhold"]["bend"]) for g in batch),
                                    selected=sum(g[method]["arm"] != "spinhold" for g in batch),
                                    changed=sum(bool(g[method]["audit"]["change_tick"]) for g in batch))
            for base in ("spinhold", "rank") if method in choices.VETOES else ("spinhold",):
                counts = Counter((rank_report.outcome(g[base]), rank_report.outcome(g[method])) for g in batch)
                for (before, after), count in sorted(counts.items()):
                    yield "flows", dict(**info, base=base, before=before, after=after, count=count)


def paired(groups, prefixes, methods=METHODS):
    from robot import decoy_report, early_routes, post_pair_report

    for condition, layout, seed in groups:
        if layout != "left-twin":
            continue
        keys = [(condition, f"{s}-twin", seed) for s in decoy_trial.SIDES]
        a, b = (groups[k] for k in keys)
        same = all(k in prefixes for k in keys) and post_pair_report.same_inputs(*(prefixes[k] for k in keys))
        common = decoy_report.compare(a, b, early_routes.PATHS, same)
        if same and any(a[m]["arm"] != b[m]["arm"] for m in methods):
            raise ValueError("a choice depended on which post was real")
        row = dict(mode=condition.split("-")[-1], seed=seed, same=int(same), common=common["shared"])
        for arm in (*decoy_trial.CONTROLS, *methods):
            row[arm] = int(a[arm]["clean"]) * int(b[arm]["clean"])
        yield row, a, b


def pair_scores(cases, draw):
    rows, left, right = zip(*cases, strict=True)
    same = np.array([r["same"] for r in rows])
    p = retained([*left, *right], np.hstack((draw, draw)))[:, None]
    data = {a: np.array([r[a] for r in rows]) for a in ARMS}

    def success(side):
        base = np.array([int(g["spinhold"]["clean"]) for g in side])
        rank = np.array([int(g["rank"]["clean"]) for g in side])
        return (1. - p) * base + p * rank

    # A random veto uses one coin on identical inputs, independent coins on different inputs.
    shared = (1. - p) * data["spinhold"] + p * data["rank"]
    data["thin"] = np.where(same, shared, success(left) * success(right))
    yield from joint(rows, draw, data, "spread")


def joint(rows, draw, data, target):
    same = np.array([r["same"] for r in rows])
    possible = np.array([r["common"] for r in rows])
    for subset, keep in (("all", np.ones_like(same)), ("same", same)):
        weights = draw * keep
        reference = weights @ data[target]
        for a, values in data.items():
            score = (weights * values).sum(axis=1)
            delta = reference - score
            low, high = np.percentile(delta[1:], [2.5, 97.5])
            yield dict(mode=rows[0]["mode"], subset=subset, n=keep.sum(), arm=a, common=possible @ keep,
                       both_clean=score[0], missed_common=((1. - values) * weights * possible)[0].sum(),
                       **{f"{target}_minus_arm": delta[0]}, low=low, high=high)


def report(directory, out, pilot):
    leg_trial.controller(directory)
    from robot.mat_replay import write

    groups, prefixes = collect(out, pilot)
    sets = cells(groups)
    tables = defaultdict(list)
    for generate in (estimates, transitions):
        for name, row in generate(sets):
            tables[name].append(row)
    cases = list(paired(groups, prefixes))
    tables["pairs"] = [r for r, _, _ in cases]
    for mode in decoy_trial.MODES:
        block = [c for c in cases if c[0]["mode"] == mode]
        n = len(block)
        weights = np.random.default_rng(375).multinomial(n, np.full(n, 1. / n), size=10000)
        tables["joint"].extend(pair_scores(block, np.vstack((np.ones(n), weights))))
    for name, rows in tables.items():
        write(out / f"{name}.tsv", rows)
    for row in tables["summary"]:
        if (row["mode"], row["family"]) in (("both+mixed", "test"), ("silent", "twin")):
            print(row["family"], row["arm"], *(round(row[m], 2) for m in METRICS))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    report(args.directory, args.out, args.pilot)
