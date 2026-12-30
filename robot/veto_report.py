"""Exp322. Change only the decision rule between the two completed exp320/321 motions."""
import argparse
from pathlib import Path

import numpy as np

from robot import bend_report, forecast_report, forecast_trial, guard_report, region_report, return_body, slide_trial
from robot import route_forecast as f
from robot.mat_replay import write

RULES = ("", "_both", "_risk", "_clean")
BASE = (*forecast_trial.CONTROLS, "simple")
SELECTORS = tuple(m + suffix for m in f.METHODS for suffix in RULES)


def choices(scores):
    if scores is None:
        return {suffix: "region" for suffix in RULES}
    touch, _, clean = scores[1] - scores[0]
    narrow = (f.narrow(scores), touch < 0. and clean > 0., touch < 0., clean > 0.)
    return {suffix: "half" if use else "region" for suffix, use in zip(RULES, narrow, strict=True)}


def departures(groups, prior, floors, path, extract):
    keys = [key for key, group in groups.items() if float(group["region"]["bend"] or 0.)]
    names = [f"{c}-{layout}-{seed}" for c, layout, seed in keys]
    if extract:
        inputs = []
        for key, name in zip(keys, names, strict=True):
            folder = floors if key[0] in slide_trial.FLOORS else prior
            ref = groups[key]["region"]
            with np.load(folder / f"{name}.npz") as z:
                pair = [f.features_at_departure(z[a + "_action"], z[a + "_signal"], z[a + "_decision"],
                                                float(ref["bend"]), int(ref["goal"])) for a in f.FIXED]
            for m in f.METHODS:
                np.testing.assert_array_equal(pair[0][m], pair[1][m], err_msg=name)
            inputs.append(pair[0])
        np.savez_compressed(path, keys=names, **{m: [x[m] for x in inputs] for m in f.METHODS})
    with np.load(path) as z:
        np.testing.assert_array_equal(z["keys"], names)
        values = {m: z[m] for m in f.METHODS}
    return {key: {m: x[i] for m, x in values.items()} for i, key in enumerate(keys)}


def limits(group):
    """Separate hindsight bounds. Avoiding the last touch and getting the last hit may conflict."""
    ref = group["region"]
    bend = float(ref["bend"] or 0.)
    options = [ref, group["half"]] if bend else [ref]
    events = [tuple(int(r[k]) for k in region_report.METRICS) for r in options]
    touch, hit, clean = zip(*events, strict=True)
    return dict(route=("bend" if bend else "straight") if ref["bend"] else "none",
                min_touch=min(touch), max_hit=max(hit), max_clean=max(clean),
                conflict=int((min(touch), max(hit), max(clean)) not in events),
                wide_only=int(clean[0] > clean[-1]), half_only=int(clean[0] < clean[-1]))


def replay(groups, features, weights, saved):
    decisions, predictions, outcomes = [], [], {}
    for key, group in groups.items():
        condition, layout, seed = key
        ref = group["region"]
        if any(int(group["still"][k]) for k in region_report.METRICS):
            raise ValueError(f"bad standing control: {key}")
        if bool(float(ref["bend"] or 0.)) != (key in features):
            raise ValueError(f"unmatched departure: {key}")
        identity = dict(condition=condition, layout=layout, seed=seed)
        selected = {"simple": "half" if abs(float(ref["bend"] or 0.)) >= .24 else "region"}
        for m in f.METHODS:
            scores = None
            if key in features:
                scores = f.predict(weights[m], features[key][m])
                for option, p in zip(f.FIXED, scores, strict=True):
                    if condition not in slide_trial.FLOORS:
                        old = saved.pop((*key, m, option))
                        np.testing.assert_allclose(p, [float(old[k]) for k in region_report.METRICS],
                                                   rtol=0., atol=1e-12, err_msg=str(key))
                    predictions.append(dict(**identity, arm=m, option=option,
                                            **dict(zip(region_report.METRICS, p, strict=True))))
            selected.update({m + suffix: a for suffix, a in choices(scores).items()})
        result = {a: group[a] for a in BASE}
        for arm, option in selected.items():
            actual = group[option]
            if arm in group:
                row = group[arm]
                if row["selected"] != option or any(row[k] != v for k, v in actual.items()
                                                     if k not in ("arm", "selected")):
                    raise ValueError(f"unreproduced {arm} on {key}")
            result[arm] = actual
        decisions.append(dict(**identity, walk=ref["walk"], bend=ref["bend"], goal=ref["goal"],
                              **selected, **limits(group)))
        outcomes[key] = result
    if saved:
        raise ValueError("unused exp320 forecast")
    return decisions, predictions, outcomes


def report(prior, floors, out, extract):
    out.mkdir(parents=True, exist_ok=True)
    groups = bend_report.index(guard_report.read(prior / "returns.tsv"), forecast_trial.batches, forecast_report.ARMS)
    old = guard_report.read(prior / "predictions.tsv")
    forecast_report.forecasts(groups, old)
    saved = {(*region_report.key(r), r["arm"], r["option"]): r for r in old}
    groups.update(bend_report.index(guard_report.read(floors / "returns.tsv"), slide_trial.batches, slide_trial.ARMS))
    features = departures(groups, prior, floors, out / "departures.npz", extract)
    with np.load(prior / "weights.npz") as z:
        decisions, predictions, outcomes = replay(groups, features, dict(z), saved)
    print(len(decisions), "starts,", len(features), "bends,", len(old), "original forecasts checked")
    sets = {}
    for r in decisions:
        condition, layout, seed = key = region_report.key(r)
        sets.setdefault((condition, layout), []).append(key)
        if condition in ("silent", "blind"):
            sets.setdefault(("stress", "all"), []).append(key)
        elif layout in return_body.TRANSFER:
            sets.setdefault((condition, "new"), []).append(key)
    batches = {k: [outcomes[i] for i in batch] for k, batch in sets.items()}
    summary, pairs = bend_report.summarize(batches, (*BASE, *SELECTORS))
    index = {region_report.key(r): r for r in decisions}
    for r in summary:
        arm = r["arm"]
        batch = [index[i] for i in sets[r["condition"], r["layout"]]]
        r["narrowed"] = sum(d["route"] == "bend" and (arm == "half" or d.get(arm) == "half") for d in batch)
        if r["layout"] == "new" and arm in (*BASE, "history", "history_both"):
            print(r["condition"], arm, r["touch"], r["hit"], r["clean"], r["narrowed"])
    ceilings = []
    for (condition, layout), keys in sets.items():
        for route in ("all", "none", "straight", "bend"):
            batch = [index[k] for k in keys if route == "all" or index[k]["route"] == route]
            if batch:
                ceilings.append(dict(condition=condition, layout=layout, route=route, n=len(batch),
                                     **{k: sum(d[k] for d in batch) for k in
                                        ("min_touch", "max_hit", "max_clean", "conflict", "wide_only", "half_only")}))
    for name, rows in (("choices", decisions), ("predictions", predictions), ("summary", summary),
                       ("pairs", pairs), ("ceilings", ceilings)):
        write(out / f"{name}.tsv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prior", type=Path, help="exp320")
    parser.add_argument("floors", type=Path, help="exp321")
    parser.add_argument("out", type=Path)
    parser.add_argument("--extract", action="store_true", help="recover inputs from both original gait histories")
    args = parser.parse_args()
    report(args.prior, args.floors, args.out, args.extract)
