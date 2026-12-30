"""Exp336. Score the selected complete motion. Resample both placements of a draw together."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from robot import bend_report, guard_report, region_report, width_pair, width_pair_data as data
from robot import width_pair_trial as trial
from robot.mat_replay import write

METHODS = tuple(width_pair.FEATURES)
ARMS = (*trial.CONTROLS, "wide", "residual", *METHODS)
METRICS = (*region_report.METRICS, "contact_s")
CONTRASTS = tuple(("pair", b) for b in ("region", "wide", "residual", "echo", "proposal"))


def check_starts(patch, groups):
    old = {(*region_report.key(r), r["arm"]): r for r in guard_report.read(patch / "returns.tsv")}
    for key, group in groups.items():
        condition, layout, seed = key
        if layout == "patch":
            for a in trial.CONTROLS:
                r = old[*key, a]
                if any(r[k] != group[a][k] for k in r.keys() & group[a].keys()):
                    raise ValueError(f"changed Patch control: {a} {seed}")
        else:
            ref = groups["drag-ordinary", "rail", seed]["region"]
            if any(ref[k] != group["region"][k] for k in ("heading", "distance", "masked", "ghost", "offset")):
                raise ValueError(f"unpaired conditions on {key}")


def fit(train):
    with np.load(train / "training.npz") as z:
        seeds, x, y = z["seeds"], z["x"], z["delta"]
    if (len(set(seeds)) != len(seeds) or not np.all((trial.TRAIN <= seeds) & (seeds < trial.TRAIN + trial.NTRAIN))
            or x.shape != (len(seeds), width_pair.FEATURES["pair"]) or y.shape != (len(seeds), 3)):
        raise ValueError("unexpected or non-training examples")
    return {m: width_pair.Predictor(x, y, m) for m in METHODS}


def select(g, history, x, models, verify):
    base = g["region"]
    other = "residual" if "residual" in g else "region"
    wide = "region" if x is not None else other
    info = dict(eligible=int(x is not None), wide=wide, residual=other)
    for method, model in models.items():
        change = model(x[None])[0] if x is not None else None
        source = other if change is not None and width_pair.narrow(change) else wide
        if verify and history is not None:
            scan, bend = data.replay(history, model)
            if scan.goal != int(base["goal"]) or bend != float(g[source]["bend"]):
                raise ValueError(f"wrong walk for {method}")
            np.testing.assert_array_equal(scan.change, change)
        info[method] = source
        for j, name in enumerate(region_report.METRICS):
            info[f"{method}_{name}"] = None if change is None else change[j]
    choices = {a: g[info.get(a, a)] for a in ARMS}
    return info, choices


def opportunities(batch):
    result = defaultdict(int)
    for g in batch:
        w, h = g["wide"], g["residual"]
        a, b = int(w["clean"]), int(h["clean"])
        result[("neither", "half_only", "wide_only", "both")[2 * a + b]] += 1
        result["different"] += w["bend"] != h["bend"]
        for m in METHODS:
            result[m + "_half"] += g[m]["bend"] != w["bend"]
            result[m + "_gained"] += int(g[m]["clean"]) > a
            result[m + "_lost"] += int(g[m]["clean"]) < a
    return {k: result[k] for k in ("different", "neither", "half_only", "wide_only", "both",
                                   *(m + suffix for m in METHODS for suffix in ("_half", "_gained", "_lost")))}


def intervals(sets, *, seed=336, contrasts=CONTRASTS, metrics=METRICS, patch_units=("seed", "walk")):
    rng = np.random.default_rng(seed)
    weights = {}
    for (condition, layout), batch in sets.items():
        for unit in patch_units if layout == "patch" else ("seed",):
            ids = sorted({g["region"][unit] for g in batch})
            n = len(ids)
            if n not in weights:
                weights[n] = rng.multinomial(n, np.full(n, 1. / n), size=10000).astype(float)
            index = {k: j for j, k in enumerate(ids)}
            for arm, base in contrasts:
                delta = np.zeros((n, len(metrics)))
                for g in batch:
                    delta[index[g["region"][unit]]] += [float(g[arm][k]) - float(g[base][k]) for k in metrics]
                low, high = np.percentile(weights[n] @ delta, [2.5, 97.5], axis=0)
                for j, metric in enumerate(metrics):
                    yield dict(condition=condition, layout=layout, base=base, arm=arm, unit=unit, draws=n,
                               n=len(batch), metric=metric, net=delta[:, j].sum(), low=low[j], high=high[j])


def report(train, patch, out, verify):
    models = fit(train)
    groups = data.index(out, False)
    check_starts(patch, groups)
    sets, choices = defaultdict(list), []
    for key, history, x in data.decisions(out, groups, verify):
        condition, layout, seed = key
        info, g = select(groups[key], history, x, models, verify)
        choices.append(dict(condition=condition, layout=layout, seed=seed, walk=g["region"]["walk"], **info))
        sets[condition, layout].append(g)
        if layout != "patch":
            sets[condition, "all"].append(g)
    summary, pairs = bend_report.summarize(sets, ARMS)
    counts = [dict(condition=c, layout=layout, n=len(b), **opportunities(b)) for (c, layout), b in sets.items()]
    for name, rows in (("choices", choices), ("summary", summary), ("pairs", pairs), ("options", counts),
                       ("intervals", list(intervals(sets)))):
        write(out / f"{name}.tsv", rows)
    for r in summary:
        if r["layout"] in ("all", "patch"):
            print(*(r[k] for k in ("condition", "arm", "touch", "hit", "clean")), round(r["contact_s"], 2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("patch", type=Path, help="exp315 controls")
    parser.add_argument("out", type=Path)
    parser.add_argument("--audit", action="store_true", help="rescore all walks and replay each selector live")
    args = parser.parse_args()
    report(args.train, args.patch, args.out, args.audit)
