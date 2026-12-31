"""Exp409. Compare the same recommendation and a new one after moving a gate post."""
import argparse
from collections import defaultdict
from itertools import product
from operator import getitem
from pathlib import Path

import numpy as np

from robot import clutter_report, early_report, family_report, flank_report, flank_trial as gate
from robot import frozen_sweep_report, lane_fit, leg_trial, midpost_trial, rank_report, shared_report, shared_trial
from robot import twin_report

PRIMARY = "lanepair"
ARMS = (*twin_report.BASES, *lane_fit.METHODS, "straight", "carry")
CONTRASTS = [(PRIMARY, a) for a in ARMS if a != PRIMARY]


def carry(original, centre):
    """Retain only the selector label. A default label uses the new room's bend."""
    if not original["spinhold"]["bend"] or not centre["spinhold"]["bend"]:
        return centre["spinhold"]
    return centre[original[PRIMARY]["arm"]]


def menus(source, draw, decisions, *, methods=lane_fit.METHODS):
    from robot import early_routes

    groups = early_report.index(source, schedule=shared_trial.keys, draw=draw)
    frozen_sweep_report.join(source, groups, extras=early_routes.PATHS)
    rank_report.assign(groups, decisions, methods=methods)
    return groups


def inputs(path, decisions):
    with np.load(path) as z:
        return dict(zip(decisions, z["inputs"], strict=True))


def pairs(original, centre, histories, features, paths):
    from robot import post_pair_report

    for key, b in centre.items():
        a = original[key]
        condition, layout, seed = key
        for field in ("heading", "distance", "masked", "hidden", "ghost", "walk"):
            if a["spinhold"][field] != b["spinhold"][field]:
                raise ValueError(f"changed {field} on {key}")
        depart = [key in h for h in histories]
        same = all(depart) and post_pair_report.same_inputs(*(h[key] for h in histories))
        equal = all(depart) and np.array_equal(*(x[key] for x in features))
        if (same and not equal) or (equal and any(a[m]["arm"] != b[m]["arm"] for m in lane_fit.METHODS)):
            raise ValueError(f"inconsistent paired replay on {key}")
        prior, chosen = b["carry"], b[PRIMARY]
        yield dict(condition=condition.split("-")[-1] + "-" + layout.split("-")[-1], layout=layout, seed=seed,
                   gate_departed=int(depart[0]), centre_departed=int(depart[1]), same_history=int(same),
                   same_inputs=int(equal), gate_choice=a[PRIMARY]["arm"], carry=prior["arm"], centre=chosen["arm"],
                   paired=int(all(depart)), gate_only=int(depart[0] and not depart[1]),
                   centre_only=int(depart[1] and not depart[0]), neither=int(not any(depart)),
                   changed=int(all(depart) and prior["arm"] != chosen["arm"]), **shared_report.common((a, b), paths),
                   **{m: int(chosen[m]) - int(prior[m]) for m in ("touch", "hit", "clean", "any_load")})


def draws(original, centre, paths, *, arms=ARMS):
    for mode, seed in product(gate.MODES, gate.SEEDS):
        keys = [(f"view-mid-{mode}", f"{side}-{stream}", seed)
                for side, stream in product(("left", "right"), gate.STREAMS)]
        a, b = ([g[k] for k in keys] for g in (original, centre))
        row = dict(condition=mode, seed=seed)
        for name, batch in (("gate", a), ("centre", b), ("eight", a + b)):
            common = shared_report.common(batch, paths)
            row.update({f"{name}_{k}": v for k, v in common.items()})
            row.update({f"{name}_{arm}": int(all(int(g[arm]["clean"]) for g in batch)) for arm in arms})
        yield row


def opportunities(rows, *, paired):
    by_case = defaultdict(list)
    for row in rows:
        by_case[row["condition"]].append(row)
    n = len(gate.SEEDS)
    weights = np.random.default_rng(409).multinomial(n, np.full(n, 1. / n), size=10000).astype(float)
    for condition, batch in by_case.items():
        if paired:
            fields = ("common", "conflict", "missing", "paired", "gate_only", "centre_only", "neither",
                      "same_history", "same_inputs", "changed")
        else:
            fields = [f"{name}_{k}" for name in ("gate", "centre", "eight")
                      for k in ("common", "conflict", "missing", *ARMS)]
        values = defaultdict(lambda: np.zeros(n))
        for row in batch:
            i = gate.SEEDS.index(row["seed"])
            for field in fields:
                value = row[field]
                values[field][i] += bool(value) if field.endswith("missing") else value
        if not paired:
            values["straight_loss"] = values["gate_straight"] - values["centre_straight"]
            for _, base in CONTRASTS:
                values["eight_over_" + base] = values["eight_" + PRIMARY] - values["eight_" + base]
        for metric, v in values.items():
            low, high = np.percentile(weights @ v, [2.5, 97.5])
            yield dict(condition=condition, metric=metric, n=len(batch), draws=n, count=int(v.sum()),
                       low=low, high=high)


def check_prior(path, sets, metrics, arms, *, ignore=()):
    from robot import guard_report

    expected = {tuple(r[k] for k in ("condition", "layout", "arm")): r for r in guard_report.read(path)
                if r["arm"] not in ignore}
    for row in flank_report.totals(sets, metrics, arms=arms):
        key = row["condition"], row["layout"], row["arm"]
        if expected.pop(key) != {k: str(v) for k, v in row.items()}:
            raise ValueError(f"changed prior result: {path} {key}")
    if expected:
        raise ValueError(f"missing prior results: {path}")


def tables(groups, histories, name, root, *, arms=ARMS, methods=lane_fit.METHODS):
    from robot import early_routes

    all_arms = (*arms, *[a for a in early_routes.PATHS if a not in arms])
    _, sets, paired, _ = flank_report.paired_sets(groups, histories, all_arms, methods, getitem)
    four, _ = family_report.fours(groups, arms)
    if name == "gate":
        check_prior(root / "exp397/summary.tsv", sets, flank_report.METRICS,
                    (*gate.early_trial.prior.CONTROLS, *early_routes.PATHS, "rank"))
        old = (*twin_report.BASES, *lane_fit.METHODS)
        for table, batches, metrics in (("summary", sets, flank_report.METRICS),
                                        ("joint", paired, flank_report.PAIRED), ("four", four, family_report.FOUR)):
            check_prior(root / "exp404" / f"{table}.tsv", batches, metrics, old)
    summary = {(c, name): batch for (c, side), batch in sets.items() if side == "busy"}
    fours = {(c, name): batch for (c, _), batch in four.items()}
    return summary, fours


def main(directory, out, replay, online):
    leg_trial.controller(directory)
    from robot import early_routes
    from robot.mat_replay import write

    root = directory.parent
    old, new = root / "exp404", out / "centre"
    models = lane_fit.predictors(root, old)
    h0, d0 = clutter_report.choices(directory, root / "exp397", old, "gate", verify=True, models=models)
    h1, d1 = clutter_report.choices(directory, new, out, "centre", verify=not replay, models=models)
    print("Gate and Centre decisions:", len(d0), len(d1), flush=True)
    if replay:
        return
    original = menus(root / "exp397", gate.draw, d0)
    centre = menus(new, midpost_trial.draw, d1)
    for key, group in centre.items():
        prior = original[key]
        prior["carry"] = prior[PRIMARY]
        group["carry"] = carry(prior, group)

    if online:
        keys = family_report.repeat_keys(d1, PRIMARY)
        repeats = twin_report.exercise(directory, new, h1, d1, centre, models[PRIMARY],
                                       method=PRIMARY, keys=keys, draw=midpost_trial.draw)
        write(out / "online.tsv", list(repeats))
    summary, four = tables(original, h0, "gate", root)
    shifted, changed = tables(centre, h1, "centre", root)
    summary.update(shifted)
    four.update(changed)
    flows = [dict(condition=c, layout=layout, arm=PRIMARY, base=base,
                  choices=sum(g[PRIMARY]["arm"] != g[base]["arm"] for g in batch),
                  **flank_report.flows(batch, PRIMARY, base))
             for (c, layout), batch in summary.items() for _, base in CONTRASTS]
    write(out / "flows.tsv", flows)
    for name, sets, metrics in (("summary", summary, flank_report.METRICS), ("four", four, family_report.FOUR)):
        twin_report.summarize(out, name, sets, metrics, arms=ARMS, seed=409, contrasts=CONTRASTS, show=())

    features = inputs(old / "gate-scores.npz", d0), inputs(out / "centre-scores.npz", d1)
    paths = tuple(early_routes.PATHS)
    results = list(pairs(original, centre, (h0, h1), features, paths))
    cases = list(draws(original, centre, paths))
    write(out / "pairs.tsv", results)
    write(out / "draws.tsv", cases)
    write(out / "opportunities.tsv", [*opportunities(results, paired=True), *opportunities(cases, paired=False)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297 alongside exp390, exp397, exp403 and exp404")
    parser.add_argument("out", type=Path, help="exp409 containing centre/")
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--replay", action="store_true", help="freeze the choices with no outcome files")
    flags.add_argument("--online", action="store_true", help="repeat eight Centre choices in MuJoCo")
    args = parser.parse_args()
    main(args.directory, args.out, args.replay, args.online)
