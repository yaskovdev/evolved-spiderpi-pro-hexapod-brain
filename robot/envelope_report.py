"""Exp352. Join frozen predictions to both actual walks. Keep starts without a choice in policy scores."""
import argparse
from pathlib import Path

import numpy as np

from robot import leg_trial, mirror_trial as trial


def by_start(path):
    from robot import guard_report, region_report

    rows = guard_report.read(path)
    unique = {region_report.key(r): r for r in rows}
    if len(unique) != len(rows):
        raise ValueError(f"duplicate start in {path}")
    return unique


def attach(groups, mirror, out):
    from robot import envelope_route as route, mirror_report, region_report

    histories = mirror_report.scans(mirror, groups)
    old = by_start(mirror / "choices.tsv")
    walks = by_start(mirror / "returns.tsv")
    forecasts = by_start(out / "forecasts.tsv")
    offered = {k for k, h in histories.items() if trial.replay(h, groups[k]["spinhold"])}
    if walks.keys() != offered or forecasts.keys() != offered or old.keys() != groups.keys():
        raise ValueError("missing or extra forecasts, walks or choices")
    for choice in mirror_report.extend(groups, mirror, histories, walks):
        key = region_report.key(choice)
        g, r = groups[key], forecasts.get(key)
        for k in ("goal", "bend", "mirror", "axis", "worst", "mean"):
            if str(choice[k]) != old[key][k]:
                raise ValueError("changed exp349 choice")
        if r:
            if any(r[k] != old[key][k] for k in ("axis", "goal", "bend")):
                raise ValueError("changed departure")
            scores = np.array([[float(r[f"{side}_{k}"]) for k in route.SHAPES] for side in ("original", "other")])
            if any(int(r[k]) != v for k, v in route.choices(scores).items()):
                raise ValueError("wrong choice from forecast")
        g["forecast"] = r
        for arm in route.RULES:
            g[arm] = g["mirror"] if r and int(r[arm]) else g["spinhold"]


def predictions(sets):
    from robot import envelope_route as route

    for (condition, section), batch in sets.items():
        keys = sorted({g["region"]["seed"] for g in batch})
        index = {k: j for j, k in enumerate(keys)}
        n = len(keys)
        weights = np.random.default_rng(352).multinomial(n, np.full(n, 1. / n), size=10000)
        for shape in route.SHAPES:
            confusion = np.zeros((n, 4), int)
            new = flagged = gains = clear = 0
            for g in batch:
                f = g["forecast"]
                if not f:
                    continue
                for side, arm in (("original", "spinhold"), ("other", "mirror")):
                    warn = float(f[f"{side}_{shape}"]) <= 0.
                    actual = int(g[arm]["touch"])
                    confusion[index[f["seed"]], 2 * actual + warn] += 1
                if int(f["axis"]):
                    warning = float(f[f"other_{shape}"]) <= 0.
                    if int(g["mirror"]["touch"]) and not int(g["spinhold"]["touch"]):
                        new += 1
                        flagged += warning
                    if int(g["mirror"]["clean"]) and not int(g["spinhold"]["clean"]):
                        gains += 1
                        clear += not warning
            tn, fp, fn, tp = confusion.sum(axis=0)
            if not (fp + tn and tp + fn):
                continue
            rates = fp / (tn + fp), fn / (tp + fn)
            a, b, c, d = (weights @ confusion).T
            with np.errstate(invalid="ignore"):
                boot = .5 * (b / (a + b) + c / (c + d))
            if shape == "circle":
                reference, baseline = boot, np.mean(rates)
            lo, hi = np.nanpercentile(boot - reference, [2.5, 97.5])
            yield dict(condition=condition, layout=section, shape=shape, n=confusion.sum(), tn=tn, fp=fp, fn=fn, tp=tp,
                       false_alarm=rates[0], miss=rates[1], balanced=np.mean(rates),
                       vs_circle=np.mean(rates) - baseline, low=lo, high=hi, draws=np.isfinite(boot).sum(),
                       new_contacts=new, flagged=flagged, new_clean=gains, unflagged=clear)


def comparisons(sets):
    from robot import envelope_route as route, four_post_report, mirror_report, width_pair_report

    pairs = [(a, b) for a in route.RULES for b in (*mirror_report.CONTROLS, "axis", "circle") if a != b]
    for r in width_pair_report.intervals(sets, seed=352, contrasts=pairs, metrics=four_post_report.METRICS):
        batch = sets[r["condition"], r["layout"]]
        a, b, k = r["arm"], r["base"], r["metric"]
        changes = [float(g[a][k]) - float(g[b][k]) for g in batch]
        yield dict(**r, increased=sum(d > 0 for d in changes), decreased=sum(d < 0 for d in changes))


def report(directory, prior, mirror, out):
    leg_trial.controller(directory)
    from robot import envelope_route as route, guard_report, mirror_report, staged_report
    from robot.mat_replay import write

    groups = staged_report.index(prior, schedule=trial.passage.batches, draw=trial.passage.draw)
    sets = staged_report.collect(groups, prior)
    attach(groups, mirror, out)
    controls = (*mirror_report.CONTROLS, "mirror", "axis")
    summary, pairs = staged_report.summarize(sets, (*controls, *route.RULES))
    old = {(r["condition"], r["layout"], r["arm"]): r for r in guard_report.read(mirror / "summary.tsv")}
    for r in summary:
        key, a = (r["condition"], r["layout"]), r["arm"]
        batch = sets[key]
        if a in controls and any(str(v) != old[*key, a][k] for k, v in r.items()):
            raise ValueError(f"changed control: {key} {a}")
        if a == "still" and any(r[k] for k in ("touch", "hit", "any_load")):
            raise ValueError("nonzero standing")
        r.update(offered=sum(bool(g["forecast"]) for g in batch),
                 flipped=sum(g[a] is not g["spinhold"] for g in batch) if a not in mirror_report.CONTROLS else 0,
                 rescued=sum(int(g["spinhold"]["touch"]) and int(g[a]["clean"]) for g in batch),
                 unsafe=sum(not int(g["spinhold"]["touch"]) and not int(g["spinhold"]["hit"])
                            and int(g[a]["touch"]) for g in batch),
                 spoiled=sum(int(g["spinhold"]["clean"]) and int(g[a]["touch"]) for g in batch))
    for name, rows in (("summary", summary), ("pairs", pairs), ("predictions", list(predictions(sets))),
                       ("intervals", list(comparisons(sets)))):
        write(out / f"{name}.tsv", rows)
    print(len(groups), "starts,", sum(bool(g["forecast"]) for g in groups.values()), "choices")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("prior", type=Path, help="exp346")
    parser.add_argument("mirror", type=Path, help="exp349")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    report(args.directory, args.prior, args.mirror, args.out)
