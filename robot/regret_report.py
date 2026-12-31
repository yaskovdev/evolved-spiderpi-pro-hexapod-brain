"""Exp410. Apply a single-sweep gain forecast to Gate, Centre and the old chairs and gates."""
import argparse
from collections import defaultdict
from pathlib import Path

from robot import clutter_report, decoy_report, family_report, flank_report, frozen_sweep_report, leg_trial
from robot import midpost_report as matched, midpost_trial, regret_fit, twin_report

PRIMARY = "paired"
ARMS = (*twin_report.BASES, *regret_fit.METHODS, "straight")
CONTRASTS = [(PRIMARY, base) for base in ARMS if base != PRIMARY]
OUTCOMES = frozen_sweep_report.METRICS


def combined(summary, draws):
    pooled, eight = defaultdict(list), defaultdict(list)
    for (condition, _), batch in summary.items():
        pooled[condition.split("-")[0], "all"].extend(batch)
    for r in draws:
        eight[r["condition"], "all"].append({a: dict(seed=r["seed"], eight_clean=r["eight_" + a]) for a in ARMS})
    return pooled, eight


def flows(sets):
    for (condition, layout), batch in sets.items():
        for _, base in CONTRASTS:
            counts = defaultdict(int)
            for g in batch:
                counts["departed"] += bool(g["spinhold"]["bend"])
                counts["choices"] += g[PRIMARY]["arm"] != g[base]["arm"]
                decoy_report.transitions(counts, g[base], g[PRIMARY])
            yield dict(condition=condition, layout=layout, arm=PRIMARY, base=base, n=len(batch), **counts)


def main(directory, out, replay, online):
    leg_trial.controller(directory)
    from robot import early_routes
    from robot.mat_replay import write

    root = directory.parent
    models = regret_fit.predictors(root, out)
    sources = dict(gate=root / "exp397", centre=root / "exp409/centre", old=root / "exp360/test")
    runs = {}
    for name, source in sources.items():
        runs[name] = clutter_report.choices(directory, source, out, name, verify=not replay, models=models)
        print(name, len(runs[name][1]), "departures", flush=True)
    if replay:
        return
    methods = regret_fit.METHODS
    summary, four, rooms = {}, {}, {}
    for name, draw in (("gate", matched.gate.draw), ("centre", midpost_trial.draw)):
        histories, decisions = runs[name]
        groups = rooms[name] = matched.menus(sources[name], draw, decisions, methods=methods)
        totals, fours = matched.tables(groups, histories, name, root, arms=ARMS, methods=methods)
        summary.update(totals)
        four.update(fours)
    prior = tuple(a for a in matched.ARMS if a != "carry")
    for name, sets, metrics in (("summary", summary, flank_report.METRICS), ("four", four, family_report.FOUR)):
        matched.check_prior(root / "exp409" / f"{name}.tsv", sets, metrics, prior, ignore=("carry",))
    transfer = twin_report.transfer_sets(sources["old"], runs["old"][1], methods=methods, extras=early_routes.PATHS)
    matched.check_prior(root / "exp404/transfer.tsv", transfer, OUTCOMES, (*twin_report.BASES, *matched.lane_fit.METHODS))
    if online:
        histories, decisions = runs["centre"]
        (out / "centre").mkdir(exist_ok=True)
        repeats = twin_report.exercise(directory, out / "centre", histories, decisions, rooms["centre"], models[PRIMARY],
                                       method=PRIMARY, keys=family_report.repeat_keys(decisions, PRIMARY),
                                       draw=midpost_trial.draw)
        write(out / "online.tsv", list(repeats))
    draws = list(matched.draws(rooms["gate"], rooms["centre"], tuple(early_routes.PATHS), arms=ARMS))
    pooled, eight = combined(summary, draws)
    write(out / "draws.tsv", draws)
    write(out / "flows.tsv", [*flows(summary), *flows(transfer)])
    for name, sets, metrics in (("summary", summary, flank_report.METRICS), ("four", four, family_report.FOUR),
                                ("pooled", pooled, OUTCOMES), ("eight", eight, ("eight_clean",)),
                                ("transfer", transfer, OUTCOMES)):
        twin_report.summarize(out, name, sets, metrics, arms=ARMS, seed=410, contrasts=CONTRASTS, show=regret_fit.FITS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297 alongside exp360, exp390, exp397, exp403, exp404 and exp409")
    parser.add_argument("out", type=Path, help="exp410 with the frozen fits")
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--replay", action="store_true", help="record choices from the three histories alone")
    flags.add_argument("--online", action="store_true", help="repeat eight Centre choices in MuJoCo")
    args = parser.parse_args()
    main(args.directory, args.out, args.replay, args.online)
