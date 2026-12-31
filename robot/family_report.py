"""Exp402. Choose from one view, then score the chosen movements on both flanks and both sector streams."""
import argparse
from collections import defaultdict
from functools import partial
from itertools import product
from pathlib import Path

from robot import clutter_report, family_fit, flank_report, flank_trial, frozen_sweep_report, leg_trial, twin_report

ARMS = (*twin_report.BASES, *family_fit.METHODS)
CONTRASTS = [("all", arm) for arm in ARMS if arm != "all"]
FOUR = ("four_clean", "fixed_clean", "four_hit", "four_load", "any_touch")
summarize = partial(twin_report.summarize, arms=ARMS, seed=402, contrasts=CONTRASTS, show=family_fit.FITS)


def across_rooms(rows, fixed):
    labels = {r["arm"] for r in rows}
    clean = int(all(int(r["clean"]) for r in rows))
    return dict(seed=rows[0]["seed"], four_clean=clean, fixed_clean=int(clean and len(labels) == 1 and labels <= fixed),
                four_hit=int(all(int(r["hit"]) for r in rows)), four_load=int(all(int(r["any_load"]) for r in rows)),
                any_touch=max(int(r["touch"]) for r in rows))


def fours(groups):
    from robot import early_routes

    sets, rows = defaultdict(list), []
    for mode, seed in product(flank_trial.MODES, flank_trial.SEEDS):
        rooms = [groups["view-mid-" + mode, side + "-" + stream, seed]
                 for side, stream in product(("left", "right"), flank_trial.STREAMS)]
        batch = {a: across_rooms([g[a] for g in rooms], early_routes.PATHS.keys()) for a in ARMS}
        sets[mode, "all"].append(batch)
        rows.extend(dict(condition=mode, arm=a, **r) for a, r in batch.items())
    return sets, rows


def repeat_keys(decisions):
    """One distinct draw per side, stream and echo, selected without outcomes."""
    seen = set()
    for mode, side, stream in product(flank_trial.MODES, ("left", "right"), flank_trial.STREAMS):
        cell = "view-mid-" + mode, side + "-" + stream
        eligible = [k for k in decisions if k[:2] == cell and k[2] not in seen]
        key = min(eligible, key=lambda k: (decisions[k]["all"] == "spinhold", k[2]))
        seen.add(key[2])
        yield key


def gates(directory, out, source, histories, decisions, model, online):
    from robot.mat_replay import write

    groups, sets, paired, details = twin_report.gate_groups(source, histories, decisions, methods=family_fit.METHODS)
    if online:
        repeats = twin_report.exercise(directory, out, histories, decisions, groups, model,
                                       method="all", keys=repeat_keys(decisions))
        write(out / "online.tsv", list(repeats))
    four, rows = fours(groups)
    write(out / "draws.tsv", rows)
    write(out / "flanks.tsv", details)
    flows = [dict(condition=c, layout=layout, arm=arm, base=base,
                  choices=sum(g[arm]["arm"] != g[base]["arm"] for g in batch),
                  **flank_report.flows(batch, arm, base))
             for (c, layout), batch in sets.items() for arm, base in CONTRASTS]
    write(out / "flows.tsv", flows)
    summarize(out, "summary", sets, flank_report.METRICS)
    summarize(out, "joint", paired, flank_report.PAIRED)
    summarize(out, "four", four, FOUR)


def main(directory, out, replay, online):
    leg_trial.controller(directory)
    root = directory.parent
    models = family_fit.predictors(root, out)
    for name, source in (("gate", root / "exp397"), ("old", root / "exp360/test")):
        histories, choices = clutter_report.choices(directory, source, out, name, verify=not replay, models=models)
        print(name, len(choices), "sealed departures", flush=True)
        if replay:
            continue
        if name == "gate":
            gates(directory, out, source, histories, choices, models["all"], online)
        else:
            sets = twin_report.transfer_sets(source, choices, methods=family_fit.METHODS)
            summarize(out, "transfer", sets, frozen_sweep_report.METRICS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297 alongside exp360, exp390 and exp397")
    parser.add_argument("out", type=Path, help="exp402 with frozen models")
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--replay", action="store_true", help="seal decisions from observations alone")
    flags.add_argument("--online", action="store_true", help="also rerun eight decisions and compare movements")
    args = parser.parse_args()
    main(args.directory, args.out, args.replay, args.online)
