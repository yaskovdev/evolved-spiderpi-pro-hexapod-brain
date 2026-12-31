"""Choose from one view, then score the chosen movements on both flanks and both sector streams."""
import argparse
from collections import defaultdict
from functools import partial
from itertools import product
from pathlib import Path

from robot import clutter_report, family_fit, flank_report, flank_trial, frozen_sweep_report, leg_trial, twin_report

FOUR = ("four_clean", "fixed_clean", "four_hit", "four_load", "any_touch")


def across_rooms(rows, fixed):
    labels = {r["arm"] for r in rows}
    clean = int(all(int(r["clean"]) for r in rows))
    return dict(seed=rows[0]["seed"], four_clean=clean, fixed_clean=int(clean and len(labels) == 1 and labels <= fixed),
                four_hit=int(all(int(r["hit"]) for r in rows)), four_load=int(all(int(r["any_load"]) for r in rows)),
                any_touch=max(int(r["touch"]) for r in rows))


def fours(groups, arms):
    from robot import early_routes

    sets, rows = defaultdict(list), []
    for mode, seed in product(flank_trial.MODES, flank_trial.SEEDS):
        rooms = [groups["view-mid-" + mode, side + "-" + stream, seed]
                 for side, stream in product(("left", "right"), flank_trial.STREAMS)]
        batch = {a: across_rooms([g[a] for g in rooms], early_routes.PATHS.keys()) for a in arms}
        sets[mode, "all"].append(batch)
        rows.extend(dict(condition=mode, arm=a, **r) for a, r in batch.items())
    return sets, rows


def repeat_keys(decisions, primary="all", *, base=None):
    """One distinct draw per side, stream and echo, selected without outcomes."""
    seen = set()
    for mode, side, stream in product(flank_trial.MODES, ("left", "right"), flank_trial.STREAMS):
        cell = "view-mid-" + mode, side + "-" + stream
        eligible = [k for k in decisions if k[:2] == cell and k[2] not in seen]
        key = min(eligible, key=lambda k: (decisions[k][primary] == decisions[k].get(base, "spinhold"), k[2]))
        seen.add(key[2])
        yield key


def gates(directory, out, source, histories, decisions, models, online, *, primary, summarize, sides=False):
    from robot.mat_replay import write

    groups, sets, paired, details = twin_report.gate_groups(source, histories, decisions, methods=tuple(models))
    if online:
        repeats = twin_report.exercise(directory, out, histories, decisions, groups, models[primary],
                                       method=primary, keys=repeat_keys(decisions, primary), sides=sides)
        write(out / "online.tsv", list(repeats))
    arms = (*twin_report.BASES, *models)
    four, rows = fours(groups, arms)
    write(out / "draws.tsv", rows)
    write(out / "flanks.tsv", details)
    flows = [dict(condition=c, layout=layout, arm=primary, base=base,
                  choices=sum(g[primary]["arm"] != g[base]["arm"] for g in batch),
                  **flank_report.flows(batch, primary, base))
             for (c, layout), batch in sets.items() for base in arms if base != primary]
    write(out / "flows.tsv", flows)
    summarize(out, "summary", sets, flank_report.METRICS)
    summarize(out, "joint", paired, flank_report.PAIRED)
    summarize(out, "four", four, FOUR)


def effects(group, metrics, names=("loose", "lane")):
    result = {"region": group["region"]}
    for name in names:
        result[name] = {k: float(group[name + "pair"][k]) - float(group[name][k]) for k in metrics}
    return result


def interaction_summary(out, name, sets, metrics, *, summarize, seed, names):
    from robot import width_pair_report
    from robot.mat_replay import write

    summarize(out, name, sets, metrics)
    paired = {k: [effects(g, metrics, names) for g in batch] for k, batch in sets.items()}
    changes = width_pair_report.intervals(paired, seed=seed, contrasts=[(names[1], names[0])], metrics=metrics)
    write(out / f"{name}-interaction.tsv", list(changes))


def responses(sets, layout):
    for (condition, subset), batch in sets.items():
        if subset != layout:
            continue
        for g in batch:
            a, b = g["average"], g["agree"]
            if not g["spinhold"]["bend"]:
                change = "no_departure"
            elif a["arm"] == b["arm"]:
                change = "same"
            elif b["arm"] == "spinhold":
                change = "decline"
            elif a["arm"] == "spinhold":
                raise ValueError("a turn passing both checks must pass the average")
            else:
                change = "replace"
            yield dict(condition=condition, layout=a["layout"], seed=a["seed"],
                       disagree=int(g["visible"]["arm"] != g["hidden"]["arm"]), change=change,
                       average=a["arm"], agree=b["arm"],
                       **{m: int(b[m]) - int(a[m]) for m in ("touch", "hit", "clean", "any_load")})


def mask_summary(out, name, sets, metrics, *, summarize):
    from robot.mat_replay import write

    summarize(out, name, sets, metrics)
    if name in ("summary", "transfer"):
        rows = responses(sets, "busy" if name == "summary" else "all")
        write(out / f"{name}-responses.tsv", list(rows))


def main(directory, out, replay, online, *, opposite=False, lane=False, action_sets=False, sides=False, mask=False):
    leg_trial.controller(directory)
    names = None
    if mask:
        from robot import masked_fit as fit
        seed, primary = 408, "agree"
    elif sides:
        from robot import sided_fit as fit
        seed, primary, names = 407, "sidedpair", ("fold", "sided")
    elif action_sets:
        from robot import set_fit as fit
        seed, primary, names = 405, "masspair", ("even", "mass")
    elif lane:
        from robot import lane_fit as fit
        seed, primary, names = 404, "lanepair", ("loose", "lane")
    elif opposite:
        from robot import opposite_fit as fit
        seed, primary = 403, "swap"
    else:
        fit = family_fit
        seed, primary = 402, "all"
    root = directory.parent
    models = fit.predictors(root, out)
    arms = (*twin_report.BASES, *models)
    contrasts = [(primary, base) for base in arms if base != primary]
    if names:
        base, other = names
        contrasts.extend([(base + "pair", base), (other, base)])
    summarize = partial(twin_report.summarize, arms=arms, seed=seed, contrasts=contrasts, show=fit.FITS)
    if names:
        summarize = partial(interaction_summary, summarize=summarize, seed=seed, names=names)
    elif mask:
        summarize = partial(mask_summary, summarize=summarize)
    for name, source in (("gate", root / "exp397"), ("old", root / "exp360/test")):
        histories, choices = clutter_report.choices(directory, source, out, name, verify=not replay, models=models,
                                                    sides=sides)
        print(name, len(choices), "sealed departures", flush=True)
        if replay:
            continue
        if name == "gate":
            gates(directory, out, source, histories, choices, models, online, primary=primary, summarize=summarize,
                  sides=sides)
        else:
            sets = twin_report.transfer_sets(source, choices, methods=tuple(models))
            summarize(out, "transfer", sets, frozen_sweep_report.METRICS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297 alongside exp360, exp390 and exp397")
    parser.add_argument("out", type=Path, help="experiment directory with frozen models")
    study = parser.add_mutually_exclusive_group()
    study.add_argument("--opposite", action="store_true", help="exp403, with exp402/all.npz alongside")
    study.add_argument("--lane", action="store_true", help="exp404, with exp403/swap.npz alongside")
    study.add_argument("--sets", action="store_true", help="exp405, with exp403/own.npz and swap.npz alongside")
    study.add_argument("--sides", action="store_true", help="exp407, with exp403/own.npz and swap.npz alongside")
    study.add_argument("--mask", action="store_true", help="exp408, with exp403/swap.npz alongside")
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--replay", action="store_true", help="seal decisions from observations alone")
    flags.add_argument("--online", action="store_true", help="also rerun eight decisions and compare movements")
    args = parser.parse_args()
    main(args.directory, args.out, args.replay, args.online, opposite=args.opposite, lane=args.lane,
         action_sets=args.sets, sides=args.sides, mask=args.mask)
