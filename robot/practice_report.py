"""Exp420. Separate post-step practice from adding nearby training posts or repeating a draw."""
import argparse
from pathlib import Path

from robot import blank_turn_report as prior, clearance_report, family_report, frozen_sweep_report, leg_trial
from robot import midpost_report, practice_choices, practice_fit, route_support_online, route_support_report, twin_report

CONTROLS = ("lanepair", "loosepair", "distinct")
METHODS = (*CONTROLS, *practice_fit.FITS)
OLD = (*prior.BASES, *METHODS)
ARMS = (*OLD, "reveal", *("reveal-" + m for m in METHODS))


def collect(directory, runs):
    return route_support_report.approaches(directory, runs, METHODS)


def ledger(root, runs, rooms, originals, sets, transfer, *, methods=METHODS):
    from robot import guard_report, priority_stages, rank_routes

    old = guard_report.read(root / "exp419/menus.tsv")
    visits = priority_stages.menus(rooms, originals, sets, transfer)
    for (source, key, row, paths, group), reference in zip(visits, old, strict=True):
        choices = runs[source][1].get(key)
        if bool(choices) != bool(paths) or paths and [r["arm"] for r in paths] != list(rank_routes.MENU[1:]):
            raise ValueError("different menu or missing decision")
        options = [group[row["search"]], *paths]
        prefix = "reveal-" if row["search"] == "reveal" else ""
        indices = {}
        for m in methods:
            i = indices[m] = rank_routes.MENU.index(choices[m]) if choices else 0
            chosen = group[prefix + m]
            fields = ("arm", "touch", "hit", "clean", "any_load", "contact_s", "stop", "part", "obstacle")
            if any(options[i][k] != chosen[k] for k in fields):
                raise ValueError("selected motion differs from the lock")
        masks = {k: sum(int(r[k]) << i for i, r in enumerate(options)) for k in ("clean", "touch", "hit", "any_load")}
        if masks["clean"] != masks["hit"] & ~masks["touch"] or masks["hit"] & ~masks["any_load"]:
            raise ValueError("inconsistent contact or landing in menu")
        shared = sum(int(options[indices[m]]["touch"]) for m in CONTROLS[:2])
        checked = dict(row, source=source, expert_contacts=shared, clean=masks["clean"], touch=masks["touch"],
                       **{m: indices[m] for m in CONTROLS})
        if any(str(v) != reference[k] for k, v in checked.items()):
            raise ValueError("changed exp419 case or control")
        contacts = {f"{m}_{k}": options[i][k] for m, i in indices.items() for k in ("obstacle", "part", "contact_s")}
        yield dict(checked, **indices, **masks, **contacts)


def subsets(sets):
    for (condition, room), batch in sets.items():
        for tag, step in (("step", True), ("no-step", False)):
            yield (condition, room + "-" + tag), [g for g in batch if bool(g["choice"]["reveal"]) == step]
        yield (condition, room + "-shared"), [
            g for g in batch if all(int(g["reveal-" + m]["touch"]) for m in CONTROLS[:2])]


def exercise(directory, out, centre, runs):
    from robot import return_walk, route_support

    model = practice_fit.predictors(out)["practice"]
    names = {k: "centre-step" if g["choice"]["reveal"] else "centre" for k, g in centre.items()}
    choices = {k: runs[n][1][k] for k, n in names.items() if k in runs[n][1]}
    for key in family_report.repeat_keys(choices, "practice", base="near"):
        scan = route_support.Scan(return_walk.SPEEDS, True, model, "paired")
        _, digest = route_support_online.verified_motion(directory, "centre", key, True, centre[key],
                                                         runs[names[key]][0][key], model, "practice", scan=scan)
        if scan.choice != choices[key]["practice"]:
            raise ValueError("different online recommendation")
        print(names[key], *key, scan.choice, flush=True)
        yield dict(condition=key[0], layout=key[1], seed=key[2], step=int(bool(scan.lateral)),
                   arm=scan.choice, near=choices[key]["near"], digest=digest)


def summaries(out, rooms, sets, transfer, *, controls, candidates, primary, seed, previous, ignore=(), extra=(),
              check_subsets=True):
    from robot.mat_replay import write

    methods = (*controls, *candidates)
    old = (*prior.BASES, *methods)
    moved = ("reveal", *("reveal-" + m for m in methods))
    four, eight = route_support_report.across(rooms, (*old, *moved))
    pooled = {(c, "pooled"): batch + sets[c, "centre"] for (c, room), batch in sets.items() if room == "gate"}
    parts = {k: v for k, v in subsets(sets) if v}
    for name, data, metrics in (("summary", sets, prior.METRICS), ("pooled", pooled, prior.METRICS),
                                ("four", four, family_report.FOUR), ("eight", eight, ("eight_clean",)),
                                ("transfer", transfer, frozen_sweep_report.METRICS), ("subsets", parts, prior.METRICS)):
        arms = old if name == "transfer" else moved if name == "subsets" else (*old, *moved)
        if name != "subsets" or check_subsets:
            common = [a for a in arms if a.removeprefix("reveal-") not in candidates]
            midpost_report.check_prior(previous / f"{name}.tsv", data, metrics, common, ignore=ignore)
        contrasts = [] if name == "subsets" else [*extra, *((primary, b) for b in old if b != primary)]
        if name != "transfer":
            arm = "reveal-" + primary
            contrasts.extend((arm, b) for b in arms if b != arm)
        twin_report.summarize(out, name, data, metrics, arms=arms, seed=seed, contrasts=contrasts, show=candidates)
        if name in ("summary", "transfer", "pooled", "subsets"):
            write(out / f"{name}-changes.tsv", list(clearance_report.changes(data, contrasts)))


def report(directory, out, online):
    leg_trial.controller(directory)
    from robot import route_mixture
    from robot.mat_replay import write

    root = directory.parent
    runs = practice_choices.replay(root, out, verify=True)
    rooms, originals, sets, transfer = collect(directory, runs)
    records = list(ledger(root, runs, rooms, originals, sets, transfer))
    if len(records) != 5120:
        raise ValueError("missing visits")
    write(out / "menus.tsv", records)
    ignore = set(route_mixture.RULES) | {"reveal-" + a for a in route_mixture.RULES}
    summaries(out, rooms, sets, transfer, controls=CONTROLS, candidates=practice_fit.FITS, primary="practice",
              seed=420, previous=root / "exp419", ignore=ignore, extra=(("shade", "repeat"),), check_subsets=False)
    if online:
        write(out / "online.tsv", list(exercise(directory, out, rooms["centre"], runs)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--online", action="store_true", help="repeat eight Practice choices on six legs")
    args = parser.parse_args()
    report(args.directory, args.out, args.online)
