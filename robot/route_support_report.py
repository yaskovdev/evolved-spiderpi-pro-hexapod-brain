"""Exp414. Cross two searches with three route selectors, retaining every start."""
import argparse
from collections import defaultdict
from pathlib import Path

from robot import after_shift_report, blank_turn_report as prior, family_report, flank_report, leg_trial
from robot import midpost_report, post_visibility, regret_report, route_support_choices, route_support_fit as fit
from robot import twin_report

OLD = (*prior.BASES, *fit.FITS)
ARMS = (*OLD, "reveal", *("reveal-" + m for m in fit.FITS))
PRIMARY = "reveal-history"
CONTRASTS = [(a, b) for a, arms in (("history", OLD), (PRIMARY, ARMS)) for b in arms if b != a]


def shifted(case, decision, *, methods=fit.FITS):
    ref = case["reveal"]
    if bool(ref["bend"]) != bool(decision):
        raise ValueError("missing or spurious post-step choice")
    if decision and (decision["goal"] != int(ref["goal"]) or decision["bend"] != float(ref["bend"])):
        raise ValueError("changed post-step proposal")
    for method in methods:
        label = decision[method] if decision else "spinhold"
        case["reveal-" + method] = ref if label == "spinhold" else case[label]


def check_paired(root, name, sets, metrics):
    midpost_report.check_prior(root / f"exp410/{name}.tsv", sets, metrics, (*prior.BASES, "paired"),
                               ignore=set(regret_report.ARMS) - {*prior.BASES, "paired"})


def approaches(directory, runs, methods):
    from robot import early_routes, post_pair_report, region_report

    root = directory.parent
    sets = after_shift_report.collect(directory, root / "exp413")
    midpost_report.check_prior(root / "exp413/summary.tsv", sets, prior.METRICS, after_shift_report.ARMS)
    rooms, originals = {}, {}
    for room, draw in post_visibility.ROOMS.items():
        source = root / ("exp397" if room == "gate" else "exp409/centre")
        original = originals[room] = midpost_report.menus(source, draw, runs[room][1], methods=methods)
        histories, decisions = runs[room + "-step"][:2]
        groups = rooms[room] = {}
        steps = set()
        for (_, layout), batch in sets.items():
            if layout != room:
                continue
            for g in batch:
                key = region_report.key(g["choice"])
                if key in groups:
                    raise ValueError("duplicate start")
                old = original[key]
                groups[key] = g
                g["menu_sha256"] = old["spinhold"]["audit"]["motion_sha256"]
                prefix = g.pop("history")
                for m in methods:
                    g[m] = prior.score(old[m], old[m]["audit"])
                if g["choice"]["reveal"]:
                    shifted(g, decisions.get(key), methods=methods)
                    if prefix is not None:
                        steps.add(key)
                        if not post_pair_report.same_inputs(histories[key], prefix):
                            raise ValueError("post-step prefix mismatch")
                else:
                    for m in methods:
                        g["reveal-" + m] = g[m]
        if groups.keys() != original.keys() or steps != decisions.keys():
            raise ValueError("unmatched departure")
    transfer = twin_report.transfer_sets(root / "exp360/test", runs["old"][1], methods=methods,
                                         extras=early_routes.PATHS)
    return rooms, originals, sets, transfer


def across(rooms, arms):
    four, eight = {}, defaultdict(list)
    for room, groups in rooms.items():
        fours, _ = family_report.fours(groups, arms)
        four.update({(c, room): batch for (c, _), batch in fours.items()})
    for (c, room), batch in four.items():
        if room != "gate":
            continue
        for a, b in zip(batch, four[c, "centre"], strict=True):
            if a["region"]["seed"] != b["region"]["seed"]:
                raise ValueError("different draws across rooms")
            eight[c, "all"].append({m: dict(seed=a[m]["seed"], eight_clean=a[m]["four_clean"] * b[m]["four_clean"])
                                    for m in arms})
    return four, eight


def collect(directory, runs):
    root = directory.parent
    rooms, _, sets, transfer = approaches(directory, runs, fit.FITS)
    four, eight = across(rooms, ARMS)
    check_paired(root, "summary", sets, flank_report.METRICS)
    check_paired(root, "four", four, family_report.FOUR)
    check_paired(root, "eight", eight, ("eight_clean",))
    check_paired(root, "transfer", transfer, regret_report.OUTCOMES)
    return rooms, sets, four, eight, transfer


def changes(sets):
    for (condition, room), cases in sets.items():
        for tag, stepped in (("all", None), ("step", True), ("no-step", False)):
            batch = [g for g in cases if stepped is None or bool(g["choice"]["reveal"]) == stepped]
            for a, b in CONTRASTS:
                yield dict(condition=condition, room=room, subset=tag, n=len(batch), arm=a, base=b,
                           different=sum(g[a]["arm"] != g[b]["arm"] for g in batch),
                           **prior.transitions(batch, a, b))


def report(directory, out, online):
    leg_trial.controller(directory)
    from robot.mat_replay import write

    models = fit.predictors(directory.parent, out)
    runs = route_support_choices.replay(directory.parent, out, models, verify=True)
    rooms, sets, four, eight, transfer = collect(directory, runs)
    write(out / "changes.tsv", list(changes(sets)))
    for name, data, metrics in (("summary", sets, prior.METRICS), ("four", four, family_report.FOUR),
                                ("eight", eight, ("eight_clean",)), ("transfer", transfer, regret_report.OUTCOMES)):
        arms = OLD if name == "transfer" else ARMS
        contrasts = [(a, b) for a, b in CONTRASTS if a in arms]
        twin_report.summarize(out, name, data, metrics, arms=arms, seed=414, contrasts=contrasts, show=fit.FITS)
    if online:
        from robot import route_support_online

        checks = route_support_online.exercise(directory, rooms["centre"], runs, models["history"])
        write(out / "online.tsv", list(checks))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--online", action="store_true", help="exercise History on sixteen Centre starts")
    args = parser.parse_args()
    report(args.directory, args.out, args.online)
