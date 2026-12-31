"""Exp430. Fit only on the verified exp429 walks, then lock the rules before fresh evaluation."""
import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np

from robot import leg_trial


def menu(group, search):
    from robot import paired_question as policy

    if search in policy.REACTIVE:
        search = group[search]["schedule"]
    return group["menus"].get(search, group["menus"]["turn"])


def walk_data(rows, blank, histories):
    from robot import paired_question as policy, rank_routes, view_route_trial

    original = rows["spinhold"]
    if original["bend"]:
        schedule = original["schedule"]
        h = histories[schedule, original["layout"], int(original["seed"])]
        if view_route_trial.fingerprint(h) != original["inputs"]:
            raise ValueError("different training history")
        x = policy.features(rank_routes.replay(h).inputs, blank, schedule != "turn")
        walks = [rows[original["gain"] if a == "gain" else a] for a in policy.ROUTES]
    else:
        x = np.full(len(policy.QUESTIONS), np.nan)
        walks = [original] * len(policy.ROUTES)
    y = [(int(r["clean"]), int(r["touch"]), round(float(r["contact_s"]) * 1000)) for r in walks]
    return x, y


def training(directory, source, survey):
    from robot import guard_report, paired_question as policy, paired_question_fit as solver, post_pair_report
    from robot import view_route_fixed as fixed, view_route_replay, view_route_report, view_route_trial

    fixed.check_survey(source, survey)
    starts = fixed.collect(source, replay=True, directory=directory)
    frozen = fixed.freeze(starts, source, verify=True)
    list(view_route_report.select(starts, frozen))
    view_route_replay.verify(starts, guard_report.read(source / "online.tsv"))
    histories = {r: post_pair_report.load(source / f"{r}.npz") for r in view_route_trial.ROOMS}
    cases = list(fixed.pairs(starts))
    draws = np.array([seed for seed, _, _, _ in cases])
    cache, result = {}, {}
    for search in policy.SEARCHES:
        observations, outcomes = [], []
        for seed, room, _, pair in cases:
            for group in pair:
                rows = menu(group, search)
                ref = rows["spinhold"]
                key = room, ref["layout"], seed, ref["schedule"]
                if key not in cache:
                    cache[key] = walk_data(rows, bool(group["offers"]), histories[room])
                x, y = cache[key]
                observations.append(x)
                outcomes.append(y)
        result[search] = solver.Menus(draws, np.array(observations).reshape(len(cases), 2, -1),
                                      np.array(outcomes).reshape(len(cases), 2, len(policy.ROUTES), 3))
    return result


def lock(directory, source, survey, out, *, verify):
    leg_trial.controller(directory)
    from robot import paired_question as policy, paired_question_audit, paired_question_fit
    from robot.mat_replay import write

    path = out / "rules.tsv"
    if not verify and path.exists():
        raise FileExistsError(path)
    menus = training(directory, source, survey)
    rules = paired_question_fit.fit(menus)
    paired_question_audit.verify(menus, rules)
    if not verify:
        out.mkdir(parents=True, exist_ok=True)
        write(path, [dict(policy=k, **asdict(rules[k])) for k in policy.POLICIES])
    if policy.read(path) != rules:
        raise ValueError("changed exp430 rules")
    print(len(menus), "searches,", len(rules), "rules independently checked")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="runs/exp297")
    parser.add_argument("source", type=Path, help="runs/exp429/main with verified replays")
    parser.add_argument("out", type=Path)
    parser.add_argument("--survey", required=True, type=Path, help="published exp429-offers.zip")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    lock(args.directory, args.source, args.survey, args.out, verify=args.verify)
