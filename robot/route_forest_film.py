"""Exp431. The displayed vote is for the request, not necessarily for the offset chosen by Gain."""
import argparse
from pathlib import Path

from robot import leg_trial, paired_question_film as prior, route_forest_lock, route_forest_report
from robot import route_forest_trial as trial


def note(rule, row):
    if row["votes"]:
        return f"{row['request']}: {row['votes']}/{len(rule.forest.size)} votes"
    return prior.question(rule, row["answer"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--capture", action="store_true")
    parser.add_argument("--base", default="vote")
    parser.add_argument("--pair", nargs=4, metavar=("ROOM", "STREAM", "SEED", "POLICY"), action="append", required=True)
    args = parser.parse_args()
    leg_trial.controller(args.directory)
    rules = route_forest_lock.policies(args.out / trial.FROZEN)
    if args.base not in rules or any(choice not in rules for _, _, _, choice in args.pair):
        parser.error("expected a frozen policy")
    if args.capture:
        prior.capture(args.directory, args.out, args.pair, args.base, rules=rules, sample=trial.draw)
    else:
        cases = route_forest_report.collect(args.directory, args.out, trial.SEEDS)
        prior.render(args.directory, args.out, args.pair, args.base, cases=cases, rules=rules, sample=trial.draw,
                     study="431", note=note)
