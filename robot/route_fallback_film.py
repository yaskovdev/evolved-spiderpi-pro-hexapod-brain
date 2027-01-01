"""Exp434. Replay the online condition on the PCs, including walks scored by assignment."""
import argparse
from pathlib import Path

from robot import leg_trial, paired_question_film as prior, route_fallback_lock as lock
from robot import route_fallback_report, route_fallback_trial as trial


def note(rule, row):
    if not row["leave"]:
        return ""
    if "source" in row:
        return "Kept Retry" if row["source"] == "retry" else f"Handed to {row['source'].title()}"
    return "Asked for " + row["request"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--capture", action="store_true")
    parser.add_argument("--base", default="floor")
    parser.add_argument("--pair", nargs=4, metavar=("ROOM", "STREAM", "SEED", "POLICY"), action="append", required=True)
    args = parser.parse_args()
    leg_trial.controller(args.directory)
    from robot import guard_report

    seeds = sorted({int(r["seed"]) for r in guard_report.read(args.out / "controls.tsv")})
    rules = lock.policies(args.out / lock.FROZEN)
    cases = route_fallback_report.collect(args.directory, args.out, seeds)
    if args.base not in rules or any(a not in rules for _, _, _, a in args.pair):
        parser.error("expected an approach policy")
    options = dict(cases=cases, rules=rules, sample=trial.draw)
    if args.capture:
        prior.capture(args.directory, args.out, args.pair, args.base, **options)
    else:
        prior.render(args.directory, args.out, args.pair, args.base, study="434", note=note, **options)
