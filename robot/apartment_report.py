"""Exp314. The two exit rules and three sensor conditions are separate paired comparisons."""
import argparse
from itertools import product
from pathlib import Path

from robot import guard_report, leg_report
from robot.apartment_trial import ARMS, CONDITIONS, FIRST, LAYOUTS, REPEATS
from robot.mat_replay import write


def totals(rows):
    return dict(**leg_report.totals(rows), edge=sum(r["stop"] == "edge" for r in rows),
                forced_on=sum(r["stop"] != "rest" and float(r["loaded"]) >= .5 for r in rows),
                burst=sum(bool(r["burst_tick"]) for r in rows), probe=sum(bool(r["probe_tick"]) for r in rows),
                first_probe=sum(int(r["first_probe"]) for r in rows),
                changed=sum(int(r["changed"] or 0) > 0 for r in rows),
                unknown=sum(int(r["unknown"] or 0) > 0 for r in rows))


def report(out, audit):
    rows = guard_report.read(out / "returns.tsv")
    seeds = range(FIRST, FIRST + 12 * REPEATS)
    index = {(r["condition"], r["layout"], int(r["seed"]), r["arm"]): r for r in rows}
    if (len(index) != len(rows) or index.keys() != set(product(CONDITIONS, LAYOUTS, seeds, ARMS))
            or any(r["stop"] not in (*leg_report.STOPS, "edge") for r in rows)):
        raise ValueError("unexpected, missing or duplicate return")
    if audit:
        leg_report.audit(rows, out)
    summary, pairs = [], []
    for condition, layout in product(CONDITIONS, LAYOUTS):
        common = dict(condition=condition, layout=layout)
        by_arm = {a: [index[condition, layout, s, a] for s in seeds] for a in ARMS}
        for arm, batch in by_arm.items():
            result = dict(**common, arm=arm, **totals(batch))
            print(condition, layout, arm, *(f"{k}={result[k]}" for k in
                                            ("touch", "hit", "clean", "edge", "probe", "decline")))
            summary.append(result)
        contrasts = [("look", base) for base in ARMS if base != "look"]
        for arm, base in [*contrasts, ("region", "stock"), ("region", "slow")]:
            for metric in ("touch", "hit", "clean"):
                changes = [int(a[metric]) - int(b[metric]) for a, b in zip(by_arm[arm], by_arm[base], strict=True)]
                pairs.append(dict(**common, arm=arm, base=base, metric=metric, n=len(changes),
                                  added=changes.count(1), removed=changes.count(-1), net=sum(changes)))
    write(out / "summary.tsv", summary)
    write(out / "pairs.tsv", pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--audit", action="store_true", help="check 500 Hz forces and 25 Hz histories")
    args = parser.parse_args()
    report(args.out, args.audit)
