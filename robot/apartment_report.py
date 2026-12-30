"""Exp314-315. The two exit rules and three sensor conditions are separate paired comparisons."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from robot import guard_report, leg_report, region_report, return_body
from robot.apartment_trial import ARMS, CONDITIONS, FIRST, LAYOUTS, REPEATS
from robot.mat_replay import write


def totals(rows):
    return dict(**leg_report.totals(rows), edge=sum(r["stop"] == "edge" for r in rows),
                forced_on=sum(r["stop"] != "rest" and float(r["loaded"]) >= .5 for r in rows),
                burst=sum(bool(r["burst_tick"]) for r in rows), probe=sum(bool(r["probe_tick"]) for r in rows),
                first_probe=sum(int(r["first_probe"]) for r in rows),
                changed=sum(int(r["changed"] or 0) > 0 for r in rows),
                unknown=sum(int(r["unknown"] or 0) > 0 for r in rows))


def read(out):
    rows = guard_report.read(out / "returns.tsv")
    seeds = range(FIRST, FIRST + 12 * REPEATS)
    index = {(r["condition"], r["layout"], int(r["seed"]), r["arm"]): r for r in rows}
    if (len(index) != len(rows) or index.keys() != set(product(CONDITIONS, LAYOUTS, seeds, ARMS))
            or any(r["stop"] not in (*leg_report.STOPS, "edge") for r in rows)):
        raise ValueError("unexpected, missing or duplicate return")
    return index


def continuation(out, prior, index):
    old = read(prior)
    timed = []
    for condition, layout, seed in product(CONDITIONS, LAYOUTS, range(FIRST, FIRST + 12 * REPEATS)):
        name = f"{condition}-{layout}-{seed}.npz"
        with np.load(prior / name) as before, np.load(out / name) as after:
            for arm in ARMS:
                key = condition, layout, seed, arm
                a, b = old[key], index[key]
                if a["walk"] != b["walk"] or float(a["seconds"]) > 23 or float(b["seconds"]) > 39:
                    raise ValueError(f"mismatched trials: {key}")
                if a["stop"] not in ("timeout", "still"):
                    assert a["stop"] == b["stop"]
                    for field in before.files:
                        if field.startswith(arm + "_"):
                            np.testing.assert_array_equal(before[field], after[field], err_msg=field)
                    continue
                # Compare the gait, not the lowering triggered by the old clock.
                region_report.reference(after, before, arm)
                n = 23 * return_body.HZ
                assert len(before[arm + "_action"]) == n < len(after[arm + "_action"])
                np.testing.assert_array_equal(before[arm + "_probe"], after[arm + "_probe"][:n])
                if arm == "still":
                    assert b["stop"] == "still" and float(b["seconds"]) == 39
                    continue
                forced_load = np.count_nonzero(before[arm + "_belly"][-250:]) >= 125
                assert forced_load == (float(a["loaded"]) >= .5)
                timed.append(dict(condition=condition, layout=layout, seed=seed, walk=a["walk"], arm=arm,
                                  forced_load=int(forced_load), old_touch=a["touch"], stop=b["stop"],
                                  extra_s=float(b["seconds"]) - 23, touch=b["touch"], hit=b["hit"], clean=b["clean"]))
    write(out / "timeouts.tsv", timed)
    print(len(index), "matched histories,", len(timed), "timeouts continued")


def report(out, audit, prior=None):
    index = read(out)
    seeds = range(FIRST, FIRST + 12 * REPEATS)
    if audit:
        leg_report.audit(list(index.values()), out)
    if prior:
        continuation(out, prior, index)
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
    parser.add_argument("--prior", type=Path, help="verify against the 24 s histories and follow every old timeout")
    args = parser.parse_args()
    report(args.out, args.audit, args.prior)
