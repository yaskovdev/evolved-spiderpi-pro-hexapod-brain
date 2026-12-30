"""Exp319. Separate fixed policies from opportunities known only after the walks."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np

from robot import apartment_trial, correction_report, correction_trial, echo_clock, guard_report, leg_report
from robot import region_report, return_body, return_scan
from robot.mat_replay import write

CHOICES = ("region", *return_scan.WIDTHS)
ARMS = (*correction_trial.CONTROLS, *return_scan.WIDTHS)


def history(actions, signals, decisions):
    """Include the reading at departure, not the first route command or the simulator's raw echo."""
    tick = np.flatnonzero(actions[:, 3])[-1] + 1
    reports = signals[:tick // echo_clock.EVERY + 1, :4]
    views = decisions[decisions[:, 0] <= tick, :13]
    if views[-1, 0] != tick or len(reports) != tick // echo_clock.EVERY + 1:
        raise ValueError("missing departure observation")
    return reports, views


def evidence(out, layout, seed):
    with np.load(out / f"ordinary-{layout}-{seed}.npz") as z:
        return history(z["region_action"], z["region_signal"], z["region_decision"])


def clean_set(group):
    return [arm for arm in CHOICES if int(group[arm]["clean"])]


def compare(out, groups):
    for key, slot in groups.items():
        if key[:2] != ("ordinary", "slot"):
            continue
        seed = key[2]
        chair = groups["ordinary", "chair", seed]
        if not slot["region"]["bend"] or not chair["region"]["bend"]:
            continue
        a, b = (evidence(out, layout, seed) for layout in ("slot", "chair"))
        sonar = np.array_equal(a[0], b[0])
        same = sonar and np.array_equal(a[1], b[1], equal_nan=True)
        x, y = clean_set(slot), clean_set(chair)
        overlap = set(x).intersection(y)
        yield dict(seed=seed, walk=slot["region"]["walk"], sonar=int(sonar), same=int(same),
                   slot=",".join(x), chair=",".join(y), disjoint=int(bool(x and y and not overlap)))


def check(rows, prior, controls=correction_trial.CONTROLS):
    old = {correction_report.key(r): r for r in guard_report.read(prior / "returns.tsv")}
    checked = 0
    for r in rows:
        if r["arm"] not in controls:
            continue
        previous = old[correction_report.key(r)]
        for field in ("walk", "seconds", "stop", "touch", "contact_s", "first_s", "obstacle", "part",
                      "loaded", "hit", "clean", "bend", "overlap_cm"):
            if previous[field] != r[field]:
                raise ValueError(f"changed {field} on {correction_report.key(r)}")
        if r["arm"] == "still" and (int(r["touch"]) or int(r["hit"])):
            raise ValueError("invalid standing control")
        checked += 1
    print(checked, "controls reproduced")


def batches():
    for condition, layout in correction_trial.GROUPS:
        first = apartment_trial.FIRST if layout == "patch" else return_body.REVERSED
        yield condition, layout, first, 48


def index(rows, batches=batches, arms=ARMS):
    groups = {(c, layout, first + i): {} for c, layout, first, count in batches() for i in range(count)}
    for row in rows:
        group = groups[region_report.key(row)]
        if row["arm"] in group:
            raise ValueError("duplicate arm")
        group[row["arm"]] = row
    if any(group.keys() != set(arms) for group in groups.values()):
        raise ValueError("incomplete study")
    return groups


def summarize(sets, arms):
    summary, pairs = [], []
    for (condition, layout), batch in sets.items():
        common = dict(condition=condition, layout=layout)
        by_arm = {a: [g[a] for g in batch] for a in arms}
        for arm, rows in by_arm.items():
            scores = leg_report.totals(rows)
            scores.update(contact_s=sum(float(r["contact_s"]) for r in rows),
                          edge=sum(r["stop"] == "edge" for r in rows),
                          forced_on=sum(r["stop"] != "rest" and float(r["loaded"]) >= .5 for r in rows))
            summary.append(dict(**common, arm=arm, **scores))
        for base, arm in combinations(by_arm, 2):
            for name in region_report.METRICS:
                delta = [int(g[arm][name]) - int(g[base][name]) for g in batch]
                pairs.append(dict(**common, arm=arm, base=base, metric=name, n=len(batch), added=delta.count(1),
                                  removed=delta.count(-1), net=sum(delta)))
    return summary, pairs


def report(out, prior, audit):
    rows = guard_report.read(out / "returns.tsv")
    groups = index(rows)
    check(rows, prior)
    if audit:
        leg_report.audit(rows, out)
        write(out / "histories.tsv", list(compare(out, groups)))
    sets = {(c, k): [v for key, v in groups.items() if key[:2] == (c, k)]
            for c, k in correction_trial.GROUPS}
    sets["ordinary", "chair+wall"] = sets["ordinary", "chair"] + sets["ordinary", "wall"]
    sets["stress", "all"] = [g for (c, _), batch in sets.items() if c in ("silent", "blind") for g in batch]
    for (condition, layout), batch in sets.items():
        gains = sum(int(g["region"]["touch"]) and bool(clean_set(g)) for g in batch)
        print(condition, layout, "any rescue", gains, "of", sum(int(g["region"]["touch"]) for g in batch))
    summary, pairs = summarize(sets, ARMS)
    write(out / "summary.tsv", summary)
    write(out / "pairs.tsv", pairs)
    opportunities = []
    for (condition, layout, seed), group in groups.items():
        ref, choices = group["region"], clean_set(group)
        opportunities.append(dict(condition=condition, layout=layout, seed=seed, walk=ref["walk"],
                                  bend=ref["bend"], goal=ref["goal"], touch=ref["touch"], hit=ref["hit"],
                                  clean=ref["clean"], obstacle=ref["obstacle"], choices=",".join(choices),
                                  rescued=int(int(ref["touch"]) and bool(choices))))
    write(out / "opportunities.tsv", opportunities)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("prior", type=Path, help="exp318 controls")
    parser.add_argument("--audit", action="store_true", help="check physics traces and compare observation histories")
    args = parser.parse_args()
    report(args.out, args.prior, args.audit)
