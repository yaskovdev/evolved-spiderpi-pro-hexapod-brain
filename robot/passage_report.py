"""Exp346. Paired policy and clock effects, keeping the four versions of each draw together."""
import argparse
from collections import Counter
from pathlib import Path

from robot import four_post_report, guard_report, passage_trial as trial, staged_report, staged_trial, width_pair_report
from robot.mat_replay import write

CANDIDATES = ("joint", "spinhold")
CONTROLS = ("region", "residual", "stock", "slow", "taper", "seek", "wait")
CONTRASTS = (*((a, b) for a in CANDIDATES for b in CONTROLS), CANDIDATES)


def switches(out, groups):
    pending = {(c, layout, seed, arm) for c, layout, seed in groups if "-lag-" in c for arm in staged_trial.ARMS}
    for r in guard_report.read(out / "switches.tsv"):
        camera, echo, arm = r["camera"], r["echo"], r["arm"]
        key = r["layout"], int(r["seed"])
        c = f"{camera}-lag-{echo}"
        pending.remove((c, *key, arm))
        a, b = groups[f"{camera}-now-{echo}", *key][arm], groups[c, *key][arm]
        read, action = r["first_read"], r["first_action"]
        if bool(read) != bool(r["source"]) or action and (not read or int(read) > int(action)):
            raise ValueError("out of order camera report")
        if not action and any(a[k] != b[k] for k in ("seconds", "contact_s", "loaded", "hit", "clean", "any_load")):
            raise ValueError("different physical outcome without a changed action")
        b["switch"] = r
    if pending:
        raise ValueError("incomplete clock comparisons")


def comparisons(groups, sets):
    for (condition, section), batch in sets.items():
        camera, clock, echo = condition.split("-")
        pairs = list(CONTRASTS)
        paired = batch
        if clock == "lag":
            pairs.extend((a, f"{a}-now") for a in staged_trial.ARMS)
            paired = []
            for g in batch:
                ref = g["region"]
                now = groups[f"{camera}-now-{echo}", ref["layout"], int(ref["seed"])]
                paired.append(dict(g, **{f"{a}-now": r for a, r in now.items()}))
        for r in width_pair_report.intervals({(condition, section): paired}, seed=346,
                                             contrasts=pairs, metrics=four_post_report.METRICS):
            a, b, k = r["arm"], r["base"], r["metric"]
            delta = [float(g[a][k]) - float(g[b][k]) for g in paired]
            yield dict(**r, increased=sum(d > 0 for d in delta), decreased=sum(d < 0 for d in delta))


def timing(sets):
    for (condition, section), batch in sets.items():
        if "-lag-" not in condition:
            continue
        for arm in staged_trial.ARMS:
            events = [g[arm]["switch"] for g in batch]
            sources = Counter(r["source"] for r in events)
            changed = [r for r in events if r["first_action"]]
            yield dict(condition=condition, layout=section, arm=arm, n=len(batch), same=sources[""],
                       walls=sources["walls"], disc=sources["disc"], both=sources["both"], changed=len(changed),
                       immediate=sum(r["first_action"] == r["first_read"] for r in changed))


def report(out):
    groups = staged_report.index(out, schedule=trial.batches, draw=trial.draw)
    sets = staged_report.collect(groups, out)
    switches(out, groups)
    summary, pairs = staged_report.summarize(sets)
    for name, rows in (("summary", summary), ("pairs", pairs), ("intervals", list(comparisons(groups, sets))),
                       ("timing", list(timing(sets)))):
        write(out / f"{name}.tsv", rows)
    print(len(groups), "starts,", len(groups) * len(staged_trial.ARMS), "motions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    report(parser.parse_args().out)
