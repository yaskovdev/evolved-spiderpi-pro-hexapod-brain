"""Exp341. Keep all headings and furniture versions of a draw together in each comparison."""
import argparse
from collections import defaultdict
import math
from pathlib import Path

import numpy as np

from robot import bend_report, four_post_report, guard_report, leg_report, region_report, speed_loop_report
from robot import staged_audit, staged_trial as trial, width_pair_report
from robot.mat_replay import write

CONTRASTS = (("joint", "residual"), ("joint", "region"), ("joint", "stock"), ("joint", "slow"),
             ("joint", "taper"), ("joint", "seek"), ("joint", "wait"), ("joint", "spinhold"),
             ("seek", "residual"), ("taper", "residual"), ("wait", "region"), ("spinhold", "region"))
COUNTS = ("walking", "lowering", "any_load", "any_clean", "held", "held_clean", "moved_before", "touched_before",
          "triggered", "changed_search", "changed_turn", "searching", "turning", "unconfirmed_timeout")


def index(out, *, schedule=trial.batches, reference="independent-ordinary", draw=trial.draw, arms=trial.ARMS):
    groups = bend_report.index(guard_report.read(out / "returns.tsv"), schedule, arms)
    for key, g in groups.items():
        _, layout, seed = key
        ref = g["region"]
        if layout == "patch":
            ref = groups[reference, layout, seed]["region"]
        else:
            start, _, mask, ghost = draw(seed, layout)
            if (not math.isclose(float(ref["distance"]), start["dx"]) or
                    not math.isclose(float(ref["heading"]), math.remainder(math.radians(start["heading"]), math.tau))
                    or ref["masked"] != "".join(map(str, mask.astype(int))) or int(ref["ghost"]) != ghost
                    or int(ref["hidden"]) != mask.all() or ref["walk"] != start["walk"]):
                raise ValueError(f"changed held-out draw {key}")
        for arm, row in g.items():
            if any(row[k] != ref[k] for k in ("walk", "offset", "masked", "heading", "distance", "hidden", "ghost")):
                raise ValueError(f"changed start {key} {arm}")
            if row["stop"] not in (*leg_report.STOPS, "edge") or bool(row["mark_tick"]) != bool(int(row["confirmed"])):
                raise ValueError("wrong stop or confirmation")
            if arm in trial.SEARCH and int(row["moved_before"]):
                raise ValueError("moved before confirmation")
            if (arm == "still") != (row["stop"] == "still"):
                raise ValueError("wrong standing control")
    return groups


def measures(row, event):
    walking, lowering = (int(event[k]) > 0 for k in ("walking_ms", "lowering_ms"))
    held, clear = float(row["loaded"]) >= .5, not int(row["touch"])
    if held and not lowering or row["arm"] == "still" and (walking or lowering or not clear):
        raise ValueError("invalid physical result")
    if not row["trigger_tick"] and event["search_change"] or not row["handoff"] and event["turn_change"]:
        raise ValueError("motion changed outside the decision window")
    return dict(walking=walking, lowering=lowering, any_load=walking or lowering, any_clean=clear and (walking or lowering),
                held=held, held_clean=clear and held, triggered=bool(row["trigger_tick"]),
                changed_search=bool(event["search_change"]), changed_turn=bool(event["turn_change"]),
                searching=int(event["searches"]) > 0, turning=int(event["turns"]) > 0,
                unconfirmed_timeout=row["stop"] == "timeout" and not row["mark_tick"])


def collect(groups, out):
    audit = speed_loop_report.indexed(out / "audit.tsv")
    sets = defaultdict(list)
    for key, g in groups.items():
        condition, layout, _ = key
        for arm, row in g.items():
            row.update(measures(row, audit.pop((*key, arm))))
        sections = (layout,) if layout == "patch" else ("all", *layout.split("-"), layout)
        for section in sections:
            sets[condition, section].append(g)
    if audit:
        raise ValueError("unpaired audit rows")
    return sets


def summarize(sets, arms=trial.ARMS):
    summary, pairs = bend_report.summarize(sets, arms)
    for r in summary:
        batch = [g[r["arm"]] for g in sets[r["condition"], r["layout"]]]
        r.update({k: sum(int(a[k]) for a in batch) for k in COUNTS})
        r["search_s"] = sum(float(a["search_s"]) for a in batch)
        r["handoffs"] = sum(bool(a["handoff"]) for a in batch)
        if r["layout"] in ("all", "patch") and r["arm"] in ("region", "residual", "joint", "wait", "spinhold"):
            print(*(r[k] for k in ("condition", "arm", "touch", "hit", "clean", "any_load", "contact_s", "timeout")))
    return summary, pairs


def report(out, verify, workers):
    groups = index(out)
    if verify:
        staged_audit.audit(out, *verify, groups, workers)
    sets = collect(groups, out)
    summary, pairs = summarize(sets)
    intervals = width_pair_report.intervals(sets, seed=341, contrasts=CONTRASTS, metrics=four_post_report.METRICS)
    for name, data in (("summary", summary), ("pairs", pairs), ("intervals", list(intervals))):
        write(out / f"{name}.tsv", data)
    print(len(groups), "starts,", len(groups) * len(trial.ARMS), "scored motions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--audit", nargs=2, type=Path, metavar=("EXP315", "EXP328"))
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    report(args.out, args.audit, args.workers)
