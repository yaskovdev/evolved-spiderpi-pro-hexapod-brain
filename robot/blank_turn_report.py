"""Exp412. Score complete returns, including those on which there was no opportunity to move."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from robot import flank_report, frozen_sweep_trial, leg_trial, shared_trial

BASES = frozen_sweep_trial.CONTROLS
METRICS = (*flank_report.METRICS, "confirmed", "departed", "touched_before", "first_lower", "rest", "fall", "seconds")


def indexed(path):
    from robot import guard_report, region_report

    rows = guard_report.read(path)
    result = {(r["room"], *region_report.key(r), r["arm"]): r for r in rows}
    if len(result) != len(rows):
        raise ValueError(f"duplicate result in {path}")
    return result


def score(row, audit):
    loaded = int(audit["walking_ms"]) + int(audit["lowering_ms"]) > 0
    if int(row["hit"]) and not loaded or row["arm"] == "still" and (int(row["touch"]) or loaded):
        raise ValueError("invalid load")
    result = dict(row, audit=audit, any_load=int(loaded), any_clean=int(loaded and not int(row["touch"])),
                  departed=int(bool(row["bend"])), rest=int(row["stop"] == "rest"), fall=int(row["stop"] == "fall"))
    return flank_report.score(result)


def collect(directory, out):
    from robot import blank_turn, guard_report, midpost_report, region_report, speed_loop_report

    runs, audit = (indexed(out / name) for name in ("returns.tsv", "audit.tsv"))
    choices = iter(guard_report.read(out / "choices.tsv"))
    sets = defaultdict(list)
    for room, source in (("gate", "exp397"), ("centre", "exp409/centre")):
        root = directory.parent / source
        old, checks = (speed_loop_report.indexed(root / name) for name in ("returns.tsv", "audit.tsv"))
        for key in shared_trial.keys():
            c = next(choices)
            if room != c["room"] or key != region_report.key(c):
                raise ValueError("unmatched decision")
            case = {a: score(old[*key, a], checks[*key, a]) for a in BASES}
            case["choice"] = c
            ref = case["spinhold"]
            for a in ("spinhold", *blank_turn.ARMS):
                if a != "spinhold" and not c["reveal"]:
                    case[a] = ref
                    continue
                r, check = runs.pop((room, *key, a)), audit.pop((room, *key, a))
                if a == "spinhold":
                    if any(r[k] != v for k, v in old[*key, a].items()):
                        raise ValueError("changed SpinHold")
                elif (not c["tick"] or c["tick"] != check["change_tick"] or
                      any(r[k] != ref[k] for k in ("walk", "heading", "distance", "masked", "offset", "ghost"))):
                    raise ValueError("unpaired intervention")
                case[a] = score(r, check)
            condition = key[0].split("-")[-1] + "-" + key[1].split("-")[-1]
            sets[condition, room].append(case)
    if next(choices, None) or runs or audit:
        raise ValueError("extra motion or decision")
    midpost_report.check_prior(out / "controls.tsv", sets, flank_report.METRICS, BASES)
    return sets


def steps(batch):
    from robot import return_body

    tried = [g for g in batch if g["choice"]["tick"]]
    took = [g for g in tried if g["choice"]["reveal"]]
    two = [g for g in took if g["choice"]["left"] and g["choice"]["right"]]
    result = dict(tried=len(tried), took=len(took), both=len(two),
                  differ=sum(g["choice"]["space"] != g["choice"]["reveal"] for g in two))
    for name in ("minimum", "total", "clearance"):
        result[name] = result[name + "_changed"] = 0
    result["both_zero"] = 0
    for g in two:
        c = g["choice"]
        left, right = [[int(c[f"{side}_{k}"]) for k in ("echo5", "echo10", "both5", "both10")]
                       for side in ("left", "right")]
        result["both_zero"] += min(left) == min(right) == 0
        name = "minimum" if min(left) != min(right) else "total" if sum(left) != sum(right) else "clearance"
        result[name] += 1
        result[name + "_changed"] += c["space"] != c["reveal"]
    for arm in ("pause", "space", "reveal"):
        complete = [g for g in took if int(g[arm]["audit"]["override"]) == 2 * return_body.HZ]
        result[arm + "_full"] = len(complete)
        result[arm + "_touch"] = sum(int(g[arm]["audit"]["during"]) for g in took)
        if arm != "pause":
            cm = [int(g["choice"][arm]) * float(g[arm]["audit"]["lateral_cm"]) for g in complete]
            result[arm + "_cm"] = np.median(cm) if cm else None
    return result


def transitions(batch, arm, base):
    from robot import decoy_report

    result = defaultdict(int)
    for g in batch:
        a, b = g[base], g[arm]
        decoy_report.transitions(result, a, b)
        for field in ("confirmed", "departed"):
            change = int(b[field]) - int(a[field])
            result["added_" + field] += change > 0
            result["lost_" + field] += change < 0
        change = int(b["confirmed"]) - int(a["confirmed"])
        for tag, selected, r in (("new", change > 0, b), ("old", change < 0, a)):
            for k in ("departed", "touch", "hit", "clean", "any_load", "any_clean", "near", "timeout"):
                result[f"{tag}_{k}"] += selected * int(r[k])
    return result


def report(directory, out):
    leg_trial.controller(directory)
    from robot import blank_turn, width_pair_report
    from robot.mat_replay import write

    sets = collect(directory, out)
    arms = (*BASES, *blank_turn.ARMS)
    contrasts = [(a, b) for a in blank_turn.ARMS for b in arms[:arms.index(a)]]
    write(out / "summary.tsv", list(flank_report.totals(sets, METRICS, arms=arms)))
    write(out / "steps.tsv", [dict(condition=c, room=r, n=len(g), **steps(g)) for (c, r), g in sets.items()])
    write(out / "changes.tsv", [dict(condition=c, room=r, n=len(g), arm=a, base=b, **transitions(g, a, b))
                                for (c, r), g in sets.items() for a, b in contrasts])
    write(out / "intervals.tsv", list(width_pair_report.intervals(sets, seed=412, contrasts=contrasts,
                                                                 metrics=METRICS)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297 alongside exp397 and exp409")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    report(args.directory, args.out)
