"""Exp380. Score unchanged approaches too. Pair every intervention with the same original start."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from robot import early_trial, frozen_sweep_report, heading_trial, leg_trial, rank_report, rank_trial

METRICS = (*rank_report.METRICS, "held", "held_clean", "timeout", "near", "seconds")
EXTRA = ("early_echo", "turn_contact", "rotate_s", "unseen")


def collect(directory, out, pilot, audit, workers):
    leg_trial.controller(directory)
    from robot import heading_audit, leg_report, speed_loop_report, waypoint_heading

    train = directory.parent / "exp360/train"
    original = rank_trial.index(train, "train")
    frozen_sweep_report.join(train, original, extras=())
    records = speed_loop_report.indexed(out / "returns.tsv")
    common = ("walk", "heading", "distance", "masked", "offset", "ghost", "hidden", "mark_tick", "trigger_tick",
              "used", "scan_s", "gap", "intrusion_cm", "goal", "bend")
    groups = {}
    for key in heading_trial.keys(pilot):
        ref = original[key]["spinhold"]
        g = groups[key] = {"spinhold": ref.copy()}
        if float(ref["bend"] or 0.):
            for arm in waypoint_heading.ARMS:
                r = g[arm] = records.pop((*key, arm))
                if any(r[k] != ref[k] for k in common):
                    raise ValueError(f"changed start or plan: {key} {arm}")
                if r["stop"] not in leg_report.STOPS or r["stop"] == "still":
                    raise ValueError("unknown stop")
                if (float(r["seconds"]) > early_trial.SECONDS or
                        r["stop"] == "timeout" and float(r["seconds"]) != early_trial.SECONDS):
                    raise ValueError("changed deadline")
    if records:
        raise ValueError("unexpected heading intervention")
    if audit:
        heading_audit.audit(directory, out, groups, workers)
    frozen_sweep_report.join(out, groups, extras=waypoint_heading.ARMS)
    sets = defaultdict(list)
    for k, g in groups.items():
        old = original[k]
        if any(g["spinhold"]["audit"][m] != old["spinhold"]["audit"][m] for m in ("walking_ms", "lowering_ms")):
            raise ValueError("different original load")
        for a in early_trial.prior.CONTROLS:
            g.setdefault(a, old[a])
        for a, r in g.items():
            held = float(r["loaded"]) >= .5
            r.update(held=int(held), held_clean=int(held and not int(r["touch"])),
                     timeout=int(r["stop"] == "timeout"), near=int(r["stop"] == "near"))
            if a in ("spinhold", *waypoint_heading.ARMS):
                e = r["audit"]
                if bool(e["phase"]) != bool(int(r["touch"])) or e["departure"] != g["spinhold"]["audit"]["departure"]:
                    raise ValueError("invalid contact phase or departure")
                r.update(early_echo=int(int(e["post"]) > 0), turn_contact=int(e["phase"] == "turn"),
                         rotate_s=float(e["rotate_s"]), unseen=int(e["unseen"]))
        sets[k[0].split("-")[-1]].append(g)
    return sets


def totals(batch, arm, metrics):
    return np.array([[float(g[arm][m]) for m in metrics] for g in batch])


def flows(mode, batch, arm):
    before = [g["spinhold"] for g in batch]
    after = [g[arm] for g in batch]
    moved = [r for r in after if float(r["bend"] or 0.)]
    result = dict(mode=mode, arm=arm, bends=len(moved), changed=sum(bool(r["audit"]["change"]) for r in moved),
                  rotated=sum(r["rotate_s"] > 0 for r in moved))
    for phase in ("before", "turn", "walk", "final", "lower"):
        result[phase] = sum(r["audit"]["phase"] == phase for r in moved)
    for metric in ("touch", "hit", "clean", "any_load", "any_clean", "timeout", "early_echo"):
        d = [int(y[metric]) - int(x[metric]) for x, y in zip(before, after, strict=True)]
        result["added_" + metric], result["lost_" + metric] = d.count(1), d.count(-1)
    result["safe_to_touch"] = sum(rank_report.outcome(x) == "safe_stop" and int(y["touch"])
                                  for x, y in zip(before, after, strict=True))
    result["clean_to_touch"] = sum(int(x["clean"]) and int(y["touch"]) for x, y in zip(before, after, strict=True))
    result["touch_to_clean"] = sum(int(x["touch"]) and int(y["clean"]) for x, y in zip(before, after, strict=True))
    return result


def report(directory, out, pilot, audit, workers):
    sets = collect(directory, out, pilot, audit, workers)
    from robot import waypoint_heading
    from robot.mat_replay import write

    variants = ("spinhold", *waypoint_heading.ARMS)
    arms = (*early_trial.prior.CONTROLS, *waypoint_heading.ARMS)
    rng = np.random.default_rng(380)
    samples = {}
    for mode, batch in sets.items():
        n = len(batch)
        w = rng.multinomial(n, np.full(n, 1. / n), size=10000).astype(float)
        samples[mode] = {a: w @ totals(batch, a, METRICS + EXTRA) for a in variants}
    sets["both+mixed"] = sets["both"] + sets["mixed"]
    samples["both+mixed"] = {a: x + samples["mixed"][a] for a, x in samples["both"].items()}
    summary, changes, intervals = [], [], []
    for mode, batch in sets.items():
        info = dict(mode=mode, n=len(batch))
        for a in arms:
            fields = METRICS + EXTRA if a in variants else METRICS
            row = dict(**info, arm=a, **dict(zip(fields, totals(batch, a, fields).sum(axis=0), strict=True)))
            summary.append({**dict.fromkeys((*info, "arm", *METRICS, *EXTRA)), **row})
            if a in variants:
                changes.append(flows(mode, batch, a))
            if mode == "both+mixed":
                print(a, *(round(row[k], 3) for k in fields))
        for base, arm in (("spinhold", "path"), ("spinhold", "shim"), ("spinhold", "align"),
                          ("path", "align"), ("shim", "align")):
            fields = METRICS + EXTRA
            net = (totals(batch, arm, fields) - totals(batch, base, fields)).sum(axis=0)
            low, high = np.percentile(samples[mode][arm] - samples[mode][base], [2.5, 97.5], axis=0)
            for i, metric in enumerate(fields):
                intervals.append(dict(**info, base=base, arm=arm, metric=metric, net=net[i], low=low[i], high=high[i]))
    write(out / "summary.tsv", summary)
    write(out / "flows.tsv", changes)
    write(out / "intervals.tsv", intervals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    report(args.directory, args.out, args.pilot, args.audit, args.workers)
