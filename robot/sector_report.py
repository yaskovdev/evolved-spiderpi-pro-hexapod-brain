"""Exp362. Keep all approaches, resampling all streams and both weak echoes of a draw together."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from robot import frozen_sweep_choices, frozen_sweep_report as prior, leg_trial, sector_audit, sector_blocks
from robot import sector_trial as trial


def exposure(plans):
    from robot import sector_replay

    for seed, plan in plans.items():
        for stream, frames in plan.items():
            events = sector_replay.events(frames[None])
            repeat = events["repeat"][0]
            within = np.arange(len(frames)) % sector_blocks.WIDTH != 0
            yield dict(seed=seed, stream=stream, near=events["near"].sum(), broad=events["broad"].sum(),
                       blank=events["blank"].sum(), within=repeat[within].sum(), between=repeat[~within].sum())


def cells(groups):
    sets = defaultdict(list)
    paired = defaultdict(dict)
    for (condition, layout, seed), group in groups.items():
        mode = condition.split("-")[-1]
        size, stream = layout.split("-")[2:]
        for setting in (mode, "both+mixed") if mode in ("both", "mixed") else (mode,):
            sets[setting, f"{size}-{stream}"].append(group)
            block = paired[setting, size].setdefault((mode, seed), {})
            for arm in prior.ARMS:
                block[f"{stream}-{arm}"] = group[arm]
    for key, draws in paired.items():
        for block in draws.values():
            block["region"] = ref = block["native-region"]
            for stream in sector_blocks.STREAMS:
                row = block[f"{stream}-region"]
                if any(row[k] != ref[k] for k in ("condition", "seed", "heading", "distance", "masked", "ghost")):
                    raise ValueError("different start or input setting")
        paired[key] = list(draws.values())
    return sets, paired


def switches(out, groups):
    from robot import guard_report, region_report

    seen = set()
    totals = defaultdict(lambda: defaultdict(int))
    for row in guard_report.read(out / "switches.tsv"):
        seed, mode, room = int(row["seed"]), row["mode"], row["room"]
        arm, base, stream = row["arm"], row["base"], row["stream"]
        key = seed, mode, room, arm, base, stream
        if key in seen or (base, stream) not in sector_audit.EDGES or arm not in prior.ARMS:
            raise ValueError(f"unexpected pair {key}")
        seen.add(key)
        a, b = (groups[f"view-mid-{mode}", trial.layout(seed, room, s), seed][arm] for s in (base, stream))
        touch = min((round(500 * float(r["first_s"])) for r in (a, b) if r["first_s"]), default=None)
        command = int(row["first_action"]) if row["first_action"] else None
        early = command is not None and (touch is None or command * region_report.STEPS <= touch)
        if (command is not None and (not row["first_read"] or int(row["first_read"]) > command)
                or row["first_touch_sample"] != ("" if touch is None else str(touch))
                or int(row["before_contact"]) != early):
            raise ValueError(f"wrong order of events: {key}")
        for setting in (mode, "both+mixed") if mode in ("both", "mixed") else (mode,):
            counts = totals[setting, room, base, stream, arm]
            counts["n"] += 1
            counts["exposed"] += bool(row["first_read"])
            counts["changed"] += command is not None
            counts["early"] += early
            for metric in prior.METRICS[:-1]:
                d = int(b[metric]) - int(a[metric])
                if d and (command is None or metric == "touch" and not early):
                    raise ValueError(f"unexplained outcome change {key} {metric}")
                counts["added_" + metric] += d > 0
                counts["lost_" + metric] += d < 0
    if len(seen) * len(sector_blocks.STREAMS) != len(groups) * len(sector_audit.EDGES) * len(prior.ARMS):
        raise ValueError("incomplete set of motion pairs")
    for (mode, room, base, stream, arm), counts in totals.items():
        yield dict(condition=mode, room=room, base=base, stream=stream, arm=arm, **counts)


def summarize(out, groups, plans):
    from robot import bend_report, width_pair_report
    from robot.mat_replay import write

    sets, paired = cells(groups)
    summary, pairs = bend_report.summarize(sets, prior.ARMS)
    for row in summary:
        batch = sets[row["condition"], row["layout"]]
        for k in ("any_load", "any_clean"):
            row[k] = sum(g[row["arm"]][k] for g in batch)
    coverage = [dict(condition=c, layout=s, n=len(b), **prior.coverage(b)) for (c, s), b in sets.items()]
    controls = [(f"{s}-lookplan", f"{s}-{arm}") for s in sector_blocks.STREAMS
                for arm in prior.ARMS if arm != "lookplan"]
    channels = [(f"{s}-{a}", f"{base}-{a}") for base, s in sector_audit.EDGES for a in prior.ARMS]
    intervals = width_pair_report.intervals(paired, seed=362, contrasts=controls + channels, metrics=prior.METRICS)
    for name, rows in (("exposure", list(exposure(plans))), ("summary", summary), ("pairs", pairs),
                       ("coverage", coverage), ("motions", list(switches(out, groups))), ("intervals", list(intervals))):
        write(out / f"{name}.tsv", rows)
    for r in summary:
        if r["condition"] == "both+mixed" and r["arm"] in ("region", "spinhold", "lookplan"):
            print(r["layout"], r["arm"], *(r[k] for k in prior.METRICS))


def report(directory, out, audit, workers):
    leg_trial.controller(directory)
    plans = sector_audit.schedule(directory, out)
    groups = prior.index(out, schedule=trial.keys, draw=trial.draw)
    if audit:
        sector_audit.audit(directory, out, groups, plans, workers)
    frozen_sweep_choices.verify(out, groups)
    prior.join(out, groups)
    summarize(out, groups, plans)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297")
    parser.add_argument("out", type=Path)
    parser.add_argument("--audit", action="store_true", help="rebuild all inputs, choices and contacts from motion")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    report(args.directory, args.out, args.audit, args.workers)
