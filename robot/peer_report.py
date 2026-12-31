"""Exp384. Separate the benefit of revising a decision from that of taking a step."""
import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from robot import delivery_report, flank_report, frozen_sweep_report, leg_trial, peer_audit, peer_trial as trial

ARMS = (*trial.CONTROLS, *trial.ARMS)
CONTRASTS = (("peer-read", "peer-keep"), ("turn-read", "turn-keep"), ("peer-read", "turn-read"),
             ("peer-keep", "turn-keep"), ("peer-keep", "rank"), ("turn-keep", "rank"), ("turn-read", "rank"),
             *(("peer-read", a) for a in trial.CONTROLS))
INTERACTION = ("peer-gain", "turn-gain")


def gains(group, metrics):
    for motion in trial.MOTIONS:
        keep, read = (group[f"{motion}-{rule}"] for rule in ("keep", "read"))
        group[f"{motion}-gain"] = {m: float(read[m]) - float(keep[m]) for m in metrics}


def changes(out, active):
    from robot import guard_report, region_report

    rows = guard_report.read(out / "changes.tsv")
    moved = {(region_report.key(r), r["arm"], r["base"]): bool(r["tick"]) for r in rows}
    if len(rows) != len(moved):
        raise ValueError("duplicate change")
    expected = {(key, a, b) for key in active for b, a in combinations(("rank", *trial.ARMS), 2)}
    if moved.keys() != expected:
        raise ValueError("unmatched command comparison")
    return moved


def reveal(left, right, histories, motion):
    from robot import echo_clock, post_pair_report, region_report

    before, after = histories["first"], histories[motion]
    keys = [region_report.key(r) for r in (left, right)]
    same = all(k in before for k in keys) and post_pair_report.same_inputs(*(before[k] for k in keys))
    paired = all(k in after for k in keys)
    tick = None
    if same and paired:
        a, b = (after[k] for k in keys)
        if a[1].shape != b[1].shape:
            raise ValueError("unmatched scan lengths")
        first = []
        for x, y, stride in zip(a[:2], b[:2], (echo_clock.EVERY, echo_clock.HZ), strict=True):
            unequal = (x != y) & ~(np.isnan(x) & np.isnan(y))
            times = np.flatnonzero(unequal.any(axis=1))
            if len(times):
                first.append(int(times[0]) * stride + (stride if stride == echo_clock.HZ else 0))
        tick = min(first, default=None)
        np.testing.assert_array_equal(a[2][:tick], b[2][:tick])
        if tick is None and any(left[f] != right[f] for f in ("goal", "bend", "second")):
            raise ValueError("changed plan on identical reports")
    hits = [round(float(r["first_s"]) * 500) for r in (left, right) if r["first_s"]]
    early = tick is not None and (not hits or tick * region_report.STEPS <= min(hits))
    different = any(left.get(f) != right.get(f) for f in ("goal", "bend", "second"))
    return dict(same_first=int(same), both_probed=int(paired), different_tick=tick, early=int(early),
                split_plan=int(early and different))


def collect(directory, out, pilot):
    from robot import post_pair_report, region_report

    old = trial.reference(directory, pilot)
    originals, active = trial.index(directory, out, pilot)
    peer_audit.verify_choices(out, active)
    frozen_sweep_report.join(old, originals, extras=())
    frozen_sweep_report.join(out, active, extras=())
    moved = changes(out, active)
    histories = {m: post_pair_report.load(out / f"{m}.npz") for m in trial.MOTIONS}
    histories["first"] = post_pair_report.load(old / "histories.npz")
    for m in trial.MOTIONS:
        if histories[m].keys() != {k for k, g in active.items() if g[m + "-read"]["choice"]}:
            raise ValueError("different population of second choices")
    cases, sets, paired, details = {}, defaultdict(list), defaultdict(list), []
    for key, source in originals.items():
        condition, layout, seed = key
        room, stream = layout.split("-")
        name = condition.split("-")[-1] + "-" + stream
        g = cases[key] = {a: flank_report.score(trial.prior.selected(source, a)) for a in trial.CONTROLS}
        for a in trial.ARMS:
            g[a] = flank_report.score(active[key][a]) if key in active else g["rank"]
        gains(g, flank_report.METRICS)
        sets[name, room].append(g)
        if room != "open":
            sets[name, "busy"].append(g)
        if room == "right":
            left = cases[condition, "left-" + stream, seed]
            joint = {a: flank_report.together(left[a], g[a]) for a in ARMS}
            gains(joint, flank_report.PAIRED)
            paired[name, "paired"].append(joint)
            for motion in trial.MOTIONS:
                arm = motion + "-read"
                event = reveal(left[arm], g[arm], histories, motion)
                details.append(dict(condition=name, motion=motion, seed=seed, **event,
                                    keep=joint[motion + "-keep"]["two_clean"], read=joint[arm]["two_clean"]))
    flows = []
    for (c, layout), batch in sets.items():
        for a, b in CONTRASTS:
            delta = delivery_report.transitions(batch, a, b)
            changed = None
            if b in ("rank", *trial.ARMS):
                changed = sum(moved.get((region_report.key(g[a]), a, b), False) for g in batch)
            flows.append(dict(condition=c, layout=layout, arm=a, base=b, changed=changed, **delta))
    return sets, paired, details, flows


def probes(sets):
    for (name, layout), batch in sets.items():
        for motion in trial.MOTIONS:
            arm = motion + "-read"
            rows = [g[arm] for g in batch if g[arm]["arm"] == arm]
            records = [r["audit"] for r in rows]
            complete = [r for r in records if int(r["complete"])]
            plans = [(g[motion + "-keep"], g[arm]) for g in batch if g[arm]["arm"] == arm and g[arm]["choice"]]
            yield dict(condition=name, layout=layout, motion=motion, n=len(batch), probes=len(rows),
                       complete=len(complete), plans=len(plans),
                       peak_cm=np.median([float(r["peak_cm"]) for r in complete]) if complete else None,
                       drift_cm=np.median([float(r["drift_cm"]) for r in complete]) if complete else None,
                       contacts=sum(int(r["probe_contact"]) for r in records),
                       new=sum(int(r["new_in_probe"]) for r in records),
                       goals=sum(a["goal"] != b["goal"] for a, b in plans),
                       paths=sum((a["bend"], a["second"]) != (b["bend"], b["second"]) for a, b in plans),
                       reversed=sum(float(a["bend"]) * float(b["bend"]) < 0. for a, b in plans))


def report(directory, out, pilot):
    leg_trial.controller(directory)
    from robot import width_pair_report
    from robot.mat_replay import write

    sets, paired, details, flows = collect(directory, out, pilot)
    intervals = []
    for name, data, metrics in (("summary", sets, flank_report.METRICS), ("joint", paired, flank_report.PAIRED)):
        totals = list(flank_report.totals(data, metrics, ARMS))
        write(out / f"{name}.tsv", totals)
        intervals.extend(width_pair_report.intervals(data, seed=384, contrasts=(*CONTRASTS, INTERACTION),
                                                     metrics=metrics))
        for r in totals:
            if r["layout"] == "busy" and r["arm"] in ("rank", *trial.ARMS):
                print(r["condition"], r["arm"], *(int(r[k]) for k in metrics[:5]))
    for table, rows in (("probes", list(probes(sets))), ("pairs", details), ("flows", flows),
                        ("intervals", intervals)):
        write(out / f"{table}.tsv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    report(args.directory, args.out, args.pilot)
