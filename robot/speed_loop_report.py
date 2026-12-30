"""Exp339. Check the gait actually sent at each echo and pair complete outcomes, not warnings."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from robot import approach_replay, bend_report, echo_clock, guard_report, leg_report, region_report, return_scan
from robot import sonar_approach, speed_loop_trial as trial, width_pair_report
from robot.floor_replay import live_brain
from robot.mat_replay import write

ARMS = (*trial.prior.CONTROLS, "base", "fixed", "long", "stock_sent", "sent")
CONTRASTS = (("sent", "base"), ("fixed", "base"), ("long", "base"), ("stock_sent", "stock"),
             ("sent", "fixed"), ("sent", "stock_sent"), ("sent", "region"))


def project(rule, demands, samples):
    if len(samples) < len(demands):
        raise ValueError("gait without a sonar tick")
    out = []
    for demand, reading in zip(demands, samples):
        command = demand
        if rule == "fixed":
            command = (0., 1., 0.) if demand[1] > 0. else (0., 0., 0.)
        out.append(approach_replay.reference(command, reading[3], 3 if rule == "long" else 2, sonar_approach.SPEEDS))
    return np.asarray(out)


def verify(rule, first, ref, track):
    every, hz = echo_clock.EVERY, echo_clock.HZ
    old = ref["action"][::every, :3]
    if first is not None:
        trial.match(ref, track, first)
        old = old[:first + 1]
    planned = project(rule, old, ref["signal"])
    cuts = np.flatnonzero(planned < 1.)
    if (int(cuts[0]) if len(cuts) else None) != first:
        raise ValueError("wrong first change")
    acts, samples = track["action"], track["signal"]
    demands = track.get("demand", old)
    fractions = planned if first is None else project(rule, demands, samples)
    n = len(acts)
    if len(demands) != (n + every - 1) // every or len(samples) not in (len(demands), n // every + 1):
        raise ValueError("unexpected sampling clock")
    held = np.repeat(demands[::return_scan.RATE], return_scan.RATE, axis=0)[:len(demands)]
    np.testing.assert_array_equal(held, demands)
    expected = np.repeat(demands * fractions[:, None], every, axis=0)[:n]
    np.testing.assert_array_equal(acts[:, :3], expected)
    if np.any((samples[:len(demands), 3] < .25) & (demands[:, 1] > 0.)):
        raise ValueError("forward demand not stopped")
    if first is None:
        return dict(samples=len(old), cuts=0, half=0, scan=0, fraction=None, next_echo=None, new_echo=None)
    pose = live_brain.Pose()
    pose.heading = samples[0, 2]
    reported = []
    for i, sample in enumerate(samples[1:]):
        pose.walked(acts[i * every, :3], pose.heading, sample[2], every / hz)
        reported.append(pose.pos.copy())
    np.testing.assert_array_equal(np.array(reported).reshape(-1, 2), samples[1:, :2])
    count = min(len(ref["signal"]), len(samples))
    difference = np.flatnonzero(ref["signal"][:count, 3] != samples[:count, 3])
    return dict(samples=len(fractions), cuts=int((fractions < 1.).sum()), half=int((fractions <= .5).sum()),
                scan=int(acts[first * every, 3]), fraction=fractions[first],
                next_echo=int(first + 1 < count), new_echo=int(difference[0]) if len(difference) else None)


def audit(patch, test, out, groups, events, changed):
    contacts = []
    for folder, is_patch in ((patch, True), (test, False)):
        rows = [r for key, g in groups.items() if (key[1] == "patch") == is_patch
                for a, r in g.items() if a != "base"]
        leg_report.audit(rows, folder, contacts=contacts)
    leg_report.audit(list(changed.values()), out, contacts=contacts)
    checks = []
    for key in groups:
        c, layout, seed = key
        name = f"{c}-{layout}-{seed}.npz"
        with np.load((patch if layout == "patch" else test) / name) as z:
            refs = {a: trial.trace(z, a) for a in ("stock", groups[key]["base"]["arm"])}
        arms = [r for r in trial.RULES if (*key, r) in changed]
        tracks = {}
        if arms:
            with np.load(out / name) as z:
                tracks = {a: trial.trace(z, a, True) for a in arms}
        for rule in trial.RULES:
            event = events[*key, rule]
            ref = refs[event["source"]]
            first = int(event["sample"]) if event["sample"] else None
            touched = np.flatnonzero(ref["touch"])
            old = groups[key][event["source"]]
            if len(touched) and touched[0] != round(float(old["first_s"]) * 500):
                raise ValueError("incorrect reference contact time")
            result = verify(rule, first, ref, tracks.get(rule, ref))
            checks.append(dict(event, **result))
    write(out / "audit.tsv", checks)
    write(out / "belly.tsv", contacts)


def timing(event, base, new):
    sample = int(event["sample"]) if event["sample"] else None
    touching = int(base["touch"])
    lead = None
    if sample is not None:
        if not 0 <= sample * echo_clock.EVERY < round(float(base["seconds"]) * echo_clock.HZ):
            raise ValueError("cut outside the approach")
        if touching:
            lead = (round(float(base["first_s"]) * 500) - sample * 500 // return_scan.RATE) / 500
            if lead < 0. and not int(new["touch"]):
                raise ValueError("removed a contact before any command changed")
    return dict(event, changed=int(sample is not None), touch=touching, lead_s=lead,
                before=int(lead is not None and lead > 0.), early=int(lead is not None and lead >= .5),
                late=int(lead is not None and lead <= 0.), no_cut=int(touching and sample is None),
                removed=int(touching and not int(new["touch"])), added=int(not touching and int(new["touch"])))


def indexed(path):
    rows = guard_report.read(path)
    index = {(*region_report.key(r), r["arm"]): r for r in rows}
    if len(index) != len(rows):
        raise ValueError(f"duplicate outcome in {path}")
    return index


def collect(patch, test, out, verify_traces):
    groups = trial.controls(patch, test)
    events, changed = indexed(out / "events.tsv"), indexed(out / "changed.tsv")
    if events.keys() != {(*key, a) for key in groups for a in trial.RULES}:
        raise ValueError("missing or extra event")
    if changed.keys() != {k for k, event in events.items() if event["sample"]}:
        raise ValueError("each intervention needs a new physical outcome")
    if verify_traces:
        audit(patch, test, out, groups, events, changed)
    sets, times = defaultdict(list), []
    for key, g in groups.items():
        condition, layout, _ = key
        for arm in trial.RULES:
            event = events[*key, arm]
            ref = g["stock" if arm == "stock_sent" else "base"]
            if event["source"] != ref["arm"]:
                raise ValueError("wrong unregulated navigator")
            row = g[arm] = changed.get((*key, arm), ref)
            if any(row[k] != ref[k] for k in ("walk", "offset", "hidden", "ghost")):
                raise ValueError("changed the start")
            times.append(timing(event, ref, row))
        sets[condition, layout].append(g)
        if layout != "patch":
            sets[condition, "all"].append(g)
    return sets, times


def loads(sets, contacts):
    for (condition, layout), groups in sets.items():
        for arm in ARMS:
            rows = [g[arm] for g in groups]
            evidence = [contacts[*region_report.key(r), r["arm"]] for r in rows]
            walking = np.array([int(x["walking_ms"]) > 0 for x in evidence])
            lowering = np.array([int(x["lowering_ms"]) > 0 for x in evidence])
            request = np.array([r["stop"] == "rest" for r in rows])
            held = np.array([float(r["loaded"]) >= .5 for r in rows])
            clean = np.array([not int(r["touch"]) for r in rows])
            if (held & ~lowering).any() or (arm == "still" and (walking | lowering).any()):
                raise ValueError("inconsistent belly contact history")
            yield dict(condition=condition, layout=layout, arm=arm, n=len(rows), walking=walking.sum(),
                       any_load=(walking | lowering).sum(), lowering=lowering.sum(),
                       requested=(lowering & request).sum(), any_clean=((walking | lowering) & clean).sum(),
                       held=held.sum(), held_clean=(held & clean).sum())


def report(patch, test, out, verify_traces):
    sets, times = collect(patch, test, out, verify_traces)
    counts = []
    for condition, layout in sets:
        for arm in trial.RULES:
            group = [r for r in times if r["condition"] == condition and r["arm"] == arm
                     and layout in ("all", r["layout"])]
            counts.append(dict(condition=condition, layout=layout, arm=arm, n=len(group),
                               **{k: sum(r[k] for r in group) for k in
                                  ("changed", "touch", "before", "early", "late", "no_cut", "removed", "added")}))
    summary, pairs = bend_report.summarize(sets, ARMS)
    physical = list(loads(sets, indexed(out / "belly.tsv")))
    intervals = list(width_pair_report.intervals(sets, seed=339, contrasts=CONTRASTS))
    for name, rows in (("timing", times), ("counts", counts), ("summary", summary), ("loads", physical),
                       ("pairs", pairs), ("intervals", intervals)):
        write(out / f"{name}.tsv", rows)
    print(len(times), "comparisons,", sum(r["changed"] for r in times), "new physical motions")
    for r in counts:
        if r["layout"] in ("all", "patch") and r["arm"] == "sent":
            print(*r.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("patch", type=Path)
    parser.add_argument("test", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--audit", action="store_true", help="reproject every action and recount the 500 Hz outcomes")
    args = parser.parse_args()
    report(args.patch, args.test, args.out, args.audit)
