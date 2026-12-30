"""Exp338. Test a change of speed only to the first affected command on each real walk."""
import argparse
from pathlib import Path

import numpy as np

from robot import gap_replay, guard_report, sonar_approach as approach
from robot.mat_replay import write
from spider import sonar_route, step_guard, world2d

CONTROLS = ("near", "wide", "arc")
MODELS = ("approach", "fixed", "half", "still", "short", "long", "slower")


def reference(command, echo, seconds, speeds):
    """Closed-form sum of rotated displacements, independent of the incremental projection."""
    if not any(command) or not 0. < echo < world2d.SONAR_MAX:
        return 1.
    turn, forward, side = command
    v = complex(forward * (speeds[0] if forward >= 0. else speeds[1]), side * speeds[2])
    n = int(seconds * 10)
    rotation = np.exp(.1j * step_guard.TURN * turn)
    k = np.arange(n + 1)
    travel = .1 * v * ((1 - rotation**k) / (1 - rotation) if turn else k)
    sites = world2d.SONAR_X + echo * np.exp(1j * sonar_route.BEARINGS)
    # The 378 mm echo at half speed is exactly tangent after 2 s. The circle's edge is outside.
    gap = np.abs(travel[:, None] - sites) - step_guard.RADIUS
    inside = np.flatnonzero((np.round(gap, 12) < 0.).any(axis=1))
    return max(0, int(inside[0]) - 1) / n if len(inside) else 1.


def projections(row):
    sent = np.array([row[k] for k in ("turn", "forward", "side")])
    fixed = (0., float(sent[1] > 0.), 0.)
    commands = dict(fixed=fixed, still=np.zeros(3), half=sent / 2)
    for name in MODELS:
        command = commands.get(name, sent)
        speeds = approach.SLOWER if name == "slower" else approach.SPEEDS
        seconds = {"short": 1, "long": 3}.get(name, 2)
        value = approach.fraction(command, row["echo"], seconds, speeds)
        if value != reference(command, row["echo"], seconds, speeds) or (name == "still" and value != 1.):
            raise ValueError(f"unreproduced {name} at {row['tick']}")
        yield name, value


def first(group, walk, rows, name, threshold, gap):
    def triggered(value):
        if name in CONTROLS:
            return bool(value)
        return value < 1. if threshold == "any" else value <= .5

    event = next((r for r in rows if triggered(r[name])), None)
    time = event["time"] if event else None
    info = dict(group=group, walk=walk, rule=name, threshold=threshold, gap=gap, first=time,
                tick=event["tick"] if event else None, echo=event["echo"] if event else None,
                fraction=event[name] if event and name in MODELS else None,
                first_second=int(time is not None and time < 1.))
    for k, shift in (("less", -.5), ("early", 0.), ("more", .5)):
        info[k] = None if gap is None else int(time is not None and time <= gap + shift - .5)
    return info


def summary(events):
    for rule, threshold in dict.fromkeys((r["rule"], r["threshold"]) for r in events):
        rows = [r for r in events if (r["rule"], r["threshold"]) == (rule, threshold)]
        counts = dict(rule=rule, threshold=threshold)
        for k in ("less", "early", "more"):
            counts[k] = sum(r[k] for r in rows if r["group"] == "box")
        for walk in ("wall-fold-8", "wall-fold-10"):
            counts[walk], = [r["early"] for r in rows if r["walk"] == walk]
        counts["chair_first"] = sum(r["first_second"] for r in rows if r["group"] == "chair")
        for group in ("chair", "free", "landed", "other", "unresolved"):
            counts[group] = sum(r["first"] is not None for r in rows if r["group"] == group)
        yield counts


def report(directory, prior, out):
    ticks, events = [], []
    controls = {(r["walk"], r["rule"]): r for r in guard_report.read(prior / "first.tsv")
                if r["rule"] in CONTROLS and r["phase"] == "all"}
    for group, walk, log, bias in gap_replay.recordings(directory):
        rows = [dict(group=group, walk=walk, **r, **dict(projections(r))) for r in gap_replay.replay(log, bias)]
        ticks.extend(rows)
        gap = float(controls[walk, "arc"]["gap"]) if group == "box" else None
        for name in CONTROLS:
            item = first(group, walk, rows, name, "any", gap)
            old = controls.pop((walk, name))
            for key in ("group", "first", "tick", "first_second", "less", "early", "more"):
                if old[key] != (str(item[key]) if item[key] is not None else ""):
                    raise ValueError(f"changed {name} on {walk}, {key}")
            events.append(item)
        for name in MODELS:
            events.extend(first(group, walk, rows, name, threshold, gap) for threshold in ("any", "half"))
    if controls or len(ticks) != 1337 or len({r["walk"] for r in ticks}) != 32:
        raise ValueError("changed the evaluation set")
    for row, old in zip(ticks, guard_report.read(prior / "ticks.tsv"), strict=True):
        if any(str(row[k]) != v for k, v in old.items()):
            raise ValueError(f"changed exp311 input or control at {old['walk']} {old['tick']}")
    out.mkdir(parents=True, exist_ok=True)
    counts = list(summary(events))
    for name, data in (("ticks", ticks), ("first", events), ("summary", counts)):
        write(out / f"{name}.tsv", data)
    print(*counts[0])
    for row in counts:
        print(*row.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("prior", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    report(args.directory, args.prior, args.out)
