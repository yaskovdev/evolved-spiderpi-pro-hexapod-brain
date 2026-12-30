"""Exp311. First possible interventions on recorded commands, not predictions of walks after braking.

    python -m robot.gap_replay runs/exp297 runs/exp311
"""
import argparse
import json
from pathlib import Path

import numpy as np

from robot import echo_clock, motion_replay, paired_report
from robot.mat_replay import write
from spider import sonar_route, step_guard, world2d

# Quarter-second presentation grid. Start, last clear gap. The next frame loses separation.
LABELS = ((6.50, 7.75), (6.50, 7.75), (5.75, 7.75), (5.75, 8.75), (5.75, 7.50),
          (5.75, 7.75), (5.75, 6.50), (5.75, 7.25), (5.75, 8.00), (6.00, 7.50))
FREE = ("open-1", "open-3", "open-4", "fwd-1", "open-fold-1", "open-fold-2")
CHAIR = ("chair-1", "chair-2", "chair-3", "open-2")
RULES = ("near", "wide", "arc", "history")
PHASES = range(echo_clock.HZ // echo_clock.EVERY)


def recordings(directory):
    folder = echo_clock.CAPTURES / "stall-20261227"
    for group, names in (("box", [f"wall-fold-{i}" for i in range(1, 11)]), ("free", FREE), ("chair", CHAIR)):
        for name in names:
            with np.load(folder / f"{name}.npz") as z:
                yield group, name, json.loads(str(z["meta"]))["log"], 0.
    for path in paired_report.approaches(directory):
        body, _ = paired_report.decisions(path)
        group = "unresolved" if path.name == "b4" else "landed" if path.name in ("a1", "a2") else "other"
        yield group, path.name, body["log"], body["gyro_bias"][2]


def replay(log, bias):
    if any(r[3] is None or (k % echo_clock.EVERY and r[4] is not None) for k, r in enumerate(log)):
        raise ValueError("missing gyro or off-grid sonar")
    times = np.array([r[0] for r in log])
    if not np.all(np.diff(times) > 0.):
        raise ValueError("unordered gait log")
    commands = np.array([r[5] for r in log], float)
    rates = (np.array([r[3][5] for r in log]) - bias) / echo_clock.SCALE
    poses = motion_replay.odometry(commands, rates, elapsed=False)
    ticks = np.arange(0, len(log), echo_clock.EVERY)
    firsts_in_window = np.searchsorted(times[ticks], times[ticks] - 1. - 1e-9)
    echoes = np.array([log[k][4] for k in ticks], float)
    # The sonar read precedes this tick's command and gyro increment.
    samples = np.column_stack((poses[ticks, :2], np.radians(poses[ticks, 2]), echoes))
    for i, k in enumerate(ticks):
        now, echo = times[k], echoes[i]
        command = commands[k]
        previous = commands[k - 1] if k else np.zeros(3)
        slowed = command.copy()
        sonar_route.brake(slowed, previous, echo)
        sites = sonar_route.arcs(samples[firsts_in_window[i]:i + 1], *samples[i, :3])
        history = step_guard.clearance(sites, previous, *command) == -np.inf
        yield dict(tick=k, time=now, phase=i % len(PHASES), turn=command[0], forward=command[1], side=command[2],
                   echo=echo, usable=int(0. < echo < world2d.SONAR_MAX),
                   near=int(command[1] > 0. and 0. < echo < .25), wide=int(command[1] > 0. and 0. < echo < .60),
                   arc=int(not np.array_equal(slowed, command)), history=int(history and command[1:].any()))


def firsts(group, name, rows):
    gap = None
    if group == "box":
        start, last = LABELS[int(name.split("-")[-1]) - 1]
        gap = last - start
    for rule in RULES:
        for phase in (None,) if rule == "history" else (None, *PHASES):
            event = next((r for r in rows if r[rule] and (phase is None or r["phase"] == phase)), None)
            t = event["time"] if event else None
            result = dict(group=group, walk=name, rule=rule, phase="all" if phase is None else phase,
                          gap=gap, tick=event["tick"] if event else None, first=t, echo=event["echo"] if event else None,
                          first_second=int(t is not None and t < 1.), lead=gap - t if gap is not None and event else None)
            for key, shift in (("less", -.5), ("early", 0.), ("more", .5)):
                result[key] = None if gap is None else int(t is not None and t <= gap + shift - .5)
            yield result


def report(directory, out):
    ticks, events = [], []
    for group, name, log, bias in recordings(directory):
        rows = list(replay(log, bias))
        ticks.extend(dict(group=group, walk=name, **row) for row in rows)
        events.extend(firsts(group, name, rows))
    out.mkdir(parents=True, exist_ok=True)
    write(out / "ticks.tsv", ticks)
    write(out / "first.tsv", events)
    summary = []
    for rule, phase in dict.fromkeys((r["rule"], r["phase"]) for r in events):
        cases = [r for r in events if r["rule"] == rule and r["phase"] == phase]
        row = dict(rule=rule, phase=phase)
        for field in ("less", "early", "more"):
            row[field] = sum(r[field] for r in cases if r["group"] == "box")
        row["chair_first"] = sum(r["first_second"] for r in cases if r["group"] == "chair")
        for group in ("free", "landed", "other", "unresolved"):
            row[group] = sum(r["first"] is not None for r in cases if r["group"] == group)
        summary.append(row)
    write(out / "summary.tsv", summary)
    print(*summary[0])
    for row in summary:
        print(*row.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    report(args.directory, args.out)
