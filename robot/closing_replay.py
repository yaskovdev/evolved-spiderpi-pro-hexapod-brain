"""Exp376. Score first warnings on the original commands, not hypothetical walks after braking."""
import argparse
import math
from pathlib import Path

import numpy as np

from robot import approach_replay, closing_echo, gap_replay, guard_report, sonar_approach
from robot.mat_replay import write

RULES = dict(track=("track_s", 2.), keep=("keep_s", 2.), difference=("difference_s", 2.),
             twice=("twice_m", .60), short=("track_s", 1.), long=("track_s", 3.))
CONTROLS = ("free", "landed", "other")


def reference(history, gated):
    """Condition the full Gaussian trajectory on this prefix, without recursive Kalman updates."""
    if len(history) == 1:
        return 0., None
    times, ranges = np.array(history).T
    t = times[1:] - times[0]
    s = t[:, None]
    u = np.minimum(t, s)
    # Integrated white acceleration: integral of (t-x)(s-x) up to their common time.
    cov = .01**2 + .188**2 * t * s + .1 * (t * s * u - (s + t) * u**2 / 2 + u**3 / 3)
    cov += np.eye(len(t)) * .01**2
    cross = cov[-1, :-1]
    gain = np.linalg.solve(cov[:-1, :-1], cross)
    residuals = ranges[1:] - ranges[0]
    z = (residuals[-1] - gain @ residuals[:-1]) / math.sqrt(cov[-1, -1] - gain @ cross)
    if gated and abs(z) > 3.:
        history[:] = history[-1:]
        return 0., z
    rate_cov = .188**2 * t + .1 * t**2 / 2
    return rate_cov @ np.linalg.solve(cov, residuals), z


def evaluate(rows):
    monitor, still = closing_echo.Monitor(), closing_echo.Monitor()
    histories = dict(track=[], keep=[])
    checks = []
    for r in rows:
        now, echo = r["time"], r["echo"]
        reading = monitor.read(now, echo, r["forward"])
        idle = still.read(now, echo, 0.)
        if any(idle[k] < math.inf for k in ("range_m", "twice_m", "track_s", "keep_s", "difference_s")):
            raise ValueError("warning while standing")
        for name, history in histories.items():
            if not r["usable"]:
                history.clear()
                if reading[name + "_rate"] is not None:
                    raise ValueError("rate on an unusable reading")
                continue
            history.append((now, echo))
            rate, z = reference(history, name == "track")
            checks.append((reading[name + "_rate"], rate))
            if name == "track":
                restart = z is not None and abs(z) > 3.
                if (z is None) != (reading["innovation"] is None) or reading["restart"] != restart:
                    raise ValueError("different association")
                if z is not None:
                    checks.append((reading["innovation"], z))
        flags = {name: int(reading[key] < cutoff) for name, (key, cutoff) in RULES.items()}
        if (r["near"] != int(reading["range_m"] < .25) or r["wide"] != int(reading["range_m"] < .60)
                or r["near"] and not all(flags.values())):
            raise ValueError("changed fixed stop")
        yield dict(**r, **reading, **flags, still=int(idle["track_s"] < 2.))
    if checks:
        actual, expected = np.array(checks).T
        np.testing.assert_allclose(actual, expected, rtol=1e-7, atol=1e-7)


def frontier(walks, field):
    """Fewest affected controls for each target count, with all tied scores taken together."""
    boxes, negatives = [], []
    for group, label, rows in walks:
        scores = [-math.inf if r["near"] else r[field] for r in rows
                  if group != "box" or r["time"] <= label - .5]
        if group == "box":
            boxes.append(min(scores, default=math.inf))
        elif group in CONTROLS:
            negatives.append(min(scores))
    boxes.sort()
    for target, score in enumerate(boxes, 1):
        if score == math.inf:
            break
        yield dict(field=field, target=target, inclusive=score,
                   early=sum(x <= score for x in boxes), affected=sum(x <= score for x in negatives))


def replay(root):
    inputs = iter(guard_report.read(root / "exp311/ticks.tsv"))
    old = iter(guard_report.read(root / "exp338/ticks.tsv"))
    for group, walk, log, bias in gap_replay.recordings(root / "exp297"):
        rows = []
        for r in evaluate(gap_replay.replay(log, bias)):
            command = np.array([r[k] for k in ("turn", "forward", "side")])
            projection = sonar_approach.fraction(command, r["echo"])
            row = dict(group=group, walk=walk, **r, approach=projection)
            original = next(inputs)
            prior = next(old)
            if (any(str(row[k]) != v or prior[k] != v for k, v in original.items())
                    or float(prior["approach"]) != projection):
                raise ValueError(f"changed input or command on {walk} at {r['tick']}")
            rows.append(row)
        gap = None
        if group == "box":
            start, last = gap_replay.LABELS[int(walk.split("-")[-1]) - 1]
            gap = last - start
        yield group, gap, rows
    if next(old, None) is not None or next(inputs, None) is not None:
        raise ValueError("missed recorded samples")


def firsts(group, gap, rows):
    walk = rows[0]["walk"]
    for rule in ("near", "wide", *RULES, "still"):
        event = next((r for r in rows if r[rule]), None)
        time = event["time"] if event else None
        item = dict(group=group, walk=walk, rule=rule, threshold="any", gap=gap, first=time,
                    tick=event["tick"] if event else None, echo=event["echo"] if event else None,
                    fraction=None, first_second=int(time is not None and time < 1.))
        for k, shift in (("less", -.5), ("early", 0.), ("more", .5)):
            item[k] = None if gap is None else int(time is not None and time <= gap + shift - .5)
        yield item
    for threshold in ("any", "half"):
        yield approach_replay.first(group, walk, rows, "approach", threshold, gap)


def report(root, out):
    walks = list(replay(root))
    ticks = [r for _, _, rows in walks for r in rows]
    events = [r for walk in walks for r in firsts(*walk)]
    controls = [e for e in guard_report.read(root / "exp338/first.tsv") if e["rule"] in ("near", "wide", "approach")]
    recovered = [e for e in events if e["rule"] in ("near", "wide", "approach")]
    for r, old in zip(recovered, controls, strict=True):
        if {k: "" if v is None else str(v) for k, v in r.items()} != old:
            raise ValueError(f"unreproduced {old['rule']} on {old['walk']}")
    if len(ticks) != 1337 or len({r["walk"] for r in ticks}) != 32:
        raise ValueError("different set of recorded walks")
    counts = list(approach_replay.summary(events))
    fields = ("range_m", "twice_m", "track_s", "keep_s", "difference_s")
    curves = [row for field in fields for row in frontier(walks, field)]
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("ticks", ticks), ("first", events), ("summary", counts), ("frontier", curves)):
        write(out / f"{name}.tsv", rows)
    print(len(ticks), "scheduled,", sum(r["usable"] for r in ticks), "usable,",
          sum(r["restart"] for r in ticks), "track restarts on large innovations")
    print(*counts[0])
    for row in counts:
        print(*row.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="runs, containing exp297, exp311 and exp338")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    report(args.root, args.out)
