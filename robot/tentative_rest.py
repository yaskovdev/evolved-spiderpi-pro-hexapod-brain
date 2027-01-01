"""Exp456. A candidate can stop the current walk, never start one or update the planner."""
import numpy as np

from robot import blind_goal

RULES = ("once", "ten", "sheet")
SHEET = (.0434508954, 1.1510864433)


def chances(inputs):
    from spider import belief_rest

    for estimate in blind_goal.joint(inputs, 1):
        if estimate is None:
            yield None
        else:
            mean, cov = estimate
            yield belief_rest.chance(mean[None], cov[None])[0]


def sheet(inputs):
    for o in inputs:
        if o["which"][0] >= 0:
            yield dict(o, bearing=np.array([SHEET[0]]), distance=np.array([SHEET[1]]))
        else:
            yield o


def opportunities(inputs, blocked):
    """Only until the next sighting, confirmation or existing request, including one in flight."""
    first = None
    for i, (o, busy, p, false) in enumerate(zip(inputs, blocked, chances(inputs), chances(sheet(inputs)), strict=True)):
        if busy:
            break
        if o["which"][0] >= 0:
            if first is not None:
                break
            first = o["time"]
        if first is not None:
            yield dict(index=i, time=o["time"], age=o["time"] - first, chance=p, sheet=false)


def calls(rows):
    from spider import mat_slam

    chosen = dict.fromkeys(RULES)
    for r in rows:
        if r["chance"] >= .5 and chosen["once"] is None:
            chosen["once"] = r
            if r["age"] <= mat_slam.EXPIRE:
                chosen["ten"] = r
        if r["sheet"] >= .5 and chosen["sheet"] is None:
            chosen["sheet"] = r
    return chosen


def replay(decision, signal, queue):
    from robot import echo_clock, mat_replay

    inputs, blocked = [], []
    for d, request in zip(decision, queue, strict=True):
        tick = int(d[0])
        if tick != request[0] or tick % echo_clock.EVERY:
            raise ValueError("misaligned pose and decision")
        x, y, yaw = signal[tick // echo_clock.EVERY, :3]
        inputs.append(mat_replay.reading(tick / echo_clock.HZ, (x, y), yaw, d[2], d[3] if d[1] else 0.))
        blocked.append(np.isfinite(d[11]) or bool(request[5]))
    return list(opportunities(inputs, blocked))


def recorded(directory, archive):
    """Check the clock against exp333. Join phone positions only after choosing the calls."""
    from robot import guard_report, paired_replay, paired_report

    saved = {(r["walk"], int(r["index"]), float(r["height"])): r
             for r in guard_report.read(archive / "histories.tsv")
             if r["clock"] == "middle" and float(r["shift"]) == 0.}
    if len(saved) != 242:
        raise ValueError("incomplete phone comparison")
    for folder in paired_report.approaches(directory):
        log = list(blind_goal.records(folder))
        start = blind_goal.align(log)["middle"]
        inputs = [paired_replay.observation(r) for r in paired_replay.odometry(log, start)]
        blocked = [r["lie"] or mark is not None for r, mark in
                   zip(paired_report.decisions(folder)[1], blind_goal.joint(inputs, 2), strict=True)]
        chosen = calls(opportunities(inputs, blocked))
        first = None
        for i, p in enumerate(chances(inputs)):
            r = saved[folder.name, i, np.inf]
            if float(r["time"]) != log[i]["time"] or (float(r["one_prob"]) if r["one_prob"] else None) != p:
                raise ValueError("different one-look history")
            if first is None and p is not None and p >= .5:
                first = log[i]["time"]
        for name, call in chosen.items():
            row = dict(walk=folder.name, rule=name, first=first, time=None, age=None, chance=None,
                       nominal_cm=None, alternative_cm=None)
            if call:
                row.update(time=call["time"], age=call["age"], chance=call["sheet" if name == "sheet" else "chance"])
                for key, height in (("nominal_cm", np.inf), ("alternative_cm", 1.8)):
                    row[key] = saved[folder.name, call["index"], height]["overlap_cm"]
            yield row
