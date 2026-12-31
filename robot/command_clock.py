"""Exp366. Match the Pi snapshot to possible sonar reads and the demand actually used by the gait."""
import argparse
import math
from pathlib import Path

import numpy as np

from robot import mat_echo, paired_report
from robot.echo_clock import EVERY, HZ
from robot.mat_replay import write
from spider import world2d

SLACK_MS = (2, 10)
PREDICTIONS = ("now", "fixed", "ack", "early", "late")


def polls(log, slack):
    ends = np.array([s[0] for s in log])
    starts = np.maximum(np.arange(len(log)) / HZ, np.r_[0., ends[:-1]])
    if np.any(np.diff(ends) <= 0.) or np.any(starts > ends):
        raise ValueError("invalid gait clock")
    if any(s[4] is not None and k % EVERY for k, s in enumerate(log)):
        raise ValueError("unexpected sonar tick")
    return [dict(tick=k, lo=starts[k] - slack, hi=ends[k] + slack, raw=log[k][4])
            for k in range(0, len(log), EVERY)]


def sources(reads, t, fresh, value, previous):
    # The snapshot may have been taken inside a poll's tick, before or after the I2C read.
    candidates = []
    for i, r in enumerate(reads):
        if r["lo"] > t or (i + 1 < len(reads) and reads[i + 1]["hi"] < t):
            continue
        raw = r["raw"]
        delivered = previous if raw is None else np.clip(raw, .02, world2d.SONAR_MAX)
        if fresh == (raw is not None) and value == delivered:
            candidates.append(r)
    if not candidates:
        raise ValueError(f"no compatible sonar read at {t}: {value}, fresh={fresh}")
    return candidates


def echoes(reads, rows):
    previous, prior = world2d.SONAR_MAX, -np.inf
    for r in rows:
        t = r["request"]
        matches = sources(reads, t, r["fresh"], r["reading"], previous)
        if matches[0]["lo"] <= prior:
            raise ValueError("cannot establish a new poll since previous request")
        previous, prior = r["reading"], t
        yield dict(decision=r["decision"], request=t, fresh=r["fresh"], reading=previous,
                   ticks=[p["tick"] for p in matches],
                   min_ms=max(0., t - matches[-1]["hi"]) * 1000 if r["fresh"] else None,
                   max_ms=(t - matches[0]["lo"]) * 1000 if r["fresh"] else None)


def bursts(reads, replies):
    short = mat_echo.short(np.array([p["raw"] for p in reads], float))
    boundaries = np.flatnonzero(np.diff(np.r_[False, short, False]))
    delivered = [r["ticks"] for r in replies if r["fresh"]]
    for a, b in boundaries.reshape(-1, 2):
        first, last = reads[a]["tick"], reads[b - 1]["tick"]
        complete = (a > 0 and b < len(reads) and reads[a - 1]["raw"] is not None and reads[b]["raw"] is not None
                    and reads[a - 1]["lo"] >= replies[0]["request"] and reads[b]["hi"] <= replies[-1]["request"])
        certain = any(first <= src[0] and src[-1] <= last for src in delivered)
        possible = any(any(first <= k <= last for k in src) for src in delivered)
        yield dict(first=first, last=last, length=int(b - a), complete=int(complete), certain=int(certain),
                   possible=int(possible))


def commands(body, decisions):
    log = body["log"]
    requests = [r["robot_clock"] - body["began"] for r in decisions]
    if not np.all(np.diff(requests) > 0.) or any(r["lie"] for r in decisions[:-1]):
        raise ValueError("invalid decision sequence")
    gait = np.asarray([s[5] for s in log])
    changed = np.flatnonzero(np.any(np.abs(np.diff(gait, axis=0, prepend=np.zeros((1, 3)))) >= .0006, axis=1))
    pending = iter(changed)
    k = next(pending, None)
    sent = np.zeros(3)
    expected = np.zeros_like(gait)
    for i, (r, t) in enumerate(zip(decisions, requests, strict=True)):
        dt = r["sent_time"] - r["time"]
        action = np.asarray(r["command"])
        until = requests[i + 1] if i + 1 < len(requests) else np.inf
        row = dict(decision=i + 1, request=t, fresh=int(r["sonar_fresh"]), reading=r["reading"],
                   turn=action[0], forward=action[1], side=action[2], ack_s=dt, tick=None, end=None,
                   now=math.ceil(t * HZ), fixed=None, ack=math.ceil((t + dt) * HZ),
                   early=math.ceil((t + dt - .0055) * HZ), late=math.ceil((t + dt + .0055) * HZ))
        if r["lie"]:
            status = "rest"
        elif np.all(np.abs(action - sent) < .0006):
            status = "same"
        elif k is None or k / HZ > until + .002:
            status = "not_used"
        else:
            if log[k][0] < t - .002 or np.any(np.abs(gait[k] - action) >= .0006):
                raise ValueError(f"unexpected gait change at tick {k}")
            status = "switch"
            row.update(tick=k, end=log[k][0])
            expected[k:] = action
            k = next(pending, None)
        sent = action
        yield dict(**row, status=status)
    np.testing.assert_allclose(gait, expected, atol=.0006, rtol=0.)


def predict(changes):
    for r in changes:
        others = [s["tick"] - s["now"] for s in changes
                  if s["walk"][1:] != r["walk"][1:] and (s["decision"] == 1) == (r["decision"] == 1)]
        r["fixed"] = r["now"] + round(np.median(others))


def timing(changes):
    for group in ("all", "first", "later", *sorted({r["walk"][1:] for r in changes})):
        part = [r for r in changes if group in ("all", "first" if r["decision"] == 1 else "later", r["walk"][1:])]
        for model in PREDICTIONS:
            delta = np.array([r[model] - r["tick"] for r in part])
            error = np.abs(delta)
            yield dict(group=group, model=model, n=len(part), mae=error.mean(), bias=delta.mean(),
                       within=int((error <= 1).sum()), exact=int((error == 0).sum()),
                       p90=np.percentile(error, 90), worst=error.max())


def audit(directory, out):
    tables = dict(commands=[], walks=[], polls=[], replies=[], runs=[])
    for folder in paired_report.approaches(directory):
        walk = folder.name
        body, log = paired_report.decisions(folder)
        excluded = len(paired_report.events(folder / "walk.jsonl")) - len(log)
        if excluded != (4 if walk == "b5" else 0):
            raise ValueError(f"unexpected post-stop decisions on {walk}")
        rows = list(commands(body, log))
        tables["commands"].extend(dict(walk=walk, **r) for r in rows)
        for slack in SLACK_MS:
            key = dict(walk=walk, slack_ms=slack)
            reads = polls(body["log"], slack / 1000.)
            replies = list(echoes(reads, rows))
            runs = list(bursts(reads, replies))
            complete = [r for r in runs if r["complete"]]
            tables["walks"].append(dict(**key, ticks=len(body["log"]), decisions=len(rows), excluded=excluded,
                                        changes=sum(r["status"] == "switch" for r in rows), polls=len(reads),
                                        short=sum(r["length"] for r in runs), fresh=sum(r["fresh"] for r in replies),
                                        unique=sum(r["fresh"] and len(r["ticks"]) == 1 for r in replies),
                                        runs=len(runs), complete=len(complete),
                                        certain=sum(r["certain"] for r in complete),
                                        possible=sum(r["possible"] for r in complete)))
            tables["polls"].extend(dict(**key, **r) for r in reads)
            for r in replies:
                src = ",".join(map(str, r.pop("ticks")))
                tables["replies"].append(dict(**key, **r, sources=src))
            tables["runs"].extend(dict(**key, **r) for r in runs)
    changes = [r for r in tables["commands"] if r["status"] == "switch"]
    predict(changes)
    tables["timing"] = list(timing(changes))
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        write(out / f"{name}.tsv", rows)
    print(len(tables["commands"]), "decisions,", len(changes), "changes")
    for slack in SLACK_MS:
        rows = [r for r in tables["walks"] if r["slack_ms"] == slack]
        print(slack, "ms", {k: sum(r[k] for r in rows) for k in rows[0] if k not in ("walk", "slack_ms")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    audit(args.directory, args.out)
