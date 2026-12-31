"""Exp374. Vary the camera in one room, then vary the room under the same two camera posts."""
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations

import numpy as np

from robot import decoy_trial as trial, leg_trial, mirror_trial, speed_loop_trial

EDGES = tuple(combinations(("neither", "true", "false", "twin"), 2))


def first_difference(a, b):
    n = min(len(a), len(b))
    changes = np.flatnonzero((a[:n] != b[:n]).any(axis=1))
    if len(changes):
        return int(changes[0])
    return n if len(a) != len(b) else None


def twins(a, b):
    from robot import echo_clock, post_pair_report, region_report, return_body

    event = post_pair_report.before_contact(a, b)
    sonar = first_difference(a["signal"][:, :4], b["signal"][:, :4])
    eye = first_difference(a["decision"][:, :11], b["decision"][:, :11])
    changed = first_difference(a["action"][:, :3], b["action"][:, :3])
    reads = []
    if sonar is not None:
        reads.append(sonar * echo_clock.EVERY)
    if eye is not None:
        reads.append((eye + 1) * return_body.HZ)
    read = min(reads, default=None)
    if event["first_s"] is not None:
        last = round(event["first_s"] * 500) // region_report.STEPS
        if (read is None or read > last) != bool(event["same_reports"]):
            raise ValueError("contact comparison disagrees with the delivered log")
        if event["same_reports"] and not event["same_motion"]:
            raise ValueError("different motion on identical readings through contact")
    if changed is not None and (read is None or changed < read):
        raise ValueError("different commands on identical delivered reports")
    return dict(**event, first_signal=sonar * echo_clock.EVERY if sonar is not None else None,
                first_view=(eye + 1) * return_body.HZ if eye is not None else None, first_action=changed)


def compare(job):
    directory, out, condition, seed, batch = job
    leg_trial.controller(directory)
    from robot import sector_audit

    events = []
    traces = {}
    for side in trial.SIDES:
        cases = {}
        for stream in trial.STREAMS:
            layout = f"{side}-{stream}"
            with np.load(out / mirror_trial.filename((condition, layout, seed))) as z:
                cases[stream] = {a: dict(speed_loop_trial.trace(z, a), detection=z[f"{a}_detection"])
                                 for a in trial.CONTROLS}
        traces[side] = cases["twin"]["spinhold"]
        for left, right in EDGES:
            for arm in trial.CONTROLS:
                old, new = (batch[f"{side}-{s}"][arm] for s in (left, right))
                change = sector_audit.prefix(cases[left][arm], cases[right][arm], old, new)
                events.append(dict(condition=condition, seed=seed, side=side, base=left, stream=right, arm=arm,
                                   **change))
    return events, dict(condition=condition, seed=seed, **twins(*(traces[s] for s in trial.SIDES)))


def audit(directory, out, groups, workers):
    from robot.mat_replay import write

    batches = {}
    for (condition, layout, seed), group in groups.items():
        batches.setdefault((condition, seed), {})[layout] = group
    jobs = ((directory, out, c, seed, b) for (c, seed), b in batches.items())
    with ProcessPoolExecutor(max_workers=workers) as pool:
        events, paired = zip(*pool.map(compare, jobs), strict=True)
    write(out / "switches.tsv", [r for batch in events for r in batch])
    write(out / "twins.tsv", paired)
