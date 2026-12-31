"""Exp369. Verify the intervention against the actual continuation in the larger survey."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from robot import leg_trial, transport_trial, watch_audit, watch_trial, window_trial

CONDITION = "view-current-ordinary"


def groups(prior, out, pilot):
    from robot import speed_loop_report

    reference = watch_audit.groups(prior, pilot)
    groups = {seed: {"patch": arms["current", "patch"], 0: arms["current", "pilot"]}
              for seed, arms in reference.items()}
    for delay in window_trial.DELAYS:
        rows = speed_loop_report.indexed(out / str(delay) / "returns.tsv")
        for seed, batch in groups.items():
            batch[delay] = {arm: rows.pop((CONDITION, "pilot", seed, arm)) for arm in watch_trial.ARMS}
        if rows:
            raise ValueError("extra returns")
    return groups


def compare(full, short, long_stop, stop, crossing, delay):
    n = len(full["action"])
    due = crossing + delay
    cut = due < n or (due == n and long_stop not in ("fall", "edge"))
    if len(short["action"]) != min(n, due) or stop != ("edge" if cut else long_stop):
        raise ValueError("watch preempted the wrong stop")
    watch_audit.compare(full, short, not cut)
    if cut and due == n:
        for name in ("q", "touch", "belly"):
            np.testing.assert_array_equal(short[name], full[name])
    return cut


def check(job):
    directory, prior, out, seed, batch = job
    leg_trial.controller(directory)
    from robot import apartment, paired_report, window_gap
    from robot.region_report import STEPS

    inputs = watch_trial.inputs(directory, seed)
    start, disc, scale, _, _ = inputs
    _, log = paired_report.decisions(directory / start["walk"])
    ages, _ = transport_trial.clocks(transport_trial.ages(directory), seed, "mid", seconds=watch_trial.SECONDS + 1)
    scene = apartment.Apartment(start, disc, scale, seed, "patch", "ordinary")
    gaps = window_gap.Clearance(scene.physics())
    traces, audit, distances, opportunities = {}, [], [], []
    for delay, arms in batch.items():
        folder = prior if delay in ("patch", 0) else out / str(delay)
        key = CONDITION, "patch" if delay == "patch" else "pilot", seed
        traces[delay], records = watch_audit.replay(folder, key, "current", arms, inputs, ages, log[0],
                                                   delay=0 if delay == "patch" else delay)
        audit.extend(dict(delay=delay, **r) for r in records)
    for arm, full in traces["patch"].items():
        ref = batch["patch"][arm]
        n = len(full["action"])
        # A deadline beyond this whole walk recovers both first crossings without imposing the inner one.
        crossing, survey = watch_audit.boundary(full["q"][:n + 1], ref["stop"], disc, scale, full["initial"],
                                                "pilot", n + 1)
        first = np.flatnonzero(full["touch"])
        if first.size and int(round(float(ref["first_s"]) * 500)) != first[0]:
            raise ValueError("wrong first contact")
        for delay in (0, *window_trial.DELAYS):
            short = traces[delay][arm]
            cut = compare(full, short, ref["stop"], batch[delay][arm]["stop"], crossing, delay)
            k = len(short["action"])
            if cut:
                distances.append(dict(seed=seed, arm=arm, delay=delay, tick=k, **gaps.lowering(short["q"][k:])))
            if not delay:
                lead = int(first[0] - k * STEPS) if cut and first.size else None
                opportunities.append(dict(seed=seed, walk=ref["walk"], arm=arm, exit=int(cut),
                                          shared=int(not cut and survey == k and ref["stop"] == "edge"),
                                          survey_tick=None if not np.isfinite(survey) else int(survey),
                                          inner_tick=None if not np.isfinite(crossing) else int(crossing),
                                          contact=int(bool(first.size)), lead_ms=None if lead is None else 2 * lead,
                                          timely=int(lead is not None and lead >= 100)))
    return audit, distances, opportunities


def audit(directory, prior, out, batches, workers):
    from robot.mat_replay import write

    jobs = [(directory, prior, out, seed, batch) for seed, batch in batches.items()]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(check, jobs))
    for name, parts in zip(("audit", "distances", "opportunities"), zip(*results, strict=True), strict=True):
        write(out / f"{name}.tsv", [r for part in parts for r in part])
