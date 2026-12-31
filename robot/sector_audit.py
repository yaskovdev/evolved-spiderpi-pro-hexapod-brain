"""Exp362. Rebuild deliveries from the donor manifest, and check where each common path ends."""
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, product

import numpy as np

from robot import frozen_sweep_audit, frozen_sweep_choices, frozen_sweep_report as prior
from robot import leg_trial, omit_trial, region_trial, sector_blocks, sector_trial as trial

EDGES = tuple(combinations(sector_blocks.STREAMS, 2))


def schedule(directory, out):
    from robot import guard_report

    bank = sector_blocks.library(directory)
    rows = guard_report.read(out / "blocks.tsv")
    plans = {}
    for r, expected in zip(rows, trial.manifest(directory), strict=True):
        if r != {k: str(v) for k, v in expected.items()}:
            raise ValueError("different sector schedule")
        seed, first = int(r["seed"]), int(r["first"]) - 1
        offsets = [int(i) - 1 for i in r["order"]]
        if sorted(offsets) != list(range(sector_blocks.WIDTH)) or first < 0:
            raise ValueError("not a whole block")
        trace = bank[r["walk"]]
        plan = plans.setdefault(seed, {"block": [], "shuffle": []})
        for i, j in enumerate(offsets):
            plan["block"].append(trace[first + i])
            plan["shuffle"].append(trace[first + j])
    for seed, plan in plans.items():
        for stream in plan:
            if len(plan[stream]) != region_trial.SECONDS:
                raise ValueError("incomplete sector clock")
            plan[stream] = np.array(plan[stream])
            np.testing.assert_array_equal(plan[stream], sector_blocks.sequences(directory, seed)[stream])
    return plans


def expected(native, stream, plan):
    if stream == "native":
        return native
    if stream == "max":
        return np.full(native.shape, 2.)
    donor = plan[stream][:len(native)]
    return np.where(native <= donor, native, donor)


def prefix(a, b, old, new):
    from robot import region_report, wall_report

    event = wall_report.prefix(a, b, echo=False)
    end = event["first_action"]
    np.testing.assert_array_equal(a["initial"], b["initial"])
    count = len(a["decision"]) if end is None else np.searchsorted(a["decision"][:, 0], end, side="right")
    np.testing.assert_array_equal(a["detection"][:count], b["detection"][:count])
    sample = None if end is None else end * region_report.STEPS
    for k in ("touch", "belly"):
        np.testing.assert_array_equal(a[k][:sample], b[k][:sample])
    if end is None:
        np.testing.assert_array_equal(a["q"], b["q"])
        if old["stop"] != new["stop"]:
            if event["first_read"] is None:
                raise ValueError("stop changed without a changed sector")
            end = event["first_action"] = len(a["action"])
    touch = min((int(t[0]) for x in (a, b) if len(t := np.flatnonzero(x["touch"]))), default=None)
    early = end is not None and (touch is None or end * region_report.STEPS <= touch)
    return dict(**event, first_touch_sample=touch, before_contact=int(early))


def check(job):
    directory, out, seed, mode, size, groups, plan = job
    leg_trial.controller(directory)
    records, tracks, events = [], {}, []
    for stream, rows in groups.items():
        key = f"view-mid-{mode}", trial.layout(seed, size, stream), seed
        batch, tracks[stream] = frozen_sweep_audit.replay(
            (directory, out, key, rows), draw=trial.draw, sectors=lambda x: expected(x, stream, plan))
        records.extend(batch)
    for base, stream in EDGES:
        for arm in prior.ARMS:
            a, b = (groups[k].get(arm, groups[k]["spinhold"]) for k in (base, stream))
            event = prefix(tracks[base][a["arm"]], tracks[stream][b["arm"]], a, b)
            events.append(dict(seed=seed, mode=mode, room=size, base=base, stream=stream, arm=arm, **event))
    return records, events


def jobs(directory, out, groups, plans):
    for seed, mode, size in product(plans, omit_trial.MODES, trial.ROOMS):
        paired = {s: groups[f"view-mid-{mode}", trial.layout(seed, size, s), seed] for s in sector_blocks.STREAMS}
        yield directory, out, seed, mode, size, paired, plans[seed]


def audit(directory, out, groups, plans, workers):
    from robot.mat_replay import write

    records, events = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (batch, changes) in enumerate(pool.map(check, jobs(directory, out, groups, plans)), 1):
            records.extend(batch)
            events.extend(changes)
            if i % 128 == 0:
                print(i * len(sector_blocks.STREAMS), "starts checked,", len(records), "motions", flush=True)
    write(out / "audit.tsv", records)
    write(out / "switches.tsv", events)
    frozen_sweep_choices.extract(out, groups)
