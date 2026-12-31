"""Exp379. Recover all eligible cuts from the reference walk and score the tails against their own prefixes."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from robot import clear_stop_trial as trial, early_trial, leg_trial, mirror_trial, rank_trial, speed_loop_trial


def eligible(ref):
    from robot import echo_clock, region_report

    action, signal = ref["action"], ref["signal"]
    times = np.arange(0, len(action), echo_clock.EVERY)
    ranges = signal[:len(times), 3]
    forward = action[times, 1] > 0.
    if np.any(forward & (ranges < .25)):
        raise ValueError("original walk ignored a short echo")
    warnings = times[forward & (ranges < .4)]
    alarm = int(warnings[0]) if len(warnings) else None
    late = int(warnings[0] + echo_clock.EVERY) if len(warnings) and warnings[0] < times[-1] else None
    contacts = np.flatnonzero(ref["touch"])
    first = int(contacts[0]) if len(contacts) else None
    grid = [] if first is None else times[times * region_report.STEPS < first][::-1][:11].tolist()
    return first, grid, alarm, late


def fresh_walk(key, ref, cut, tail):
    from robot import echo_clock, weak_post

    body = weak_post.Body(rank_trial.scene(key), early_trial.SECONDS)
    for tick in range(cut + 1):
        if tick % echo_clock.EVERY == 0:
            body.echo()
        if tick != cut:
            body.walk(ref["action"][tick, :3])
    end = body.tick
    load = body.settle()
    np.testing.assert_array_equal(body.frames, np.vstack((ref["q"][:cut], tail["q"])))
    for name in ("touch", "belly"):
        actual = getattr(body, name)[:body.tick]
        np.testing.assert_array_equal(actual, np.r_[ref[name][:end], tail[name]])
    if body.obstacle != tail["obstacle"] or load != tail["loaded"]:
        raise ValueError("different contact or load on a fresh replay")


def score(ref, tail, cut, model):
    from robot import region_report, return_body

    n = return_body.SETTLE * return_body.HZ
    ticks = n * region_report.STEPS
    if (tail["q"].shape != (n + 1, ref["q"].shape[1]) or not np.isfinite(tail["q"]).all()
            or tail["touch"].shape != (ticks,) or tail["belly"].shape != (ticks,)):
        raise ValueError("incomplete descent")
    np.testing.assert_array_equal(tail["q"][0], ref["q"][cut])
    end = cut * region_report.STEPS
    contacts = np.r_[ref["touch"][:end], tail["touch"]]
    belly = np.r_[ref["belly"][:end], tail["belly"]]
    hits = np.flatnonzero(contacts)
    first = hits[0] if len(hits) else None
    part = ""
    if first is not None:
        g = contacts[first] - 1
        part = model.geom(g).name or model.body(model.geom_bodyid[g]).name
    loaded = np.count_nonzero(belly[-250:]) / 250
    if loaded != tail["loaded"] or bool(tail["obstacle"]) != bool(len(hits)):
        raise ValueError("wrong load or missing obstacle")
    return dict(touch=int(len(hits) > 0), hit=0, clean=0, any_load=int(belly.any()),
                any_clean=int(belly.any() and not len(hits)), loaded=loaded, contact_s=len(hits) / 500,
                part=part, obstacle=tail["obstacle"], first_s=None if first is None else first / 500)


def check(job):
    directory, out, row, fresh = job
    leg_trial.controller(directory)
    from robot import region_report

    key = region_report.key(row)
    name = mirror_trial.filename(key)
    with np.load(directory.parent / "exp360/train" / name) as z:
        ref = speed_loop_trial.trace(z, "spinhold")
    first, grid, alarm, late = eligible(ref)
    times = sorted(set(grid) | ({alarm, late} - {None}))
    for k, v in dict(end=len(ref["action"]), first=first, alarm=alarm, late=late, branches=len(times)).items():
        if row[k] != ("" if v is None else str(v)):
            raise ValueError(f"wrong {k} for {key}")
    if not times:
        return []
    model = rank_trial.scene(key).physics()
    with np.load(out / name) as z:
        np.testing.assert_array_equal(z["ticks"], times)
        data = {k: z[k] for k in ("q", "touch", "belly", "loaded", "obstacle")}
    if any(len(x) != len(times) for x in data.values()):
        raise ValueError("wrong descent count")
    records = []
    for i, t in enumerate(times):
        tail = {k: v[i] for k, v in data.items()}
        verify = fresh is not None and i == fresh % len(times)
        if verify:
            fresh_walk(key, ref, t, tail)
        lead = None if first is None else 2 * (first - t * region_report.STEPS)
        records.append(dict(condition=key[0], layout=key[1], seed=key[2], cut=t, lead_ms=lead,
                            back=grid.index(t) if t in grid else None, forward=int(t == alarm),
                            late=int(t == late), fresh=int(verify), **score(ref, tail, t, model)))
    return records


def audit(directory, out, starts, workers):
    from robot.mat_replay import write

    repeat = {r["seed"]: i for i, r in enumerate([r for r in starts if int(r["branches"])][:16])}
    jobs = ((directory, out, r, repeat.get(r["seed"])) for r in starts)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        records = [r for batch in pool.map(check, jobs) for r in batch]
    if sum(r["fresh"] for r in records) != len(repeat):
        raise ValueError("missing fresh replay")
    write(out / "branches.tsv", records)
