"""Exp356. Reconstruct delayed views, echoes, common prefixes and online decisions from saved motion."""
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations

import numpy as np

from robot import closer_audit, frozen_sweep_trial as trial, leg_trial, mirror_trial, transport_trial, weak_audit


def decision(rows, tracks, data, model, departure):
    from robot import look_value, return_body, return_scan

    plan = rows["lookplan"]
    finish = rows["finish"]
    hold = tracks["look"]
    expected = None
    if plan["interrupt"]:
        span = len(return_scan.LOOKS) * return_body.HZ
        history = look_value.prefix(hold["signal"], hold["decision"], departure - span,
                                    int(plan["interrupt"]) + span)
        _, x = look_value.features(*history, departure, plan)
        if np.isfinite(x).all():
            np.testing.assert_array_equal(data["finish_inputs"], x)
            change, = model(x[None])
            np.testing.assert_allclose(data["finish_change"], change, atol=1e-12, rtol=0.)
            expected = int(change[0] < 0. and change[1] >= 0. and change[2] > 0.)
    if finish["accepted"] != ("" if expected is None else str(expected)):
        raise ValueError("wrong online decision")
    if expected is None and ("finish_inputs" in data or "finish_change" in data):
        raise ValueError("decision without a release")
    selected = "lookplan" if expected else "look"
    if any(finish[k] != v for k, v in rows[selected].items() if k not in ("accepted", "arm")):
        raise ValueError("wrong outcome for chosen route")
    for k, v in tracks[selected].items():
        np.testing.assert_array_equal(tracks["finish"][k], v)
    return selected


def replay(job, *, draw=trial.draw, sectors=None):
    directory, out, key, rows = job
    leg_trial.controller(directory)
    from robot import bend_report, centre_audit, frozen_sweep, leg_report, passage_audit, speed_loop_trial, staged_audit

    condition, layout, seed = key
    start, posts, _, _ = draw(seed, layout)
    delays, _ = transport_trial.clocks(transport_trial.ages(directory), seed, "mid")
    mode = condition.split("-")[-1]
    with np.load(out / mirror_trial.filename(key)) as z:
        data = {k: z[k] for k in z.files if not k.endswith("_height_mm")}
    tracks = {a: dict(speed_loop_trial.trace(data, a), detection=data[a + "_detection"]) for a in rows}
    for a, b in combinations(trial.CONTROLS[1:], 2):
        leg_trial.match(tracks[a], tracks[b])
    ref = tracks["spinhold"]
    if "finish" in rows:
        _, views = bend_report.history(ref["action"], ref["signal"], ref["decision"])
        departure = int(views[-1, 0])
        selected = decision(rows, tracks, data, frozen_sweep.load(out / "training.npz"), departure)
    loads, records = [], []
    leg_report.audit(list(rows.values()), out, contacts=loads)
    for load in loads:
        a = load["arm"]
        row, track = rows[a], tracks[a]
        passage_audit.readings(row, track, delays=delays, draw=draw, sectors=sectors)
        errors = centre_audit.reconstruct(row, track, model="nearby")
        np.testing.assert_allclose(errors, data[a + "_error"], rtol=0., atol=1e-12)
        original, parent = track, a
        changed = rerouted = phase = None
        if a in trial.EXTRA:
            if int(row["departure"]) != departure:
                raise ValueError("different first departure")
            original = dict(track, action=track["action"][:departure])
            parent = "spinhold"
            branch = selected if a == "finish" else a
            interrupt, end, phase = closer_audit.second(dict(row, arm=branch), track, departure)
            changed = closer_audit.branch(ref, track, interrupt)
            rerouted = closer_audit.branch(tracks["look"], track, end if row["new_goal"] else None)
        stats = staged_audit.motion(row, data, original, errors=errors, parent=parent)
        readings = weak_audit.sources(row, original, start, posts, mode)
        records.append(dict(**load, **stats, **readings, phase=phase, changed=changed, rerouted=rerouted))
    return records, tracks


def check(job):
    return replay(job)[0]


def audit(directory, out, groups, workers):
    from robot import frozen_sweep
    from robot.mat_replay import write

    train = frozen_sweep.training(directory.parent / "exp354", directory.parent / "exp355")
    with np.load(out / "training.npz") as z:
        for k, data in train.items():
            np.testing.assert_array_equal(z[k], data)
    jobs = ((directory, out, key, rows) for key, rows in groups.items())
    records = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, batch in enumerate(pool.map(check, jobs), 1):
            records.extend(batch)
            if i % 512 == 0:
                print(i, "starts checked,", len(records), "motions", flush=True)
    write(out / "audit.tsv", records)
