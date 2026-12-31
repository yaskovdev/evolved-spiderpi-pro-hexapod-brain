"""Exp378. Locate the first change and score the interruption separately from a release."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from robot import early_trial, leg_trial, mirror_trial, rank_trial, transport_trial, weak_audit


def prefix(ref, track):
    from robot import region_report

    n = len(ref["action"])
    for name in ("signal", "action", "decision", "detection", "initial"):
        np.testing.assert_array_equal(track[name][:len(ref[name])], ref[name], err_msg=name)
    np.testing.assert_array_equal(track["q"][:n + 1], ref["q"][:n + 1])
    for name in ("touch", "belly"):
        end = n * region_report.STEPS
        np.testing.assert_array_equal(track[name][:end], ref[name][:end], err_msg=name)


def decisions(tracks, rows):
    from robot import echo_clock, echo_release, return_body
    from spider import world2d

    original, wait = tracks["spinhold"], tracks["wait"]
    cut = len(original["action"])
    if rows["spinhold"]["stop"] != "near" or original["signal"][-1, 3] >= .25:
        raise ValueError("not a near stop")
    hz = return_body.HZ
    due = next((k for k in range(0, early_trial.SECONDS * hz + 1, hz) if k >= cut + hz), None)
    prefix(original, wait)
    if len(wait["action"]) != (cut if due is None else due) or wait["action"][cut:, :3].any():
        raise ValueError("wrong duration or command during the pause")
    if rows["wait"]["stop"] != "near":
        raise ValueError("wait must lower without a request")
    releases = set()
    if due is not None:
        if len(wait["signal"]) != due // echo_clock.EVERY + 1:
            raise ValueError("incomplete echo history")
        a, b = wait["signal"][-2:, 3]
        if min(a, b) >= .25:
            releases.add("gap")
        if .25 <= b < world2d.SONAR_MAX:
            releases.add("last")
            if .25 <= a < world2d.SONAR_MAX:
                releases.add("twice")
    for arm in echo_release.RULES:
        r, track = rows[arm], tracks[arm]
        if int(r["cut"]) != cut or r["due"] != (str(due) if due is not None else ""):
            raise ValueError("wrong cut or release clock")
        if int(r["released"]) != (arm in releases):
            raise ValueError("release does not follow delivered reports")
        prefix(wait, track)
        if arm in releases:
            if not np.any(track["decision"][:, 0] == due):
                raise ValueError("resumed without a fresh decision")
            same = tracks["last" if "last" in releases else "gap"]
        else:
            same = original if due is None else wait
        for name in same:
            np.testing.assert_array_equal(track[name], same[name], err_msg=f"{arm} {name}")
        # No forward tick is permitted on a close reading, including after the release.
        starts = np.arange(0, len(track["action"]), echo_clock.EVERY)
        if np.any((track["action"][starts, 1] > 0.) & (track["signal"][:len(starts), 3] < .25)):
            raise ValueError("forward despite a short echo")


def phase(row, track):
    from robot import region_report

    first = np.flatnonzero(track["touch"])
    if not len(first):
        return "none"
    tick = first[0] // region_report.STEPS
    if tick < int(row["cut"]):
        return "before"
    if tick >= len(track["action"]):
        return "lower"
    return "wait" if tick < int(row["due"]) else "resumed"


def check(job):
    directory, out, key, rows = job
    leg_trial.controller(directory)
    from robot import centre_audit, leg_report, passage_audit, speed_loop_trial, staged_audit

    condition, layout, seed = key
    start, posts, _, _ = rank_trial.draw(seed, layout)
    seconds = early_trial.SECONDS
    delays, _ = transport_trial.clocks(transport_trial.ages(directory), seed, "mid", seconds=seconds)
    with np.load(out / mirror_trial.filename(key)) as z:
        data = {k: z[k] for k in z.files if not k.endswith("_height_mm")}
    tracks = {a: dict(speed_loop_trial.trace(data, a), detection=data[f"{a}_detection"]) for a in rows}
    decisions(tracks, rows)
    loads, records = [], []
    leg_report.audit(list(rows.values()), out, contacts=loads)
    for load in loads:
        arm = load["arm"]
        row, track = rows[arm], tracks[arm]
        passage_audit.readings(row, track, delays=delays, draw=rank_trial.draw, seconds=seconds)
        errors = centre_audit.reconstruct(row, track, model="nearby")
        np.testing.assert_allclose(errors, data[arm + "_error"], rtol=0., atol=1e-12)
        staged_audit.motion(row, data, track, errors=errors, parent="spinhold")
        sources = weak_audit.sources(row, track, start, posts, condition.split("-")[-1])
        pair = tracks["wait"]["signal"][-2:, 3] if row["due"] else (None, None)
        records.append(dict(**load, **sources, phase=phase(row, track), previous=pair[0], last=pair[1]))
    return records


def audit(directory, out, groups, workers):
    from robot.mat_replay import write

    jobs = ((directory, out, key, rows) for key, rows in groups.items())
    with ProcessPoolExecutor(max_workers=workers) as pool:
        records = [r for batch in pool.map(check, jobs) for r in batch]
    write(out / "audit.tsv", records)
