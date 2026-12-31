"""Exp354. Reconstruct both decisions and score delivered post echoes on the extra five seconds."""
import math
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from robot import leg_trial, mirror_trial, omit_audit, passage_trial, transport_trial, weak_audit


def branch(a, b, first):
    from robot import region_report

    t = int(leg_trial.match(a, b))
    for field in ("touch", "belly"):
        np.testing.assert_array_equal(a[field][:t * region_report.STEPS], b[field][:t * region_report.STEPS])
    if len(a["action"]) == len(b["action"]) == t:
        for field in ("touch", "belly", "q"):
            np.testing.assert_array_equal(a[field], b[field])
        if a["decision"][-1, -1] == b["decision"][-1, -1]:
            return None
    if first is None or t < first:
        raise ValueError("motion changed before the intervention")
    return t


def second(row, track, departure):
    from robot import cause_report, echo_clock, region_report, return_body, return_scan, route_menu
    from spider import sonar_route

    acts, d, s = (track[k] for k in ("action", "decision", "signal"))
    hz = return_body.HZ
    start = departure + 2 * hz
    end = start + len(return_scan.LOOKS) * hz
    active = d[(d[:, -2] <= 0.) & np.isfinite(d[:, 11])]
    interrupt = start if start in active[:, 0] else None
    if row["interrupt"] != ("" if interrupt is None else str(interrupt)):
        raise ValueError("wrong interruption time")
    scan = np.zeros(len(acts), bool)
    if interrupt is not None:
        scan[start:end] = True
        x, y = d[d[:, 0] == start, 11:13][0]
        axis = s[start // echo_clock.EVERY, 2] + math.atan2(y, x)
        for i, angle in enumerate(return_scan.LOOKS):
            tick = start + hz * i
            if tick >= len(acts):
                break
            error = math.remainder(axis + angle - s[tick // echo_clock.EVERY, 2], math.tau)
            turn = sonar_route.turn(error) if row["arm"] in ("look", "lookplan") else 0.
            np.testing.assert_array_equal(acts[tick:tick + hz, :3],
                                          np.tile([turn, 0., 0.], (min(hz, len(acts) - tick), 1)))
    np.testing.assert_array_equal(scan[departure:], acts[departure:, 3])
    replan = interrupt is not None and end in active[:, 0] and row["arm"] in ("stillplan", "lookplan")
    if replan:
        samples = s[start // echo_clock.EVERY + 1:end // echo_clock.EVERY + 1, :4]
        views = d[(d[:, 0] > start) & (d[:, 0] <= end)]
        target = views[-1, 11:13]
        choice, bend = cause_report.replay(samples, views[:, 4:11], target, route_menu.Scan("residual", None))
        if int(row["new_goal"]) != choice.goal or float(row["new_bend"]) != bend:
            raise ValueError("wrong second route")
    elif row["new_goal"] or row["new_bend"]:
        raise ValueError("extra choice")
    first = np.flatnonzero(track["touch"])
    phase = ""
    if len(first):
        if interrupt is None:
            phase = "uninterrupted"
        elif first[0] < start * region_report.STEPS:
            phase = "before"
        elif first[0] < min(end, len(acts)) * region_report.STEPS:
            phase = "during"
        else:
            phase = "after"
    return interrupt, end, phase


def echoes(track, start, posts, mode, interrupt, release):
    from robot import echo_clock, region_report
    from spider import world2d

    signal = track["signal"]
    ticks = np.arange(len(signal)) * echo_clock.EVERY
    raw, post, _ = weak_audit.forecast(track["q"][ticks], start, posts, mode)
    np.testing.assert_allclose(signal[:, 4], raw, rtol=0., atol=1e-10)
    if interrupt is None:
        return 0
    useful = post & (signal[:, 3] < world2d.SONAR_MAX) & (ticks > interrupt) & (ticks <= release)
    touched = np.flatnonzero(track["touch"])
    if len(touched):
        useful &= ticks * region_report.STEPS < touched[0]
    return int(useful.sum())


def check(job):
    directory, prior, weak, out, key, rows = job
    leg_trial.controller(directory)
    from robot import bend_report, centre_audit, leg_report, passage_audit, speed_loop_trial, staged_audit

    condition, layout, seed = key
    mode = condition.split("-")[-1]
    start, posts, _, _ = passage_trial.draw(seed, layout)
    delays, _ = transport_trial.clocks(transport_trial.ages(directory), seed, "mid")
    name = mirror_trial.filename(key)
    with np.load(omit_audit.source(prior, weak, mode) / name) as z:
        ref = speed_loop_trial.trace(z, "spinhold")
    _, views = bend_report.history(ref["action"], ref["signal"], ref["decision"])
    departure = int(views[-1, 0])
    with np.load(out / name) as z:
        data = {k: z[k] for k in z.files if not k.endswith("_height_mm")}
    tracks = {a: dict(speed_loop_trial.trace(data, a), detection=data[a + "_detection"]) for a in rows}
    loads, records = [], []
    leg_report.audit(list(rows.values()), out, contacts=loads)
    for load in loads:
        a = load["arm"]
        row, track = rows[a], tracks[a]
        if int(row["departure"]) != departure:
            raise ValueError("different first departure")
        passage_audit.readings(row, track, delays=delays)
        errors = centre_audit.reconstruct(row, track, model="nearby")
        np.testing.assert_allclose(errors, data[a + "_error"], rtol=0., atol=1e-12)
        original = dict(track, action=track["action"][:departure])
        stats = staged_audit.motion(row, data, original, errors=errors, parent="spinhold")
        interrupt, release, phase = second(row, track, departure)
        changed = branch(ref, track, interrupt)
        base = {"stillplan": "pause", "lookplan": "look"}.get(a)
        action = branch(tracks[base], track, release if row["new_goal"] else None) if base else None
        n = echoes(track, start, posts, mode, interrupt, release)
        records.append(dict(**load, **stats, phase=phase, closer=n, changed=changed, rerouted=action))
    return records


def audit(directory, prior, weak, out, rows, workers):
    from robot.mat_replay import write

    jobs = ((directory, prior, weak, out, key, batch) for key, batch in rows.items())
    with ProcessPoolExecutor(max_workers=workers) as pool:
        write(out / "audit.tsv", [r for batch in pool.map(check, jobs) for r in batch])
    write(out / "bursts.tsv", list(bursts(out, rows)))


def bursts(out, rows):
    """Post hoc: which new decisions did the same injected pulse reach on identical motion?"""
    from robot import return_body, return_scan, speed_loop_trial

    starts = {m: {(l, s) for c, l, s in rows if c == f"view-mid-{m}"} for m in ("both", "mixed")}
    if starts["both"] != starts["mixed"]:
        raise ValueError("different eligible starts for the clutter comparison")
    for layout, seed in sorted(starts["both"]):
        base, mixed = (("view-mid-" + m, layout, seed) for m in ("both", "mixed"))
        with np.load(out / mirror_trial.filename(base)) as x, np.load(out / mirror_trial.filename(mixed)) as y:
            for arm, old in rows[base].items():
                new = rows[mixed][arm]
                a, b = (speed_loop_trial.trace(z, arm) for z in (x, y))
                diff = weak_audit.compare(a, b, old, new)
                tick = diff["first_action"]
                release = int(old["interrupt"]) + len(return_scan.LOOKS) * return_body.HZ
                yield dict(layout=layout, seed=seed, arm=arm, **diff, release=release,
                           early=int(tick is not None and tick < release),
                           **{k: int(new[k]) - int(old[k]) for k in ("touch", "hit", "clean")})
