"""Exp353. When did the missing post first change a delivered report, and when did motion diverge?"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from robot import leg_trial, omit_trial as trial, weak_audit


def source(prior, weak, mode):
    return prior if mode in weak_audit.REFERENCES else weak


def prefix(old, new, a, b):
    from robot import echo_clock, region_report

    x, y = a["action"], b["action"]
    n = min(len(x), len(y))
    changed = np.flatnonzero((x[:n, :3] != y[:n, :3]).any(axis=1))
    end = int(changed[0]) if len(changed) else n
    action = end if len(changed) or len(x) != len(y) or old["stop"] != new["stop"] else None
    np.testing.assert_array_equal(a["initial"], b["initial"])
    np.testing.assert_array_equal(a["q"][:end + 1], b["q"][:end + 1])
    for name in ("touch", "belly"):
        np.testing.assert_array_equal(a[name][:end * region_report.STEPS], b[name][:end * region_report.STEPS])
    if not len(changed) and len(x) == len(y):
        for name in ("q", "touch", "belly"):
            np.testing.assert_array_equal(a[name], b[name])

    k = end // echo_clock.EVERY + 1
    s, t = a["signal"][:k], b["signal"][:k]
    np.testing.assert_array_equal(s[:, [0, 1, 2, 5]], t[:, [0, 1, 2, 5]])
    # A rejected post can block a ray and make the original report longer, not shorter.
    shorter = np.flatnonzero(s[:, 3] < t[:, 3]) * echo_clock.EVERY
    longer = np.flatnonzero(s[:, 3] > t[:, 3]) * echo_clock.EVERY
    sonar = min((int(d[0]) for d in (shorter, longer) if len(d)), default=None)
    u, v = [track["decision"][track["decision"][:, 0] <= end] for track in (a, b)]
    if len(u) != len(v):
        extra = u if len(u) > len(v) else v
        if abs(len(u) - len(v)) != 1 or extra[-1, 0] != end or "near" not in (old["stop"], new["stop"]):
            raise ValueError("unexpected loss of a decision")
    m = min(len(u), len(v))
    np.testing.assert_array_equal(u[:m, :4], v[:m, :4])
    walls = u[:m, 0][(u[:m, 4:11] != v[:m, 4:11]).any(axis=1)]
    wall = int(walls[0]) if len(walls) else None
    read = min((d for d in (sonar, wall) if d is not None), default=None)
    if action is not None and (read is None or read > action):
        raise ValueError("changed action before changed report")
    return dict(first_sonar=sonar, first_wall=wall, first_read=read, first_action=action,
                first_shorter=int(shorter[0]) if len(shorter) else None,
                first_longer=int(longer[0]) if len(longer) else None)


def check(job):
    directory, prior, weak, out, key, controls, rows = job
    leg_trial.controller(directory)
    from robot import centre_audit, leg_report, passage_audit, speed_loop_trial, staged_audit

    condition, layout, seed = key
    mode = condition.split("-")[-1]
    start, posts, _, _ = trial.passage.draw(seed, layout)
    delays, _ = trial.transport_trial.clocks(trial.transport_trial.ages(directory), seed, "mid")
    name = f"{condition}-{layout}-{seed}.npz"
    with np.load(source(prior, weak, mode) / name) as z:
        refs = {a: speed_loop_trial.trace(z, a) for a in trial.SEARCHES}
    with np.load(out / name) as z:
        data = {k: z[k] for k in z.files if not k.endswith("_height_mm")}
    loads, records = [], []
    leg_report.audit(list(rows.values()), out, contacts=loads)
    for load in loads:
        arm = load["arm"]
        row = rows[arm]
        parent, i = trial.ARMS[arm]
        old = controls[parent]
        track = dict(speed_loop_trial.trace(data, arm), detection=data[arm + "_detection"])
        passage_audit.readings(row, track, delays=delays, omit=i)
        remaining = [p for j, p in enumerate(posts) if i != j]
        echoes = weak_audit.sources(row, track, start, remaining, mode)
        errors = centre_audit.reconstruct(row, track, model="nearby")
        np.testing.assert_allclose(errors, data[arm + "_error"], rtol=0., atol=1e-12)
        stats = staged_audit.motion(row, data, track, errors=errors, parent=parent)
        changes = prefix(old, row, refs[parent], track)
        if mode == "silent" and changes["first_sonar"] is not None:
            raise ValueError("omitting a silent post changed sonar")
        if old["masked"][i] == "1" and changes["first_wall"] is not None:
            raise ValueError("omitting a hidden post changed a sector")
        records.append(dict(**load, **changes, **stats, **echoes))
    return records


def audit(directory, prior, weak, out, groups, rows, workers):
    from robot.mat_replay import write

    jobs = ((directory, prior, weak, out, key, groups[key], batch) for key, batch in rows.items())
    with ProcessPoolExecutor(max_workers=workers) as pool:
        write(out / "audit.tsv", [r for batch in pool.map(check, jobs) for r in batch])
