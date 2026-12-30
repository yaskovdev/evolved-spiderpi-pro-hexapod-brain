"""Exp344. Pair a detector with and without the real prefix on the same numerical error law."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from robot import centre_audit, guard_report, staged_trial, view_persistence
from robot.mat_replay import write
from spider import forage2d


def changes(reset, linked):
    report, action = centre_audit.prefix(reset, linked)
    times = linked["decision"][:, 0]
    times = times[times > 0]
    n = len(times) if action is None else np.searchsorted(times, action, side="right")
    a, b = reset["detection"][:n], linked["detection"][:n]
    diff = np.flatnonzero(a[:, -1] != b[:, -1])
    raw = int(times[diff[0]]) if len(diff) else None
    source = np.flatnonzero((b[:, 5] == view_persistence.INITIAL) & b[:, 7].astype(bool))
    if len(diff) and diff[0] not in source:
        raise ValueError("first raw difference did not come from the real frame")
    if report is not None and (raw is None or raw > report):
        raise ValueError("measurement changed before a raw difference")
    copies = linked["detection"]
    return dict(first_raw=raw, first_read=report, first_action=action,
                copies=np.count_nonzero((copies[:, 5] == view_persistence.INITIAL) & copies[:, 7].astype(bool)),
                first_copy=int(times[source[0]]) if len(source) else None)


def first_views(out):
    raw = {}
    for r in guard_report.read(out / "transitions.tsv"):
        if r["kind"] == "step":
            first = int(r["first"])
            if raw.setdefault(r["name"], first) != first:
                raise ValueError("first raw detection changed with alignment")
    if len(raw) != 12 or {w for w, seen in raw.items() if not seen} != {"b4"}:
        raise ValueError("unexpected initial raw detections")
    return raw


def check(job):
    out, prior, key, rows, original, first = job
    condition, layout, seed = key
    name = f"{condition}-{layout}-{seed}.npz"
    with np.load(prior / name) as old, np.load(out / name) as new:
        old_data, data = ({k: z[k] for k in z.files} for z in (old, new))
    ref = rows["region"]
    point = complex(*data["region_initial"]) * np.exp(-1j * float(ref["heading"])) - forage2d.CAMERA_X
    initial = (np.angle(point), abs(point), first) if forage2d.in_mat_sight(np.angle(point), abs(point)) else None
    before, _ = centre_audit.motions(original, prior, old_data)
    after, records = centre_audit.motions(rows, out, data, initial=initial)
    switches = []
    for arm in staged_trial.ARMS:
        np.testing.assert_array_equal(before[arm]["initial"], after[arm]["initial"])
        if arm != "still":
            np.testing.assert_array_equal(before[arm]["decision"][0], after[arm]["decision"][0])
        diff = changes(before[arm], after[arm])
        if diff["first_action"] is None and rows[arm] != original[arm]:
            # Observations, marks and internal waypoints may change without any change in gait or outcome.
            for k in ("seconds", "touch", "contact_s", "loaded", "hit", "clean"):
                if rows[arm][k] != original[arm][k]:
                    raise ValueError("different outcome without a change in motion")
        switches.append(dict(condition=condition, layout=layout, seed=seed, walk=ref["walk"], arm=arm,
                             first_raw_seen=first, first_usable=int(data["region_decision"][0, 1]), **diff))
    return records, switches


def audit(out, prior, groups, reset, workers):
    raw = first_views(out)
    jobs = [(out, prior, key, rows, reset[key], raw[rows["region"]["walk"]]) for key, rows in groups.items()]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        audits, switches = zip(*pool.map(check, jobs))
    write(out / "audit.tsv", [r for batch in audits for r in batch])
    write(out / "switches.tsv", [r for batch in switches for r in batch])
