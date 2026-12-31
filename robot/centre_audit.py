"""Exp343. Recover the conditional camera law and compare all common motion prefixes."""
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations

import numpy as np

from robot import centre_error, guard_report, leg_report, persistence_report, region_report
from robot import speed_loop_trial, staged_audit, staged_trial, view_persistence
from robot.mat_replay import write
from spider import forage2d


def reconstruct(row, track, *, model=None):
    """Predict each raw report given the preceding residuals, without using the trial's factor."""
    if model is None:
        _, model, _ = row["condition"].split("-")
    log, decisions = track["detection"], track["decision"]
    noise = persistence_report.clocks(int(row["seed"]), max(40, len(log)))[:len(log), 2:].copy()
    if model == "fresh" or not len(log):
        return noise
    selected = np.flatnonzero(log[:, -1])
    points = log[selected, 1:3]
    residuals = noise[selected]
    start = int(decisions[0, 0] == 0 and decisions[0, 1])
    if start:
        delta = complex(*track["initial"]) * np.exp(-1j * float(row["heading"])) - forage2d.CAMERA_X
        bearing, distance = np.angle(delta), abs(delta)
        points = np.vstack(([bearing, distance], points))
        first = [(decisions[0, 2] - bearing) / np.radians(4.), (decisions[0, 3] / distance - 1.) / .08]
        residuals = np.vstack((first, residuals))
    offsets = (points[:, None] - points) / [np.radians(28.), .30]
    covariance = .9 * np.exp(-.5 * np.square(offsets).sum(axis=-1) * (model == "nearby"))
    np.fill_diagonal(covariance, 1.)
    for i in range(1, len(points)):
        weights = np.linalg.solve(covariance[:i, :i], covariance[:i, i])
        std = np.sqrt(1. - weights @ covariance[:i, i])
        residuals[i] = weights @ residuals[:i] + std * residuals[i]
    noise[selected] = residuals[start:]
    return noise


def prefix(a, b):
    first, motion = persistence_report.prefix(a, b)
    end = None if motion is None else motion * region_report.STEPS
    for k in ("touch", "belly"):
        np.testing.assert_array_equal(a[k][:end], b[k][:end])
    if motion is None:
        np.testing.assert_array_equal(a["q"], b["q"])
    return first, motion


def motions(rows, out, data, *, initial=None, model=None):
    contacts, records = [], []
    leg_report.audit(list(rows.values()), out, contacts=contacts)
    tracks = {a: dict(speed_loop_trial.trace(data, a), detection=data[f"{a}_detection"]) for a in staged_trial.ARMS}
    events = staged_audit.compare(rows, tracks)
    for contact in contacts:
        arm = contact["arm"]
        track = tracks[arm]
        errors = reconstruct(rows[arm], track, model=model)
        np.testing.assert_allclose(data[f"{arm}_error"], errors, atol=1e-12, rtol=0.)
        stats = staged_audit.motion(rows[arm], data, track, errors=errors, initial=initial)
        records.append(dict(**contact, **stats, **events[arm]))
    return tracks, records


def check(job):
    out, prior, seed, batches = job
    records, changes, history = [], [], {}
    for (camera, model), rows in batches.items():
        condition = f"{camera}-{model}-ordinary"
        with np.load(out / f"{condition}-patch-{seed}.npz") as z:
            data = {k: z[k] for k in z.files}
        if model == "fresh":
            with np.load(prior / f"{camera}-ordinary-patch-{seed}.npz") as old:
                for k in old.files:
                    np.testing.assert_array_equal(data[k], old[k], err_msg=f"{condition} {seed} {k}")
        history[camera, model], batch = motions(rows, out, data)
        records.extend(batch)
    for (camera, model), (c, m) in combinations(history, 2):
        if c != camera and m != model:
            continue
        for arm in staged_trial.ARMS:
            a, b = history[camera, model][arm], history[c, m][arm]
            report, action = prefix(a, b)
            if c == camera:
                count = None if action is None else np.count_nonzero((a["decision"][:, 0] > 0) &
                                                                      (a["decision"][:, 0] <= action))
                np.testing.assert_array_equal(a["detection"][:count], b["detection"][:count])
                changes.append(dict(camera=camera, left=model, right=m, seed=seed,
                                    walk=batches[camera, model][arm]["walk"], arm=arm,
                                    first_read=report, first_action=action))
    return records, changes


def audit(out, prior, groups, workers):
    seen = set()
    for row in guard_report.read(prior / "returns.tsv"):
        if row["layout"] != "patch":
            continue
        camera, echo = row["condition"].split("-")
        condition = f"{camera}-fresh-{echo}"
        key = condition, "patch", int(row["seed"])
        if dict(row, condition=condition) != groups[key][row["arm"]]:
            raise ValueError("changed exp341 outcome")
        seen.add((*key, row["arm"]))
    if len(seen) != len(groups) * len(staged_trial.ARMS) // len(centre_error.MODELS):
        raise ValueError("incomplete exp341 reference")
    jobs = []
    for seed in sorted({key[2] for key in groups}):
        batches = {(c, m): groups[f"{c}-{m}-ordinary", "patch", seed]
                   for c in view_persistence.MODELS for m in centre_error.MODELS}
        jobs.append((out, prior, seed, batches))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        audits, switches = zip(*pool.map(check, jobs))
    write(out / "audit.tsv", [r for batch in audits for r in batch])
    write(out / "switches.tsv", [r for batch in switches for r in batch])
