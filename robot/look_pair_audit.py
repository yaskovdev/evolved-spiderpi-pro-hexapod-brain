"""Exp395. Reconstruct the search from the gyro, issued turns and usable observations alone."""
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from robot import direction_audit, leg_trial, look_pair_trial as trial, mirror_trial


def forecasts(arm, yaw, reports, issued):
    from robot import target_search
    from spider import forage2d, step_guard, world2d

    centres = target_search.CENTRES @ np.array([1., 1j])
    turns = np.radians([0., 14., -14., 28., -28.])
    mass = np.ones(len(centres))
    past = []
    recent = -np.inf

    def chance(heading, views):
        z = centres * np.exp(-1j * heading) - forage2d.CAMERA_X
        field = ((z.real >= forage2d.MAT_NEAR) & (abs(np.angle(z)) < forage2d.FIELD)
                 & (abs(z) < forage2d.REACH))
        p = .55 * field
        if arm == "repeat":
            # Visit close headings first, assigning each candidate to just one past view.
            left = field.copy()
            near = sorted(reversed(views), key=lambda v: abs(math.remainder(v[0] - heading, math.tau)))
            for old, possible, hit in near:
                delta = abs(math.remainder(old - heading, math.tau))
                if delta >= math.pi / 6:
                    break
                use = left & possible
                w = .8 * (1. - delta * 6 / math.pi)
                p[use] = (1. - w) * .55 + w * hit
                left[use] = False
        return p, field, z

    for i, (seen, angle, distance) in enumerate(reports):
        exposure = yaw[i] - (yaw[i] - yaw[max(0, i - 1)]) / 5.
        p, field, z = chance(exposure, past)
        if seen:
            recent = i
            sd = .08 * abs(z)
            e = (angle - np.angle(z)) / np.radians(4.) + 1j * (distance - abs(z)) / sd
            mass *= np.maximum(1e-5, p * np.exp(-abs(e) ** 2 / 2) / sd)
        else:
            mass *= 1. - p
        mass /= mass.sum()
        past.append((exposure, field, seen))
        base = yaw[i] + (.08 * issued[i - 1] * step_guard.TURN * world2d.DECIDE if i else 0.)
        scores = []
        for turn in turns:
            first = base + .72 * turn
            p, visible, _ = chance(first, past)
            if i + 1 - recent > 10:
                p *= chance(base + turn, [*past, (first, visible, True)])[0]
            scores.append(mass @ p)
        best = next(t for t, s in zip(turns, scores, strict=True) if max(scores) - s <= 1e-12)
        yield np.r_[best, scores]


def choices(row, tr):
    from robot.echo_clock import EVERY
    from spider import sonar_route

    log, q = tr["views"], tr["queue"]
    d = tr["decision"][:len(log)]
    yaw = tr["signal"][d[:, 0].astype(int) // EVERY, 2]
    trigger = float(row["trigger_tick"] or np.inf)
    predictions = forecasts(row["arm"], yaw, d[:, 1:4], q[:, 2])
    count = 0
    for i, (entry, prediction) in enumerate(zip(log, predictions, strict=True)):
        seen = bool(d[i, 1])
        if entry[3] != (not seen):
            raise ValueError("blank history not from delivered observations")
        if d[i, 0] < trigger:
            np.testing.assert_array_equal(q[i, 2:5], entry[:3])
            if not np.isnan(entry[4:]).all():
                raise ValueError("premature forecast")
        else:
            np.testing.assert_allclose(entry[4:], prediction, rtol=0., atol=1e-12)
            turn = 0. if seen else sonar_route.turn(prediction[0])
            np.testing.assert_array_equal(q[i, 2:5], [turn, 0., 0.])
            count += 1
    return count


def difference(a, b, trigger):
    from robot import staged_audit

    change = staged_audit.divergence(a, b)
    n = min(len(a["queue"]), len(b["queue"]))
    x, y = a["queue"][:n], b["queue"][:n]
    different = np.flatnonzero((x != y).any(axis=1))
    if not len(different):
        if change is not None or len(a["queue"]) != len(b["queue"]):
            raise ValueError("different motion without a changed request")
        np.testing.assert_array_equal(a["detection"], b["detection"])
        return None, None
    i = different[0]
    tick, due = map(int, x[i, :2])
    if (not trigger or tick < int(trigger) or x[i, 2] == y[i, 2] or a["decision"][i, 1]
            or np.isfinite(a["decision"][i, 11]) or x[i, 3:].any() or y[i, 3:].any()):
        raise ValueError("first change is not a turn after a blank during search")
    np.testing.assert_array_equal(a["views"][:i + 1, :3], b["views"][:i + 1, :3])
    np.testing.assert_array_equal(a["detection"][:i + 1], b["detection"][:i + 1])
    if change != (due if due < min(len(a["action"]), len(b["action"])) else None):
        raise ValueError("turn did not change on delivery")
    return tick, change


def check(job):
    directory, out, cases = job
    leg_trial.controller(directory)
    from robot import centre_audit

    tracks, results = {}, []
    for key, batch in cases.items():
        camera = key[0].split("-")[0]
        for s, rows in batch.items():
            records, tr = direction_audit.replay(directory, out / str(s), key, rows, s, study=trial)
            tracks[camera, s] = tr
            trigger = rows["spinhold"]["trigger_tick"]
            for r in records:
                arm = r["arm"]
                r.update(request=None, direct_request=None, direct_change=None, forecasts=0)
                if arm in trial.EXTRA:
                    if rows[arm]["trigger_tick"] != trigger:
                        raise ValueError("different search opportunity")
                    r["forecasts"] = choices(rows[arm], tr[arm])
                    r["request"], r["change"] = difference(tr["spinhold"], tr[arm], trigger)
                    if arm == "repeat":
                        r["direct_request"], r["direct_change"] = difference(tr["fresh"], tr[arm], trigger)
            results.extend(records)
        for a in trial.ARMS:
            direction_audit.deadline(tracks[camera, 40][a], tracks[camera, 24][a],
                                     batch[40][a]["stop"], batch[24][a]["stop"])
    for x, y in combinations(trial.CAMERAS, 2):
        for s in trial.DEADLINES:
            for a in trial.ARMS:
                centre_audit.prefix(tracks[x, s][a], tracks[y, s][a])
    return results


def triples(keys):
    cases = {}
    for key in keys:
        c, layout, seed = key
        cases.setdefault((c.split("-")[-1], layout, seed), []).append(key)
    return cases.values()


def audit(directory, out, batches, workers, pilot):
    from robot.mat_replay import write

    if pilot:
        direction_audit.reference(directory.parent, out, {k: b for k, b in batches.items() if k[0].startswith("view-")})
    jobs = ((directory, out, {k: batches[k] for k in keys}) for keys in triples(batches))
    records = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, result in enumerate(pool.map(check, jobs), 1):
            records.extend(result)
            if i % 16 == 0:
                print(i, "triples checked,", len(records), "motions", flush=True)
    write(out / "audit.tsv", records)


def compact(job):
    directory, out, keys = job
    leg_trial.controller(directory)
    from robot import speed_loop_report
    from robot.mat_replay import write

    with TemporaryDirectory(dir=out) as tmp:
        folder = Path(tmp)
        cases = {k: {} for k in keys}
        for s in trial.DEADLINES:
            (folder / str(s)).mkdir()
        motions = [trial.run((directory, folder, k)) for k in keys]
        for s in trial.DEADLINES:
            path = folder / str(s) / "returns.tsv"
            write(path, [r for motion in motions for r in motion[s]])
            index = speed_loop_report.indexed(path)
            for k in keys:
                cases[k][s] = {a: index.pop((*k, a)) for a in trial.ARMS}
            if index:
                raise ValueError("extra motion")
        records = check((directory, folder, cases))
        for k in keys:
            if k[0].startswith("view-"):
                for s in trial.DEADLINES:
                    path = Path(str(s)) / mirror_trial.filename(k)
                    (folder / path).rename(out / path)
        return motions, records


def run(directory, out, workers, pilot):
    from robot.mat_replay import write

    out.mkdir(parents=True, exist_ok=False)
    rows = {s: [] for s in trial.DEADLINES}
    for s in rows:
        (out / str(s)).mkdir()
    jobs = ((directory, out, keys) for keys in triples(trial.keys(pilot)))
    records = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (motions, checked) in enumerate(pool.map(compact, jobs), 1):
            records.extend(checked)
            for s in rows:
                rows[s].extend(r for motion in motions for r in motion[s])
            if i % 16 == 0:
                print(i, "triples run and checked,", len(records), "motions", flush=True)
    for s in rows:
        write(out / str(s) / "returns.tsv", rows[s])
    write(out / "audit.tsv", records)
    if pilot:
        batches = direction_audit.groups(out, pilot, study=trial)
        direction_audit.reference(directory.parent, out, {k: b for k, b in batches.items() if k[0].startswith("view-")})
