"""Exp393. Reconstruct velocities from the time of the request, not its arrival."""
import math
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256

import numpy as np

from robot import delivery_audit, direction_trial as trial, late_audit, leg_trial, mirror_trial, transport_trial


def groups(out, pilot, *, study=trial):
    from robot import leg_report, speed_loop_report

    batches = {key: {} for key in study.keys(pilot)}
    for seconds in study.DEADLINES:
        index = speed_loop_report.indexed(out / str(seconds) / "returns.tsv")
        for key, batch in batches.items():
            start, _, mask, ghost = study.draw(key[2], key[1])
            heading = math.remainder(math.radians(start["heading"]), math.tau)
            group = batch[seconds] = {a: index.pop((*key, a)) for a in study.ARMS}
            for a, r in group.items():
                if (r["walk"] != str(key[2]) or r["masked"] != "".join(map(str, mask.astype(int)))
                        or int(r["ghost"]) != ghost or int(r["hidden"]) != mask.all()
                        or not math.isclose(float(r["heading"]), heading)
                        or not math.isclose(float(r["distance"]), start["dx"])):
                    raise ValueError("mismatched direction start")
                if r["stop"] not in leg_report.STOPS or (a == "still") != (r["stop"] == "still"):
                    raise ValueError("invalid termination")
                if a in trial.floor_direction.METHODS:
                    if any(r[k] != group["spinhold"][k] for k in ("mark_tick", "trigger_tick", "goal", "bend")):
                        raise ValueError("direction change affected the first route")
        if index:
            raise ValueError("extra motions")
    return batches


def reference(root, out, batches):
    from robot import speed_loop_report

    for clock, arms in (("now", ("still",)), ("usual", trial.late_trial.ARMS[1:])):
        old = root / "exp367" / clock
        rows = speed_loop_report.indexed(old / "returns.tsv")
        for key, pair in batches.items():
            name = mirror_trial.filename(key)
            with np.load(old / name) as prior, np.load(out / "24" / name) as new:
                for a in arms:
                    if rows[*key, a] != pair[24][a]:
                        raise ValueError(f"changed exp367 score: {key} {a}")
                    fields = {k for k in prior.files if k.startswith(a + "_")}
                    if not fields or fields != {k for k in new.files if k.startswith(a + "_")}:
                        raise ValueError("different pilot histories")
                    for k in fields:
                        np.testing.assert_array_equal(new[k], prior[k], err_msg=k)


def velocities(signal, method, stats, commands, due, starts):
    from robot.echo_clock import EVERY

    ticks = np.arange(len(commands))
    ref = np.r_[0, starts][np.searchsorted(due, ticks, side="right")]
    # On a fall the last tick is not executed and has no new gyro or sonar sample.
    sample = np.minimum(ticks // EVERY, len(signal) - 1)
    angle = signal[ref // EVERY, 2] - signal[sample, 2]
    f, l = commands[:, 1:].T
    v = np.where(f >= 0., 188., 160.) * f + 88j * l
    desired = v * np.exp(1j * angle)
    forward = desired.real / np.where(desired.real >= 0., 188., 160.)
    left = desired.imag / 88.
    scale = np.maximum(1., 2 * np.maximum(abs(forward), abs(left)))
    moving = (abs(v) > 0.) & (ticks < ticks[-1])
    stats.update(moving=moving.sum(), limited=(moving & (scale > 1. + 1e-13)).sum(),
                 max_deg=np.degrees(np.abs(angle[moving])).max(initial=0.))
    if method == "limit":
        forward, left = f, l
    return np.column_stack((commands[:, 0], forward / scale, left / scale))


def replay(directory, folder, key, rows, seconds, *, study=trial):
    from robot import centre_audit, leg_report, passage_audit, speed_loop_trial, staged_audit, weak_audit

    start, posts, _, _ = study.draw(key[2], key[1])
    delays, _ = transport_trial.clocks(transport_trial.ages(directory), key[2], "mid")
    path = folder / mirror_trial.filename(key)
    with np.load(path) as z:
        data = {k: z[k] for k in z.files}
    loads, records, tracks = [], [], {}
    leg_report.audit(list(rows.values()), folder, contacts=loads)
    for load in loads:
        arm = load["arm"]
        row = rows[arm]
        tr = tracks[arm] = speed_loop_trial.trace(data, arm)
        tr.update({k: data[f"{arm}_{k}"] for k in ("queue", "yaw", "detection")})
        stats = dict(moving=None, limited=None, max_deg=None)
        transform = None
        if arm in trial.floor_direction.METHODS:
            transform = partial(velocities, tr["signal"], arm, stats)
            if np.any(abs(tr["action"][:, 1:3]) > .5):
                raise ValueError("exceeded half translation demand")
        requested = late_audit.queue("usual", row, tr, seconds=seconds, transform=transform)
        if arm != "still":
            late_audit.odometry(tr)
        passage_audit.readings(row, tr, draw=study.draw, delays=delays, seconds=seconds)
        weak_audit.sources(row, tr, start, posts, key[0].split("-")[-1])
        errors = centre_audit.reconstruct(row, tr, model="nearby")
        np.testing.assert_allclose(errors, data[arm + "_error"], rtol=0., atol=1e-12)
        chooser = delivery_audit.chooser(dict(tr, action=requested), data.get(arm + "_delivered"))
        parent = study.parent(arm)
        if parent in trial.late_trial.omit_trial.SEARCHES:
            data[arm + "_action"] = requested
            tr.update({k: data[f"{arm}_{k}"] for k in ("views", "probe")})
            if tr["action"][:int(row["mark_tick"]) if row["mark_tick"] else None, 1:3].any():
                raise ValueError("translation before a mark")
        staged_audit.motion(row, data, chooser, parent=parent, errors=errors, check_route=delivery_audit.route)
        records.append(dict(deadline=seconds, **load, ticks=len(tr["action"]), reports=len(tr["signal"]),
                            decisions=len(tr["decision"]), **stats, change=None, history_sha256="",
                            **{k: row[k] for k in ("stop", "pending", "touch", "hit", "clean")}))
    records[0]["history_sha256"] = sha256(path.read_bytes()).hexdigest()
    base = tracks["spinhold"]
    for r in records:
        a = r["arm"]
        if a in trial.floor_direction.METHODS:
            tr = tracks[a]
            change = r["change"] = staged_audit.divergence(base, tr)
            if change is None and r["stop"] != rows["spinhold"]["stop"]:
                raise ValueError("different stop without changed motion")
            n = None if change is None else np.searchsorted(base["queue"][:, 0], change, side="right")
            for k in ("queue", "detection"):
                np.testing.assert_array_equal(base[k][:n], tr[k][:n])
    return records, tracks


def deadline(full, short, long_stop, short_stop):
    from robot import echo_clock, watch_audit

    n, m = len(short["action"]), len(full["action"])
    if n != min(trial.DEADLINES[0] * echo_clock.HZ, m):
        raise ValueError("changed gait before the deadline")
    if n < m and short_stop not in ("timeout", "still"):
        raise ValueError("unexplained early stop")
    if n == m and short_stop != long_stop and (short_stop, long_stop) != ("timeout", "near"):
        raise ValueError("different stops on the same tick")
    watch_audit.compare(full, short, n == m)


def check(job):
    directory, out, key, batch = job
    leg_trial.controller(directory)
    records, tracks = [], {}
    for s, rows in batch.items():
        audit_rows, tracks[s] = replay(directory, out / str(s), key, rows, s)
        records.extend(audit_rows)
    for a in trial.ARMS:
        deadline(tracks[40][a], tracks[24][a], batch[40][a]["stop"], batch[24][a]["stop"])
    return records


def audit(directory, out, batches, workers, pilot):
    from robot.mat_replay import write

    if pilot:
        reference(directory.parent, out, batches)
    jobs = ((directory, out, k, batch) for k, batch in batches.items())
    records = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, results in enumerate(pool.map(check, jobs), 1):
            records.extend(results)
            if i % 32 == 0:
                print(i, "checked,", len(records), "motions", flush=True)
    write(out / "audit.tsv", records)
