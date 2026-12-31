"""Exp367. Replay requested and executed commands separately and rescore every physical stop."""
from concurrent.futures import ProcessPoolExecutor
import math

import numpy as np

from robot import delivery_audit, delivery_trial, late_command, late_trial as trial, leg_trial, mirror_trial

PAIRS = (("now", "usual"), ("now", "hold"), ("now", "tread"), ("usual", "hold"), ("usual", "tread"),
         ("hold", "tread"))


def index(out, pilot):
    from robot import leg_report, speed_loop_report

    groups = {k: {} for k in (delivery_trial.pilots() if pilot else trial.keys())}
    for clock in late_command.CLOCKS:
        rows = speed_loop_report.indexed(out / clock / "returns.tsv")
        for key, batch in groups.items():
            arms = trial.ARMS if clock == "now" else trial.ARMS[1:]
            group = batch[clock] = {a: rows.pop((*key, a)) for a in arms}
            ref = batch["now"]["region"]
            start, _, mask, ghost = trial.draw(key[2], key[1])
            if (not math.isclose(float(ref["heading"]), math.remainder(math.radians(start["heading"]), math.tau))
                    or not math.isclose(float(ref["distance"]), start["dx"]) or ref["walk"] != start["walk"]
                    or ref["masked"] != "".join(map(str, mask.astype(int))) or int(ref["ghost"]) != ghost
                    or int(ref["hidden"]) != mask.all()):
                raise ValueError(f"wrong start {key}")
            for a, r in group.items():
                if any(r[k] != ref[k] for k in ("walk", "heading", "distance", "offset", "masked", "hidden", "ghost")):
                    raise ValueError("unpaired starts")
                if r["stop"] not in leg_report.STOPS or (a == "still") != (r["stop"] == "still"):
                    raise ValueError("invalid stop")
        if rows:
            raise ValueError("extra returns")
    return groups


def odometry(track):
    from robot import echo_clock
    from robot.floor_replay import live_brain

    acts, signal, yaw = track["action"][:, :3], track["signal"], track["yaw"]
    if len(yaw) != len(acts):
        raise ValueError("missing gyro history")
    ticks = np.arange(len(signal)) * echo_clock.EVERY
    cuts = np.flatnonzero(np.any(np.diff(acts, axis=0), axis=1)) + 1
    edges = np.union1d(cuts[cuts < ticks[-1]], ticks)
    angles = np.r_[yaw, signal[-1, 2]]
    np.testing.assert_array_equal(angles[ticks], signal[:, 2])
    pose = live_brain.Pose()
    points = [pose.pos.copy()]
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        pose.walked(acts[a], angles[a], angles[b], (b - a) / echo_clock.HZ, elapsed=True)
        if not b % echo_clock.EVERY:
            points.append(pose.pos.copy())
    np.testing.assert_allclose(points, signal[:, :2], atol=1e-13, rtol=0.)


def queue(clock, row, track, *, first_view=False, seconds=trial.SECONDS, transform=None):
    from robot.echo_clock import EVERY, HZ

    q, action, decision = track["queue"], track["action"], track["decision"]
    n, limit = len(action), (seconds - int(first_view)) * HZ
    if n > limit or row["stop"] in ("still", "timeout") and n != limit:
        raise ValueError("wrong deadline")
    if row["stop"] == "still":
        if len(q) or len(track["yaw"]):
            raise ValueError("active standing controller")
        return action
    np.testing.assert_array_equal(q[:, 0], decision[:, 0])
    np.testing.assert_array_equal(q[:, 0], (np.arange(len(q)) + int(not first_view)) * HZ)
    if (q[:-1, 5].any() or decision[:-1, -1].any() or (q[q[:, 5] == 1, 2:5] != 0.).any()
            or (len(q) and not n - HZ <= q[-1, 0] <= n)):
        raise ValueError("invalid rest or decision clock")
    starts = q[:, 0].astype(int)
    delays = np.full(len(q), 2)
    delays[:1] = 8
    event = None
    moves = np.flatnonzero(q[:-1, 3:5].any(axis=1))
    if clock == "now":
        delays[:] = 0
    elif clock in ("hold", "tread") and len(moves):
        j = moves[0] + 1
        delays[j] = 20
        event = starts[j]
    due = starts + delays
    np.testing.assert_array_equal(q[:, 1], due)
    if row["event"] != ("" if event is None else str(event)):
        raise ValueError("incorrect delayed command")
    times = np.arange(n + 1)
    demands = np.vstack([np.zeros(3), q[:, 2:5]])
    executed = demands[np.searchsorted(due, times, side="right")]
    if event is not None and clock == "tread":
        executed[event + 2:event + 20] = 0.
    if transform is None:
        np.testing.assert_array_equal(executed[:n], action[:, :3])
    else:
        executed = transform(executed, due, starts)
        np.testing.assert_allclose(executed[:n], action[:, :3], atol=1e-14, rtol=0.)
    pending = bool(len(q) and q[-1, 5])
    if pending and due[-1] < n or int(row["pending"]) != (pending and row["stop"] != "rest"):
        raise ValueError("missed or mislabelled rest")
    if row["stop"] == "rest" and (not pending or due[-1] != n):
        raise ValueError("premature rest")
    # A fall or a boundary exit ends a step before the next sample or decision.
    cut = row["stop"] in ("fall", "edge")
    ticks = times[:n + 1 - cut]
    close = track["signal"][ticks // EVERY, 3] < .25
    pre = (ticks % EVERY == 0) & close & np.r_[False, action[:, 1] > 0.][:len(ticks)]
    post = close & (executed[ticks, 1] > 0.) & (ticks < limit)
    if np.any((pre | post)[:n]) or (row["stop"] == "near") != (not cut and (pre[n] or post[n])):
        raise ValueError("missed local stop")
    if not cut and pending and due[-1] == n and not pre[n] and row["stop"] != "rest":
        raise ValueError("discarded a delivered rest")
    last = n - int(cut or pre[n])
    if len(q) != last // HZ + int(first_view):
        raise ValueError("wrong decision count")
    requested = action.copy()
    requested[:, :3] = demands[np.searchsorted(starts, times[:n], side="right")]
    return requested


def replay(out, clock, key, rows, delays):
    from robot import centre_audit, leg_report, passage_audit, speed_loop_trial, staged_audit, weak_audit

    folder = out / clock
    start, posts, _, _ = trial.draw(key[2], key[1])
    with np.load(folder / mirror_trial.filename(key)) as z:
        data = {k: z[k] for k in z.files}
    loads, records, tracks = [], [], {}
    leg_report.audit(list(rows.values()), folder, contacts=loads)
    for load in loads:
        a = load["arm"]
        r = rows[a]
        trace = tracks[a] = speed_loop_trial.trace(data, a)
        trace.update({k: data[f"{a}_{k}"] for k in ("queue", "yaw", "detection")})
        requested = queue(clock, r, trace)
        if a != "still":
            odometry(trace)
        passage_audit.readings(r, trace, draw=trial.draw, delays=delays, seconds=trial.SECONDS)
        errors = centre_audit.reconstruct(r, trace, model="nearby")
        np.testing.assert_allclose(errors, data[a + "_error"], rtol=0., atol=1e-12)
        chooser = delivery_audit.chooser(dict(trace, action=requested), data.get(a + "_delivered"))
        # The search policy's output precedes the delayed command actually applied to the gait.
        if a in trial.omit_trial.SEARCHES:
            data[a + "_action"] = requested
            if trace["action"][:int(r["mark_tick"]) if r["mark_tick"] else None, 1:3].any():
                raise ValueError("translation before a mark")
        staged_audit.motion(r, data, chooser, errors=errors, check_route=delivery_audit.route)
        weak_audit.sources(r, trace, start, posts, key[0].split("-")[-1])
        records.append(dict(clock=clock, **load, ticks=len(trace["action"]), reports=len(trace["signal"]),
                            decisions=len(trace["decision"]), routes=int(bool(r["bend"])), event=r["event"],
                            pending=r["pending"], stop=r["stop"]))
    return records, tracks


def reference(old, out, key, rows):
    from robot import speed_loop_report

    name = mirror_trial.filename(key)
    with np.load(out / "now" / name) as new:
        for cell, arms in (("pilot-all", trial.ARMS[:3]), ("pilot-last", trial.ARMS[3:])):
            prior = speed_loop_report.indexed(old / cell / "returns.tsv")
            for a in arms:
                if any(rows[a][k] != v for k, v in prior[*key, a].items()):
                    raise ValueError(f"changed pilot {key} {a}")
            with np.load(old / cell / name) as z:
                for field in z.files:
                    if field.split("_", 1)[0] in arms:
                        np.testing.assert_array_equal(new[field], z[field], err_msg=field)


def compare(a, b, base, clock, first, second):
    from robot import staged_audit

    change = staged_audit.divergence(a, b)
    end = min(len(a["queue"]), len(b["queue"]))
    if change is not None:
        end = min(end, np.searchsorted(a["queue"][:, 0], change, side="right"))
    fields = [0, 2, 3, 4, 5]
    np.testing.assert_array_equal(a["queue"][:end, fields], b["queue"][:end, fields])
    np.testing.assert_array_equal(a["detection"][:end], b["detection"][:end])
    np.testing.assert_array_equal(a["initial"], b["initial"])
    if base != "now":
        if base == "hold" and first["event"] != second["event"]:
            raise ValueError("different delay opportunities")
        if change is not None and (not second["event"] or change < int(second["event"]) + 2):
            raise ValueError("premature reaction to the long delay")
    if change is None and first["stop"] != second["stop"]:
        # A request made at the deadline counts only with immediate delivery.
        if not (base == "now" and first["stop"] == "rest" and second["stop"] == "timeout"
                and second["pending"] == "1"):
            raise ValueError("different stop without a change in motion")
    return dict(base=base, clock=clock, arm=first["arm"], shared=end, change=change, event=second["event"])


def check(job):
    directory, out, key, batch, pilot = job
    leg_trial.controller(directory)
    if pilot:
        reference(directory.parent / "exp364-pilot", out, key, batch["now"])
    delays, _ = trial.transport_trial.clocks(trial.transport_trial.ages(directory), key[2], "mid")
    tracks, records, comparisons = {}, [], []
    for clock, group in batch.items():
        results, tracks[clock] = replay(out, clock, key, group, delays)
        records.extend(results)
    for base, clock in PAIRS:
        for arm in trial.ARMS[1:]:
            pair = compare(tracks[base][arm], tracks[clock][arm], base, clock, batch[base][arm], batch[clock][arm])
            comparisons.append(dict(condition=key[0], layout=key[1], seed=key[2], **pair))
    return records, comparisons


def audit(directory, out, groups, workers, pilot):
    from robot.mat_replay import write

    jobs = ((directory, out, k, batch, pilot) for k, batch in groups.items())
    motions, pairs = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (records, comparisons) in enumerate(pool.map(check, jobs), 1):
            motions.extend(records)
            pairs.extend(comparisons)
            if i % 64 == 0:
                print(i, "checked,", len(motions), "motions", flush=True)
    write(out / "audit.tsv", motions)
    write(out / "changes.tsv", pairs)
