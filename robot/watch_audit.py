"""Exp368. Recompute the two exits independently and compare every common motion before lowering."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from types import SimpleNamespace

import numpy as np

from robot import delivery_audit, late_audit, leg_trial, mirror_trial, staged_trial, transport_trial
from robot import watch_trial as trial


def groups(out, pilot):
    from robot import leg_report, speed_loop_report

    index = speed_loop_report.indexed(out / "returns.tsv")
    batches = {}
    for seed in trial.PILOT if pilot else trial.SEEDS:
        batch = batches[seed] = {}
        for clock, watch in product(trial.CLOCKS, trial.WATCHES):
            key = f"view-{clock}-ordinary", watch, seed
            rows = batch[clock, watch] = {a: index.pop((*key, a)) for a in trial.ARMS}
            for a, r in rows.items():
                if r["stop"] not in (*leg_report.STOPS, "edge") or (a == "still") != (r["stop"] == "still"):
                    raise ValueError("invalid termination")
    if index:
        raise ValueError("unexpected motions")
    return batches


def boundary(q, stop, disc, scale, initial, watch, delay=0):
    from robot import apartment, echo_room

    # Work directly in the overhead image, independently of Apartment.outside.
    pixels = (q[1:, :2] + disc - initial) / [scale, -scale]

    def first(box):
        inside = ((pixels > box.min(axis=0)) & (pixels < box.max(axis=0))).all(axis=1)
        outside = np.flatnonzero(~inside)
        return outside[0] + 1 if len(outside) else np.inf

    survey = first(echo_room.PATCH)
    crossing = first(apartment.PILOT) if watch in ("pilot", "short") else np.inf
    end = min(survey, crossing + delay)
    if end < len(pixels) or (stop == "edge") != (end == len(pixels) and stop != "fall"):
        raise ValueError("wrong boundary stop")
    return crossing, survey


def echoes(room):
    import mujoco

    spec = mujoco.MjSpec()
    room.furniture.add(spec.worldbody)
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def views(room, track, ages, first, furniture, tape=None):
    from scipy.spatial.transform import Rotation

    from robot import echo_clock, passage_audit, return_body, settle_trial, view_persistence
    from spider import forage2d, landing, world2d

    d, s = track["decision"], track["signal"]
    start = int(first is not None)
    if start:
        np.testing.assert_array_equal(d[0, 1:11], [first["seen"][0], first["bearing"][0], first["distance"][0],
                                                   *first["walls"][0]])
        np.testing.assert_array_equal(s[0, :4], [*first["pos"][0], first["heading"][0], first["reading"][0]])
    wall_noise, usable, noise = passage_audit.clocks(room.seed, len(ages) - start)
    np.testing.assert_array_equal(s[start:, 5], usable[start:len(s)])
    raw = s[start:, 4]
    if len(raw):
        q = track["q"][np.arange(start, len(s)) * echo_clock.EVERY]
        rotations = Rotation.from_quat(q[:, [4, 5, 6, 3]])
        origins = q[:, :3] + rotations.apply([.115, 0., .01])
        axes = rotations.apply([1., 0., 0.])
        expected = [return_body.ray_echo(*furniture, p, a) for p, a in zip(origins, axes, strict=True)]
        np.testing.assert_allclose(raw, expected, rtol=0., atol=1e-10)
    valid = usable[start:len(s)] & (raw < world2d.SONAR_MAX)
    echo = np.clip(raw + noise[start:len(s)], .02, world2d.SONAR_MAX)
    np.testing.assert_array_equal(s[start:, 3], np.where(valid, echo, world2d.SONAR_MAX))
    n = len(d) - start
    if not n:
        return
    ticks = np.arange(1, n + 1) * echo_clock.HZ - ages[start:len(d)]
    q = track["q"][ticks]
    centres = np.repeat(room.centres, n, axis=0)
    mat = centres[:, -1] = room.initial_disc + q[:, 25:27]
    body = SimpleNamespace(pos=q[:, :2].copy(), heading=np.radians([settle_trial.heading(p) for p in q]),
                           half=np.repeat(room.half, n), centres=centres, radii=np.repeat(room.radii, n, axis=0))
    visible = forage2d.camera(body, mat[:, None], np.zeros((n, 1, 2)), np.zeros((n, 1), bool),
                              view_persistence.Visible)
    np.testing.assert_allclose(track["detection"][:, :3], np.column_stack(visible[:3]), rtol=0., atol=1e-12)
    body.radii[room.hidden[start:len(d), 0], :-1] = 0.
    body.radii[room.ghost[start:len(d), 0], -1] = landing.DISC
    walls = forage2d.wall_ranges(body, passage_audit.Sectors(wall_noise), True, room.camera, sector=9)
    if tape is not None:
        walls = np.where(walls < tape[:n], walls, tape[:n])
    np.testing.assert_allclose(d[start:, 4:11], walls, rtol=0., atol=1e-12)


def replay(out, key, clock, rows, inputs, ages, logged, *, delay=0, room_type=None, tape=None, old_echo=False,
           check_route=None, limit=trial.SECONDS + 1, check_motion=None, check_clock=None, step=False,
           check_boundary=boundary):
    from robot import apartment, centre_audit, echo_clock, leg_report, speed_loop_trial, staged_audit
    from spider import forage2d

    start, disc, scale, first, raw = inputs
    room = (room_type or apartment.Apartment)(start, disc, scale, key[2], key[1], "ordinary")
    furniture = echoes(room)
    point = complex(*room.initial_disc) * np.exp(-1j * room.initial[0]) - forage2d.CAMERA_X
    initial = None
    if first is not None and forage2d.in_mat_sight(np.angle(point), abs(point)):
        initial = (np.angle(point), abs(point), raw)
    with np.load(out / mirror_trial.filename(key)) as z:
        data = {k: z[k] for k in z.files}
    contacts, records, tracks = [], [], {}
    leg_report.audit(list(rows.values()), out, contacts=contacts)
    for contact in contacts:
        a = contact["arm"]
        row = rows[a]
        if (row["walk"] != start["walk"] or float(row["heading"]) != room.initial[0]
                or int(row["hidden"]) != room.hidden[0, 0] or int(row["ghost"]) != room.ghost[0, 0]):
            raise ValueError("wrong survey start")
        track = tracks[a] = speed_loop_trial.trace(data, a)
        track.update({k: data[f"{a}_{k}"] for k in ("queue", "yaw", "detection", "error", "probe", "views", "delivered")
                      if f"{a}_{k}" in data})
        n, stop = len(track["action"]), row["stop"]
        np.testing.assert_array_equal(track["initial"], room.initial_disc)
        check_boundary(track["q"][:n + 1], stop, disc, scale, track["initial"], key[1], delay)
        if check_clock:
            track["feedback"] = data[f"{a}_feedback"]
            requested = check_clock(row, track)
        else:
            requested = late_audit.queue(trial.CLOCKS[clock], row, track, first_view=first is not None, seconds=limit)
        if a == "still":
            if any(track[k].any() for k in ("touch", "belly", "action", "decision", "signal")):
                raise ValueError("nonzero standing control")
        else:
            count = n // echo_clock.EVERY + 1 - int(stop in ("edge", "fall") and n % echo_clock.EVERY == 0)
            if len(track["signal"]) != count:
                raise ValueError("wrong count of sonar polls")
            if not check_clock:
                late_audit.odometry(track)
            views(room, track, ages, first, furniture, tape)
            if logged is not None and a == "stock" and start["walk"].startswith("a"):
                np.testing.assert_array_equal(np.round(track["queue"][0, 2:5], 3), logged["decided"][:3])
        errors = centre_audit.reconstruct(row, track, model="nearby")
        np.testing.assert_allclose(data[a + "_error"], errors, atol=1e-12, rtol=0.)
        delivered = data[a + "_delivered"] if clock == "current" and a in trial.ARMS[3:] else None
        client = dict(track, action=requested)
        if old_echo and a != "still":
            polls = track["signal"]
            indices = track["decision"][:, 0].astype(int) // echo_clock.EVERY
            if first is not None or clock != "current" or np.any(indices < 1):
                raise ValueError("need a previous poll at each client snapshot")
            np.testing.assert_array_equal(data[a + "_received"], polls[indices - 1, 3])
            client["signal"] = polls.copy()
            rate = echo_clock.HZ // echo_clock.EVERY
            times = np.arange(rate, len(polls), rate)
            client["signal"][times, 3] = polls[times - 1, 3]
        chooser = delivery_audit.chooser(client, delivered)
        if a in staged_trial.SEARCH:
            if step:
                data[a + "_executed"] = track["action"]
            data[a + "_action"] = requested
            before = track["action"][:int(row["mark_tick"]) if row["mark_tick"] else None, 1:3]
            if before.any() and not (step and a == "spinhold" and check_motion and not before[:, 0].any()):
                raise ValueError("actual translation before confirmation")
        motion = check_motion or staged_audit.motion
        motion(row, data, chooser, errors=errors, initial=initial, check_route=check_route or delivery_audit.route)
        records.append(dict(**contact, walk=start["walk"], stop=stop, ticks=n, reports=len(track["signal"]),
                            decisions=len(track["decision"]), routes=int(bool(row["bend"])),
                            pending=row["pending"], touch=row["touch"], hit=row["hit"], clean=row["clean"]))
    return tracks, records


def compare(full, short, complete):
    """A tightened boundary can change the next poll, not the gait tick that reached it."""
    from robot.region_report import STEPS

    n = len(short["action"])
    if len(full["action"]) < n or (complete and len(full["action"]) != n):
        raise ValueError("unexpected earlier finish")
    for k in short:
        end = None if complete else len(short[k])
        # The last decision records acceptance retrospectively. An exit wins even at the delivery tick.
        if k == "decision" and not complete and len(short.get("queue", ())):
            last = short["queue"][-1]
            if last[5] and last[1] >= n and full[k][end - 1, -1] and not short[k][-1, -1]:
                if len(full["action"]) != last[1]:
                    raise ValueError("rest not delivered at the expected tick")
                np.testing.assert_array_equal(full[k][end - 1, :-1], short[k][-1, :-1], err_msg=k)
                end -= 1
        if not complete and k in ("touch", "belly"):
            end = n * STEPS
        if not complete and k == "q":
            end = n + 1
        np.testing.assert_array_equal(full[k][:end], short[k][:end], err_msg=k)


def check(job):
    directory, out, seed, batch = job
    leg_trial.controller(directory)
    from robot import echo_clock, paired_report

    inputs = trial.inputs(directory, seed)
    _, log = paired_report.decisions(directory / inputs[0]["walk"])
    ages, _ = transport_trial.clocks(transport_trial.ages(directory), seed, "mid", seconds=trial.SECONDS + 1)
    tracks, records = {}, []
    for clock, watch in product(trial.CLOCKS, trial.WATCHES):
        key = f"view-{clock}-ordinary", watch, seed
        delay = ages if clock == "current" else np.zeros_like(ages)
        group, events = replay(out, key, clock, batch[clock, watch], inputs, delay, log[0])
        records.extend(events)
        tracks[clock, watch] = group
        if watch == "pilot":
            for a, short in group.items():
                row = batch[clock, watch][a]
                complete = row["stop"] != "edge"
                if complete and row["stop"] != batch[clock, "patch"][a]["stop"]:
                    raise ValueError("changed reason for stopping before exit")
                compare(tracks[clock, "patch"][a], short, complete)
    path = directory.parent / "exp344" / f"view-nearby-ordinary-patch-{seed}.npz"
    with np.load(path) as old:
        for a, short in tracks["earlier", "patch"].items():
            previous = {k: old[f"{a}_{k}"] for k in short if k not in ("queue", "yaw")}
            n = len(previous["action"])
            if len(short["action"]) != min(n, trial.SECONDS * echo_clock.HZ):
                raise ValueError("wrong cut on the earlier approach")
            compare(previous, {k: short[k] for k in previous}, n <= trial.SECONDS * echo_clock.HZ)
    return records


def audit(directory, out, batches, workers):
    from robot.mat_replay import write

    jobs = [(directory, out, seed, batch) for seed, batch in batches.items()]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        records = [r for rows in pool.map(check, jobs) for r in rows]
    write(out / "audit.tsv", records)
