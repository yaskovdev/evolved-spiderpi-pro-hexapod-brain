"""Exp387. Reconstruct the stance clock from the original sweep, replay motors and verify inputs."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import math

import numpy as np

from robot import flank_audit, leg_trial, mirror_trial, stance_trial as trial, transport_trial, weak_audit


def prefix(row, ref, track):
    from robot import echo_clock, region_report, return_body

    n = len(ref["action"])
    if row["bend"]:
        n = np.flatnonzero(ref["action"][:, 3])[-1] + 1
    changed = bool(row["bend"]) and n < len(ref["action"])
    if row["change"] != (str(n) if changed else ""):
        raise ValueError("wrong first stance command")
    ends = dict(action=n + 1, q=n + 1, touch=n * region_report.STEPS, belly=n * region_report.STEPS,
                signal=n // echo_clock.EVERY + 1, decision=n // return_body.HZ, detection=n // return_body.HZ,
                error=n // return_body.HZ, probe=n + 1)
    for k, a in ref.items():
        end = ends.get(k) if changed else None
        np.testing.assert_array_equal(a[:end], track[k][:end], err_msg=k)
    return n


def motors(key, directory, row, trace, begin, *, insets=trial.INSETS):
    """Drive the ordinary body, with a pose schedule derived without using the new body's scan state."""
    from robot import echo_clock, return_body, stance_body, weak_post
    from robot.sim_robot import B, K

    pulses = []
    joint = bus = 0

    def target(raw):
        nonlocal joint, bus
        lo, hi = body.bounds.T
        joint += np.count_nonzero((raw < lo) | (raw > hi))
        values = np.rint(np.minimum(np.maximum(raw, lo), hi) * K + B)
        bus += np.count_nonzero((values < 0) | (values > 1000))
        sent = values.clip(0, 1000)
        pulses.append(sent)
        return sent

    body = weak_post.Body(trial.prior.scene(key, directory=directory), trial.prior.SECONDS)
    body.motor_target = target
    wide = body.stand.copy()
    inset = insets[row["arm"]]
    narrow = stance_body.neutral(inset) if inset else wide
    bias = math.radians(.02 * np.random.default_rng([key[2], 79]).normal(size=2)[1])
    yaw = [0.]
    for k, action in enumerate(trace["action"]):
        if not k % echo_clock.EVERY:
            body.echo()
        if k >= begin:
            body.stand = wide + (narrow - wide) * min((k - begin + 1) / 20, 1.)
        yaw.append(yaw[-1] + (body.walk(action[:3]) + bias / return_body.HZ))
    if (len(trace["signal"]) - 1) * echo_clock.EVERY == len(trace["action"]):
        body.echo()
    body.settle()
    np.testing.assert_array_equal(yaw[::echo_clock.EVERY][:len(trace["signal"])], trace["signal"][:, 2])
    np.testing.assert_array_equal(np.array(pulses).reshape(-1, 18), trace["targets"])
    np.testing.assert_array_equal(body.frames, trace["q"])
    np.testing.assert_array_equal(body.touch[:body.tick], trace["touch"])
    np.testing.assert_array_equal(body.belly[:body.tick], trace["belly"])
    if (joint, bus, body.obstacle) != (int(row["joint_clips"]), int(row["pulse_clips"]), row["obstacle"]):
        raise ValueError("wrong clipping or first obstacle")
    if body.first_mat != (int(row["disc_tick"]) if row["disc_tick"] else None):
        raise ValueError("wrong first mat contact")
    first = np.flatnonzero(trace["touch"])
    if len(first):
        geom = trace["touch"][first[0]] - 1
        part = body.m.geom(geom).name or body.m.body(body.m.geom_bodyid[geom]).name
        if part != row["part"]:
            raise ValueError("wrong first contact part")
    if body.tick != (len(trace["action"]) + return_body.SETTLE * return_body.HZ) * body.steps:
        raise ValueError("wrong lowering clock")


def check(job, *, insets=trial.INSETS, verify=None):
    directory, out, old, key, rows, donor = job
    leg_trial.controller(directory)
    from robot import centre_audit, delivery_audit, leg_report, passage_audit, sector_audit
    from robot import speed_loop_trial, staged_audit

    condition, layout, seed = key
    start, posts, _, _ = trial.prior.draw(seed, layout)
    delays, _ = transport_trial.clocks(transport_trial.ages(directory), seed, "mid", seconds=trial.prior.SECONDS)
    name = mirror_trial.filename(key)
    with np.load(out / name) as z:
        data = dict(z)
    fields = (*speed_loop_trial.FIELDS, "views", "detection", "error", "probe")
    with np.load(old / name) as z:
        ref = {k: z["spinhold_" + k] for k in fields}
    loads, records = [], []
    leg_report.audit(list(rows.values()), out, contacts=loads)
    for load in loads:
        arm = load["arm"]
        row = rows[arm]
        trace = {k: data[f"{arm}_{k}"] for k in (*fields, "targets")}
        begin = prefix(row, ref, trace)
        passage_audit.readings(row, trace, delays=delays, draw=trial.prior.draw, seconds=trial.prior.SECONDS,
                               sectors=lambda x: sector_audit.expected(x, layout.split("-")[1], {"block": donor}))
        errors = centre_audit.reconstruct(row, trace, model="nearby")
        np.testing.assert_allclose(errors, trace["error"], rtol=0., atol=1e-12)
        delivery_audit.local_stop(row, trace, trial.prior.SECONDS)
        echoes = weak_audit.sources(row, trace, start, posts, condition.split("-")[-1])
        stats = staged_audit.motion(row, data, trace, errors=errors, parent="spinhold", check_route=delivery_audit.route)
        extra = {} if verify is None else verify(directory, key, row, trace, begin, ref)
        motors(key, directory, row, trace, begin, insets=insets)
        records.append(dict(**load, **stats, **echoes, prefix=begin, ticks=len(trace["targets"]), **extra))
    return records


def audit(directory, out, pilot, workers, *, insets=trial.INSETS, verify=None):
    from robot.mat_replay import write

    old = trial.reference(directory, pilot)
    _, groups = trial.index(directory, out, pilot, arms=insets)
    plans = flank_audit.donors(directory, old, pilot)
    jobs = ((directory, out, old, key, rows, plans[key[2]]) for key, rows in groups.items())
    records = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for batch in pool.map(partial(check, insets=insets, verify=verify), jobs):
            records.extend(batch)
            if len(records) % 128 == 0:
                print(len(records), "motions replayed", flush=True)
    write(out / "audit.tsv", records)
    print(len(records), "motors, observations, contacts and loads checked", flush=True)
