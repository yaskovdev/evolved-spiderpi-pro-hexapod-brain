"""Exp438 and exp454. Reconstruct the odometer from the queue and logged decisions, not the online integrator."""
import numpy as np

from robot import command_feedback, echo_clock, late_audit, region_report, settle_trial


def clocks(queue, tape, delays):
    start = queue[:, 0].astype(int)
    offsets = tape[:len(start)].copy()
    event = None
    moving = np.flatnonzero(queue[:-1, 3:5].any(axis=1))
    if delays == "hold" and len(moving):
        i = moving[0] + 1
        offsets[i] = 20, 21
        event = start[i]
    applied, reply = (start + d for d in offsets.T)
    fixed = start + np.where(np.arange(len(start)) == 0, 8, 2)
    return dict(applied=applied, reply=reply, issued=start, fixed=fixed), event


def orders(track, estimate):
    queue = track["queue"]
    commands = np.zeros((len(queue) + 1, 3))
    if estimate == "prior":
        commands[2:] = queue[:-1, 2:5]
    elif estimate == "intent":
        commands[1:] = track["decision"][:, 13:16]
    elif estimate != "zero":
        commands[1:] = queue[:, 2:5]
    commands[1 + np.flatnonzero(queue[:, 5])] = 0.
    return commands


def positions(track, when, estimate="copy"):
    steps = np.arange(len(track["action"]))
    commands = orders(track, estimate)
    return late_audit.positions(track, commands[np.searchsorted(when, steps, side="right")])


def unsupported(track):
    """Replay only Joint's pre-confirmation search. Report decision ticks, not inferred contacts."""
    from robot.target_search import Belief

    belief = Belief(True)
    for d in track["decision"][:len(track["views"])]:
        tick = int(d[0])
        sample = track["signal"][tick // echo_clock.EVERY]
        belief.observe(tick, sample[:2], sample[2], bool(d[1]), d[2], d[3])
    return ",".join(map(str, belief.unsupported))


def verify(row, track, *, tape, delays, estimate):
    times, event = clocks(track["queue"], tape, delays)
    effective = times["reply" if estimate in command_feedback.SOURCES else estimate]
    np.testing.assert_array_equal(track["feedback"], np.column_stack((times["reply"], effective)))
    schedule = times["applied"] - times["issued"], event
    requested = late_audit.queue("usual", row, track, seconds=len(tape), schedule=schedule)
    if row["stop"] != "still":
        predicted = positions(track, effective, estimate)
        np.testing.assert_allclose(predicted, track["signal"][:, :2], atol=1e-13, rtol=0.)
        if estimate == "applied":
            late_audit.odometry(track)
    return requested


def travel(row, track, tape, delays, *, copy=False):
    """All estimates follow the same reference walk. Never compare odometry on different trajectories."""
    q, queue = track["q"], track["queue"]
    moving = np.flatnonzero(queue[:, 3:5].any(axis=1))
    estimates = command_feedback.SOURCES if copy else command_feedback.ESTIMATES
    errors = dict.fromkeys(estimates)
    if copy:
        errors["origin"] = dict.fromkeys(estimates)
    if not len(moving):
        return dict(reason="no_translation", samples=0, **errors)
    anchor = int(queue[moving[0], 0])
    end = (len(track["signal"]) - 1) * echo_clock.EVERY
    ticks = np.arange(anchor + echo_clock.HZ, end + 1, echo_clock.HZ)
    touched = np.flatnonzero(track["touch"])
    contact = min(touched[0] if len(touched) else np.inf, int(row["disc_tick"]) if row["disc_tick"] else np.inf)
    ticks = ticks[ticks * region_report.STEPS < contact]
    if not len(ticks):
        return dict(reason="no_sample", samples=0, **errors)

    def rms(pos, start):
        truth = settle_trial.rotate((q[ticks, :2] - q[start, :2]).T, -settle_trial.heading(q[0])).T
        predicted = pos[ticks // echo_clock.EVERY] - pos[start // echo_clock.EVERY]
        return 100 * np.sqrt(np.mean(np.sum((truth - predicted) ** 2, axis=1)))

    times, _ = clocks(queue, tape, delays)
    for name in estimates:
        pos = positions(track, times["reply" if copy else name], name)
        errors[name] = rms(pos, anchor)
        if copy:
            errors["origin"][name] = rms(pos, 0)
    return dict(reason="", samples=len(ticks), **errors)


def prefix(a, b):
    q, r = a["queue"], b["queue"]
    common = min(len(q), len(r))
    changes = np.flatnonzero(np.any(q[:common, 2:] != r[:common, 2:], axis=1))
    i = int(changes[0]) if len(changes) else None
    np.testing.assert_array_equal(q[:i], r[:i])
    request = due = None
    if i is not None:
        np.testing.assert_array_equal(q[i, :2], r[i, :2])
        request, due = map(int, q[i, :2])
        polls = request // echo_clock.EVERY + 1
        if np.array_equal(a["signal"][:polls, :2], b["signal"][:polls, :2]):
            raise ValueError("different request without a different estimated pose")
    x, y = a["action"], b["action"]
    n = min(len(x), len(y))
    changed = np.flatnonzero(np.any(x[:n, :3] != y[:n, :3], axis=1))
    end = int(changed[0]) if len(changed) else n
    different = len(x) != len(y) or end < n
    if different and (due is None or end < due):
        raise ValueError("changed gait before delivery")
    np.testing.assert_array_equal(a["initial"], b["initial"])
    for key, count in (("q", end + 1), ("touch", end * region_report.STEPS), ("belly", end * region_report.STEPS)):
        limit = count if different else None
        np.testing.assert_array_equal(a[key][:limit], b[key][:limit])
    np.testing.assert_array_equal(a["yaw"][:end], b["yaw"][:end])
    count = end // echo_clock.EVERY + 1
    np.testing.assert_array_equal(a["signal"][:count, 2:], b["signal"][:count, 2:])
    for key in ("decision", "detection", "error"):
        count = end // echo_clock.HZ
        columns = slice(11) if key == "decision" else slice(None)
        np.testing.assert_array_equal(a[key][:count, columns], b[key][:count, columns])
    return dict(first_request=request, first_move=end if different else None)
