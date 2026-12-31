"""Exp412. Recover the fork from delivered histories and rescore every executed command."""
import math

import numpy as np

from robot import blank_turn, centre_audit, echo_clock, leg_report, passage_audit, persistence_report
from robot import post_visibility, region_report, return_body, sector_audit, sector_blocks
from robot import settle_trial, staged_audit, weak_audit
from spider import mat_slam, sonar_route, step_guard


def fork(trace):
    decisions, signals = trace["decision"], trace["signal"]
    moves = np.flatnonzero(trace["views"][:, 1:3].any(axis=1))
    if not len(moves):
        return None
    ticks = decisions[:, 0].astype(int)
    yaw = signals[ticks // echo_clock.EVERY, 2]
    blank = np.cumsum(decisions[:, 1]) == 0
    possible = np.flatnonzero(blank & (np.arange(len(ticks)) >= moves[0]) & (abs(yaw - yaw[0]) >= math.tau))
    if not len(possible):
        return None
    i = possible[0]
    tick = ticks[i]
    if np.isfinite(decisions[i, 11]) or decisions[i, -2] > 0.:
        return None
    return (int(tick), signals[:tick // echo_clock.EVERY + 1, :4].copy(),
            decisions[:i + 1, 4:11].copy(), trace["action"][tick - 1, :3].copy())


def options(prefix):
    if prefix is None:
        return {}, {}, {}
    _, samples, walls, previous = prefix
    camera = blank_turn.views(samples, walls)
    gaps, arcs = blank_turn.allowed(samples, camera, previous)
    if not gaps:
        return {}, {}, {}
    counts = blank_turn.gains(samples, camera, arcs, gaps)
    sides = dict(pause=0, space=max(gaps, key=gaps.get), reveal=blank_turn.choose(gaps, counts))
    return gaps, counts, sides


def search(row, trace, tick, side):
    actions, signals = trace["action"], trace["signal"]
    decisions, views = trace["decision"], trace["views"]
    found = np.flatnonzero(np.isfinite(decisions[:, 11]))
    mark = int(decisions[found[0], 0]) if len(found) else None
    if mark:
        prior = decisions[:found[0]]
        recent = prior[:, 0] >= mark - mat_slam.EXPIRE * return_body.HZ
        if not decisions[found[0], 1] or not prior[recent, 1].any():
            raise ValueError("mark without two recent usable reports")
    moves = np.flatnonzero(views[:, 1:3].any(axis=1))
    first = int(decisions[moves[0], 0]) if len(moves) else None
    if (str(mark or "") != row["mark_tick"] or str(first or "") != row["trigger_tick"]
            or int(row["confirmed"]) != bool(mark)):
        raise ValueError("wrong trigger or confirmation")
    end = None if mark is None else mark * region_report.STEPS
    if trace["touch"][:end].any() != int(row["touched_before"]):
        raise ValueError("wrong search contacts")
    active = decisions[~np.isfinite(decisions[:, 11]) & (decisions[:, -2] <= 0.)]
    override = 0
    for d, v in zip(active, views, strict=True):
        k = int(d[0])
        if k >= len(actions):
            break
        expected = v[:3]
        if first is not None and k >= first:
            expected = [0. if d[1] else sonar_route.turn(v[4]), 0., 0.]
        if side is not None and 0 <= k - tick < 2 * return_body.HZ and not d[1]:
            safe = True
            if k > tick and side:
                samples = signals[:k // echo_clock.EVERY + 1, :4]
                arcs = sonar_route.arcs(samples, *samples[-1, :3])
                safe = step_guard.clearance(arcs, actions[k - 1, :3], 0., 0., .5 * side) > -np.inf
            if safe:
                expected = [0., 0., .5 * side]
                override += min(return_body.HZ, len(actions) - k)
        if np.any(actions[k:k + return_body.HZ, :3] != expected):
            raise ValueError(f"unexpected pre-mark command: {row['arm']} at {k}")
    if override:
        q = trace["q"]
        delta = settle_trial.rotate(q[tick + override, :2] - q[tick, :2], -settle_trial.heading(q[tick]))
        lateral = 100 * delta[1]
        contact = trace["touch"][tick * region_report.STEPS:(tick + override) * region_report.STEPS].any()
    else:
        lateral, contact = None, False
    return dict(override=override, lateral_cm=lateral, during=int(contact))


def compare_search(rows, tracks, arm, tick):
    staged_audit.route(rows[arm], tracks[arm])
    if arm == "spinhold":
        return None
    changed = staged_audit.divergence(tracks["spinhold"], tracks[arm])
    if changed != tick:
        raise ValueError("did not branch at the blank turn")
    return changed


def audit(directory, out, room, rows, tracks, delays, tick, sides, *, compare=compare_search):
    _, layout, seed = region_report.key(next(iter(rows.values())))
    stream = layout.split("-")[-1]
    seconds = post_visibility.gate.SECONDS
    frames = sector_blocks.sequences(directory, seed, seconds)
    yield from audit_traces(out, rows, tracks, delays, tick, sides, compare=compare, draw=post_visibility.ROOMS[room],
                            seconds=seconds, sectors=lambda x: sector_audit.expected(x, stream, frames))


def audit_traces(out, rows, tracks, delays, tick, sides, *, compare, draw, seconds, sectors):
    loads = []
    leg_report.audit(list(rows.values()), out, contacts=loads)
    condition, layout, seed = region_report.key(next(iter(rows.values())))
    start, posts, _, _ = draw(seed, layout)
    for load in loads:
        arm = load["arm"]
        row, trace = rows[arm], tracks[arm]
        when = tick[arm] if isinstance(tick, dict) else tick
        changed = compare(rows, tracks, arm, when)
        passage_audit.readings(row, trace, delays=delays, draw=draw, seconds=seconds, sectors=sectors)
        errors = centre_audit.reconstruct(row, trace, model="nearby")
        np.testing.assert_allclose(errors, trace["error"], rtol=0., atol=1e-12)
        stats = persistence_report.detections("view", seed, trace["detection"], trace["decision"], errors=errors)
        readings = weak_audit.sources(row, trace, start, posts, condition.split("-")[-1])
        movement = search(row, trace, when, sides.get(arm))
        yield dict(**load, change_tick=changed, **movement, **stats, **readings)
