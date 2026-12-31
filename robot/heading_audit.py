"""Exp380. Replay the delivered stream, derive waypoint bearings from geometry and score the physical traces."""
import math
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

import numpy as np

from robot import early_trial, leg_trial, mirror_trial, rank_trial, transport_trial, weak_audit


def steering(arm, scan, goal, yaw, previous, echo, checked, turning):
    """Independently aim at a point, not at the normalised controls."""
    from robot import return_walk
    from spider import sonar_route

    leg = scan.leg[0]
    axis = scan.axis[0] - yaw
    command, _ = sonar_route.follow(goal, axis, scan.distance[0], scan.offset[0], leg, return_walk.SPEEDS,
                                    second_fraction=.5)
    result = np.array(command)
    rotate = False
    if leg < 2 and math.hypot(*goal) > .35:
        offset = complex(-(.75 if leg == 0 else .25) * scan.distance[0], scan.offset[0] / (leg + 1))
        point = complex(*goal) + offset * complex(math.cos(axis), math.sin(axis))
        error = math.atan2(point.imag, point.real)
        if arm in ("shim", "align"):
            if leg not in checked:
                checked.add(leg)
                turning = abs(error) > .785
            else:
                turning = turning and abs(error) > .3925
        rotate = turning
        if rotate or arm in ("path", "align"):
            result[0] = sonar_route.turn(error)
        if rotate:
            result[1:] = 0.
    sonar_route.brake(result, previous, echo)
    return result, turning, rotate


def replay(make, row, trace):
    from robot import echo_clock, return_body, return_walk, staged_trial
    from spider import belief_rest, belief_return, belief_step, forage2d

    signals, actions = trace["signal"], trace["action"]
    hz, every = return_body.HZ, echo_clock.EVERY
    n = len(actions)
    scan = staged_trial.policy("spinhold", return_walk.SPEEDS)
    teacher = make(1)
    battery = np.array([.60])
    checked, turning = set(), False
    rotated = np.zeros(n, bool)
    departure = handoff = final = None
    expected_stop = None
    for t, d in enumerate(trace["decision"]):
        tick = int(d[0])
        if tick > n or expected_stop is not None:
            raise ValueError("decision after stop")
        i = tick // every
        sample = signals[i, :4]
        if scan.records and scan.records[-1]["scan"][0]:
            scan.buffer.extend(signals[i - hz // every + 1:i + 1, :4])
        battery -= forage2d.drain(actions[tick - 1, :3]) / belief_return.LIFE
        pose = SimpleNamespace(pos=sample[None, :2], yaw=sample[2:3])
        senses = sample[3:4], d[None, 4:11], d[1:2].astype(bool), d[2:3], d[3:4]
        o = belief_return.observation(t, pose, battery, np.zeros(1, bool), senses)
        previous = teacher.previous.copy()
        proposed = teacher(o)
        action, reason = scan.decide(o, teacher, previous, proposed)
        target = belief_step.confirmed(teacher.memory)[0][0]
        np.testing.assert_array_equal(d[11:17], np.r_[target, proposed[0, :4]])
        if reason[0] == belief_step.AVOID:
            if departure is None:
                departure = tick
            if scan.leg[0] and handoff is None:
                handoff = tick
            if scan.leg[0] == 2 and final is None:
                final = tick
            goal = scan.destination(0, target, sample[2])
            action[0], turning, rotate = steering(row["arm"], scan, goal, sample[2], previous[0],
                                                  sample[3], checked, turning)
            rotated[tick:tick + hz] = rotate
        rest = proposed[0, 3] > 0. or belief_rest.options(teacher.memory, previous, action, o["alive"],
                                                         return_walk.SPEEDS)["choice"][0]
        if rest != d[-1]:
            raise ValueError("changed landing decision")
        if rest:
            expected_stop = "rest"
        elif tick == early_trial.SECONDS * hz:
            expected_stop = "timeout"
        elif action[0, 1] > 0. and sample[3] < .25:
            expected_stop = "near"
        if expected_stop:
            if tick != n:
                raise ValueError("executed a command after a stop")
            break
        sent = actions[tick:tick + hz, :3]
        if not len(sent) or not np.allclose(sent, action, rtol=0., atol=1e-12):
            raise ValueError(f"wrong steering or brake: {row['seed']} {row['arm']} {tick}")
        # Feed the exact recorded floating-point values back to the filter.
        belief_return.sent(teacher, o, previous, sent[:1])
    polls = np.arange(every, n + 1, every)
    before = polls[polls // every < len(signals)]
    alarms = before[(actions[before - 1, 1] > 0.) & (signals[before // every, 3] < .25)]
    if len(alarms):
        if alarms[0] != n or trace["decision"][-1, 0] >= n:
            raise ValueError("missed poll stop")
        expected_stop = "near"
    if expected_stop != row["stop"] or not departure or row["handoff"] != ("" if handoff is None else str(handoff)):
        raise ValueError(f"wrong stop or switch: {row['seed']} {row['arm']}")
    if float(row["bend"]) != scan.offset[0] or int(row["goal"]) != scan.goal:
        raise ValueError("changed plan")
    return departure, final, rotated


def post_window(delivered_post, ticks, departure, end, first):
    from robot import region_report

    active = delivered_post & (ticks >= departure) & (ticks < end)
    if first is not None:
        active &= ticks * region_report.STEPS < first
    return ticks[active]


def events(row, track, start, posts, departure, final, rotated, change):
    from robot import echo_clock, region_report, return_body
    from spider import world2d

    signal, actions = track["signal"], track["action"]
    ticks = np.arange(len(signal)) * echo_clock.EVERY
    mode = row["condition"].split("-")[-1]
    raw, post, _ = weak_audit.forecast(track["q"][ticks], start, posts, mode)
    np.testing.assert_allclose(raw, signal[:, 4], rtol=0., atol=1e-10)
    touches = np.flatnonzero(track["touch"])
    first = touches[0] if len(touches) else None
    phase = ""
    if first is not None:
        k = first // region_report.STEPS
        if k >= len(actions):
            phase = "lower"
        elif departure is None or k < departure:
            phase = "before"
        elif rotated[k]:
            phase = "turn"
        elif final is not None and k >= final:
            phase = "final"
        else:
            phase = "walk"
    valid = post & (signal[:, 3] < world2d.SONAR_MAX)
    when = post_window(valid, ticks, departure, len(actions), first) if departure is not None else []
    decisions = track["decision"]
    unseen = departure is not None and not decisions[decisions[:, 0] > departure, 1].any()
    turns = ",".join(map(str, np.flatnonzero(rotated[::return_body.HZ])))
    return dict(departure=departure, final=final, change=change, phase=phase, turns=turns,
                rotate_s=rotated.sum() / return_body.HZ, post=len(when), first_post=when[0] if len(when) else None,
                unseen=int(unseen))


def check(job):
    directory, out, key, group = job
    make = leg_trial.controller(directory)
    from robot import centre_audit, closer_audit, leg_report, passage_audit, post_pair_report
    from robot import region_report, speed_loop_trial, staged_audit

    condition, layout, seed = key
    start, posts, _, _ = rank_trial.draw(seed, layout)
    name = mirror_trial.filename(key)
    with np.load(directory.parent / "exp360/train" / name) as z:
        ref = speed_loop_trial.trace(z, "spinhold")
    base = group["spinhold"]
    history = post_pair_report.history(ref) if base["bend"] else None
    departure = int(history[1][-1, 0]) if history else None
    summary = leg_report.belly_contacts(base, ref["belly"], len(ref["action"]) * region_report.STEPS)
    final = departure
    if float(base["bend"] or 0.):
        tick, final, _ = replay(make, base, ref)
        if departure != tick:
            raise ValueError("wrong reference departure")
    details = events(base, ref, start, posts, departure, final, np.zeros(len(ref["action"]), bool), None)
    records = [dict(**summary, **details)]
    if len(group) == 1:
        return records
    seconds = early_trial.SECONDS
    delays, _ = transport_trial.clocks(transport_trial.ages(directory), seed, "mid", seconds=seconds)
    with np.load(out / name) as z:
        data = {k: z[k] for k in z.files if not k.endswith("_height_mm")}
    loads = []
    leg_report.audit([r for a, r in group.items() if a != "spinhold"], out, contacts=loads)
    for load in loads:
        a = load["arm"]
        row = group[a]
        track = dict(speed_loop_trial.trace(data, a), detection=data[a + "_detection"])
        if not post_pair_report.same_inputs(history, post_pair_report.history(track)):
            raise ValueError("different scan")
        change = closer_audit.branch(ref, track, departure)
        passage_audit.readings(row, track, delays=delays, draw=rank_trial.draw, seconds=seconds)
        errors = centre_audit.reconstruct(row, track, model="nearby")
        np.testing.assert_allclose(errors, data[a + "_error"], rtol=0., atol=1e-12)
        staged_audit.motion(row, data, track, errors=errors, parent="spinhold")
        tick, final, rotated = replay(make, row, track)
        if departure != tick:
            raise ValueError("different departure")
        records.append(dict(**load, **events(row, track, start, posts, tick, final, rotated, change)))
    return records


def audit(directory, out, groups, workers):
    from robot.mat_replay import write

    jobs = ((directory, out, key, group) for key, group in groups.items())
    records = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, batch in enumerate(pool.map(check, jobs), 1):
            records.extend(batch)
            if i % 128 == 0 or i == len(groups):
                print(i, "starts checked,", len(records), "motions", flush=True)
    write(out / "audit.tsv", records)
