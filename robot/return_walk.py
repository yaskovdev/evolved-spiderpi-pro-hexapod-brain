"""Exp308. The pilot decision clock, gyro and body are separate from the scorer."""
import math
from types import SimpleNamespace

import numpy as np

from robot import echo_clock, paired_report, return_scan, settle_trial
from robot.floor_replay import live_brain
from robot.return_body import Body, HZ, LIMIT, Room
from spider import belief_rest, belief_return, belief_step, forage2d, landing, world2d

SPEEDS = live_brain.FORWARD, live_brain.BACK, live_brain.SIDE
LOOKERS = ("centre", "sweep", "decline", "short", "region")


def replay(folder, start, seed):
    """Compare the same three seconds in the robot's axes at the first fix, not cumulative endpoints."""
    log, decisions = paired_report.decisions(folder)
    tr, _, _ = paired_report.track(folder)
    tr = tr[tr[:, 1] == 1]
    t = tr[:, 0] - log["began"] - np.median([r["wall"] - r["robot_clock"] for r in decisions])
    a, b = [int(np.argmin(abs(t - stamp))) for stamp in (1., 4.)]
    row = dict(walk=folder.name, first=t[a], last=t[b], observed_cm=None, predicted_cm=None, error_cm=None,
               observed_deg=None, predicted_deg=None, error_deg=None, gyro_deg=None)
    if abs(t[a] - 1.) > .2 or abs(t[b] - 4.) > .2:
        return row
    body = Body(Room(start, seed, "clear", "ordinary"))
    first, last = round(t[a] * HZ), round(t[b] * HZ)
    if last > len(log["log"]):
        raise ValueError("comparison extends beyond the recorded commands")
    for tick in log["log"][:last]:
        body.walk(tick[5])
    samples = [tick[3] for tick in log["log"][first:last]]
    if all(s is not None for s in samples):
        row["gyro_deg"] = sum(s[5] - log["gyro_bias"][2] for s in samples) / (HZ * echo_clock.SCALE)
    p = settle_trial.predict(tr[a, 2:], body.frames[first], body.frames[last])
    error = math.remainder(p[2] - tr[b, 4], 360.)
    row.update(observed_cm=100 * np.linalg.norm(tr[b, 2:4] - tr[a, 2:4]),
               predicted_cm=100 * np.linalg.norm(p[:2] - tr[a, 2:4]),
               error_cm=100 * np.linalg.norm(p[:2] - tr[b, 2:4]),
               observed_deg=math.remainder(tr[b, 4] - tr[a, 4], 360.),
               predicted_deg=math.remainder(p[2] - tr[a, 4], 360.), error_deg=abs(error))
    return row


def drive(make, room, body, arm, *, first=None, check=None, correction=None, scan=None, extra_rest=None, regulate=None,
          transport=None, observe=None, dispatch=None, search_limit=None):
    if dispatch is not None and (regulate is not None or correction is not None):
        raise ValueError("delayed dispatch requires unmodified demands")
    teacher = make(1)
    route = "region" if check is not None or correction is not None else arm
    if scan is None and route in LOOKERS:
        scan = return_scan.Scan(route, SPEEDS)
    policy = scan or belief_step.Policy(1, arm)
    pose = live_brain.Pose()
    yaw = pose.heading = 0. if first is None else first["heading"][0]
    bias = math.radians(.02 * np.random.default_rng([room.seed, 79]).normal(size=2)[1])
    battery = np.array([.60]) if first is None else first["battery"].copy()
    demand = command = np.zeros(3)
    usable, noise = return_scan.clock(room.seed, body.seconds)
    base = body.m.body("body").id
    outside = getattr(room, "outside", None)
    old_echo = getattr(room, "old_echo", False)
    received = []
    scanning = False
    confirmed = False
    search_tick = None if search_limit is None else search_limit * HZ
    signals, actions, decisions, demands = [], [], [], []
    for k in range(HZ * body.seconds + 1):
        if k % echo_clock.EVERY == 0:
            i = k // echo_clock.EVERY
            if dispatch is not None:
                dispatch.integrate(k, pose, yaw, command)
            elif k:
                pose.walked(command, pose.heading, yaw, 1. / return_scan.RATE)
            if first is not None and not k:
                echo = raw = first["reading"][0]
                usable[i] = echo < world2d.SONAR_MAX
            else:
                raw = body.echo() if first is None else room.sound(body, k)
                echo = world2d.SONAR_MAX
                if usable[i] and raw < echo:
                    echo = np.clip(raw + noise[i], .02, echo)
            sample = (*pose.pos, yaw, echo)
            signals.append((*sample, raw, usable[i]))
            # The client can receive an older reading. The local stop always uses the latest poll.
            reading = signals[-2][3] if old_echo and k and k % HZ == 0 else echo
            if observe is not None:
                observe(sample)
            if check is not None:
                check.observe(sample)
            if scanning:
                scan.buffer.append((*pose.pos, yaw, reading))
            if (demand if dispatch is None else command)[1] > 0. and echo < .25:
                stop = "near"
                break
        if (k or first is not None) and k % HZ == 0:
            if not k:
                o = first
            else:
                t = k // HZ - int(first is None)
                battery -= forage2d.drain(demand) / belief_return.LIFE
                walls, seen, bearing, distance = room.capture(t, body.frames)
                if transport is not None:
                    bearing, distance = transport(t, pose.pos, yaw, seen, bearing, distance)
                senses = (np.array([reading]), walls, seen, bearing, distance)
                state = SimpleNamespace(pos=pose.pos[None], yaw=np.array([yaw]))
                o = belief_return.observation(t, state, battery, np.zeros(1, bool), senses)
                if first is not None:
                    o["time"] = first["time"] + t
            if old_echo:
                received.append(o["reading"][0])
            previous = teacher.previous.copy()
            proposed = teacher(o)
            action, _ = policy.decide(o, teacher, previous, proposed)
            if check is not None and np.isfinite(scan.offset[0]) and proposed[0, 3] <= 0.:
                check.adjust(previous[0], action[0])
            rest = proposed[0, 3] > 0.
            options = None
            if scan and not rest:
                options = belief_rest.options(teacher.memory, previous, action, o["alive"], SPEEDS)
                rest = options["choice"][0]
            if extra_rest is not None and proposed[0, 3] <= 0.:
                rest = extra_rest(k, options) or rest
            target = belief_step.confirmed(teacher.memory)[0][0]
            confirmed = confirmed or math.isfinite(target[0])
            if dispatch is not None:
                dispatch.post(k, action[0], rest, proposal=proposed[0, :3])
            accepted = rest and (dispatch is None or dispatch.due == k)
            decisions.append((k, o["seen"][0], o["bearing"][0], o["distance"][0], *o["walls"][0],
                              *target, *proposed[0, :4], accepted))
            if accepted:
                stop = "rest"
                break
            if (arm == "decline" and scan.veto()) or (check is not None and check.declined):
                stop = "decline"
                break
            if k == HZ * body.seconds or (k == search_tick and not confirmed):
                stop = "timeout"
                break
            if correction is not None:
                correction(o, action[0])
            scanning = bool(not rest and scan and scan.records[-1]["scan"][0])
            if not rest:
                belief_return.sent(teacher, o, previous, action)
                demand = action[0].copy()
            if dispatch is None and demand[1] > 0. and echo < .25:
                stop = "near"
                break
        if dispatch is not None:
            current = dispatch.current(k)
            if current is None:
                decisions[-1] = (*decisions[-1][:-1], True)
                stop = "rest"
                break
            if current[1] > 0. and echo < .25:
                stop = "near"
                break
            if current is not command and not np.array_equal(current, command):
                dispatch.integrate(k, pose, yaw, command)
            command = current
            dispatch.yaw.append(yaw)
        elif k % echo_clock.EVERY == 0:
            # The planner holds its demand for a second. Odometry and the gait get each fresh 5 Hz cut.
            command = demand
            if regulate is not None:
                demands.append(demand)
                command = regulate(demand, echo)
        actions.append((*command, scanning))
        yaw += body.walk(command) + bias / HZ
        if body.d.qpos[2] < .04 or body.d.xmat[base, 8] < .3:
            stop = "fall"
            break
        if outside is not None and outside(body.d.qpos[:2]):
            stop = "edge"
            break
    track = dict(signal=np.array(signals), action=np.array(actions).reshape(-1, 4),
                 decision=np.array(decisions).reshape(-1, 18))
    if regulate is not None:
        track["demand"] = np.array(demands).reshape(-1, 3)
    if old_echo:
        track["received"] = np.asarray(received)
    return stop, scan, track


def approach(make, start, seed, layout, condition, arm, *, seconds=LIMIT):
    room = Room(start, seed, layout, condition)
    return run(make, room, start["walk"], arm, seconds)


def run(make, room, walk, arm, seconds, *, first=None, check=None, correction=None, scan=None, body=None,
        extra_rest=None, regulate=None, transport=None, observe=None, dispatch=None, search_limit=None):
    if body is None:
        body = Body(room, seconds)
    if arm == "still":
        for _ in range(seconds * HZ * body.steps):
            body.advance(body.stand)
        stop, scan = "still", None
        track = dict(signal=np.empty((0, 6)), action=np.zeros((seconds * HZ, 4)), decision=np.empty((0, 18)))
    else:
        stop, scan, track = drive(make, room, body, arm, first=first, check=check, correction=correction, scan=scan,
                                  extra_rest=extra_rest, regulate=regulate, transport=transport, observe=observe,
                                  dispatch=dispatch, search_limit=search_limit)
    end = body.tick
    loaded = body.settle()
    q = np.asarray(body.frames)
    if not np.isfinite(q).all() or len(q) * body.steps != body.tick + body.steps:
        raise ValueError("invalid physics trace")
    initial = room.initial_disc
    disc = initial if room.fixed else initial + q[-1, 25:27]
    delta = settle_trial.rotate(disc - q[-1, :2], -settle_trial.heading(q[-1]))
    overlap = landing.overlap(delta)
    touches = np.flatnonzero(body.touch)
    first = touches[0] if len(touches) else None
    part = ""
    if first is not None:
        g = body.touch[first] - 1
        part = body.m.geom(g).name or body.m.body(body.m.geom_bodyid[g]).name
    hit = stop == "rest" and loaded >= .5
    decisions, actions = track["decision"], track["action"]
    routed = scan is not None and np.isfinite(scan.offset[0])
    row = dict(seed=room.seed, walk=walk, layout=room.layout, condition=room.condition, arm=arm, offset=room.offset,
               hidden=int(room.hidden[0, 0]), ghost=int(room.ghost[0, 0]), seconds=end * body.dt, stop=stop,
               seen=int(decisions[:, 1].sum()), confirmed=int(np.isfinite(decisions[:, 11]).any()),
               scan_s=actions[:, 3].sum() / HZ, used=scan.used if routed else None,
               gap=scan.gap if routed else None, intrusion_cm=100 * scan.intrusion if routed else None,
               bend=scan.offset[0] if routed else None, first_s=None if first is None else first * body.dt, part=part,
               obstacle=body.obstacle,
               first_scan=int(first is not None and first < end and actions[first // body.steps, 3]),
               first_lower=int(first is not None and first >= end), touch=int(first is not None),
               contact_s=len(touches) * body.dt, mat_cm=100 * np.linalg.norm(disc - initial), overlap_cm=100 * overlap,
               projected=int(stop == "rest" and overlap >= 0.), loaded=loaded, hit=int(hit),
               clean=int(hit and first is None))
    if seconds > LIMIT:
        row["goal"] = scan.goal if routed else None
    track.update(q=q, initial=initial, touch=body.touch[:body.tick], belly=body.belly[:body.tick])
    return row, track
