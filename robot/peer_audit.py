"""Exp384. Check the two decision points and the complete motion in between."""
import argparse
import math
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import combinations
from pathlib import Path

import numpy as np

from robot import closer_audit, flank_audit, leg_trial, mirror_trial, peer_trial as trial, transport_trial, weak_audit


def decision(history, predict):
    from robot import early_routes, rank_routes

    scan = rank_routes.replay(history, predict)
    first, second = early_routes.PATHS.get(scan.choice, (scan.original, scan.original / 2))
    return scan.choice, scan.goal, first, second


def sweep(trace, begin, side, peer):
    from robot import region_report, return_body, return_scan
    from spider import sonar_route

    actions, decisions = trace["action"], trace["decision"]
    hz = return_body.HZ
    end = begin + len(return_scan.LOOKS) * hz
    last = min(len(actions), end)
    for j, angle in enumerate(return_scan.LOOKS):
        tick = begin + j * hz
        if tick >= last:
            break
        x, y = decisions[decisions[:, 0] == tick, 11:13][0]
        command = [sonar_route.turn(math.atan2(y, x) + side * angle), 0., 0., 1.]
        if peer and j < 4:
            command[2] = side * (.5 if j < 2 else -.5)
        if not (actions[tick:tick + hz] == command).all():
            raise ValueError(f"wrong exploratory motion at tick {tick}")
    if actions[end:, 3].any():
        raise ValueError("unexpected third scan")
    # In this generator the initial start-to-mat line is the world x axis.
    displacement = trace["q"][begin:last + 1, :2] - trace["q"][begin, :2]
    k = region_report.STEPS
    contact = trace["touch"]
    return dict(complete=int(last == end), peak_cm=100 * max(side * displacement[:, 1]),
                drift_cm=100 * np.linalg.norm(displacement[-1]),
                probe_contact=int(contact[begin * k:last * k].any()),
                new_in_probe=int(not contact[:begin * k].any() and contact[begin * k:last * k].any()))


def follow(trace, tick, plan):
    """Re-anchor even the locked plan using only the new relative mark and gyro."""
    from robot import echo_clock, return_body, return_scan, return_walk
    from spider import sonar_route

    actions, reports, views = (trace[k] for k in ("action", "signal", "decision"))
    _, goal, first, second = plan
    target = views[views[:, 0] == tick, 11:13][0]
    centre = reports[tick // echo_clock.EVERY, 2] + math.atan2(*target[::-1])
    dx, dy = return_scan.GOALS[goal - 1] if goal else (0., 0.)
    along = math.hypot(*target) + dx
    distance = math.hypot(along, dy) if goal else along
    axis = centre + math.atan2(dy, along) if goal else centre
    c, s = math.cos(centre), math.sin(centre)
    u, v = c * dx - s * dy, s * dx + c * dy
    leg, handoff = (0 if first else 2), None
    for frame in views[views[:, 0] >= tick]:
        t = int(frame[0])
        if frame[-2] > 0. or not np.isfinite(frame[11]):
            continue
        yaw, echo = reports[t // echo_clock.EVERY, 2:4]
        c, s = math.cos(yaw), math.sin(yaw)
        mark = frame[11:13] + [c * u + s * v, c * v - s * u]
        action, leg = sonar_route.follow(mark, axis - yaw, distance, first, leg, return_walk.SPEEDS,
                                         second_fraction=second / first if first else 0.)
        if first and leg and handoff is None:
            handoff = t
        if t < len(actions):
            command = np.asarray(action)
            sonar_route.brake(command, actions[t - 1, :3], echo)
            if not (actions[t:t + return_body.HZ, :3] == command).all():
                raise ValueError(f"wrong command after probe at tick {t}")
    return handoff


def route(row, trace, original, predict):
    from robot import post_pair_report, return_body, return_scan

    begin = int(row["interrupt"])
    initial = post_pair_report.history(dict(trace, action=trace["action"][:begin]))
    if int(initial[1][-1, 0]) != begin or not post_pair_report.same_inputs(original, initial):
        raise ValueError("different first departure observations")
    locked = decision(initial, predict)
    if locked[:2] != (row["proposal"], int(row["first_goal"])) or abs(locked[2]) < .6:
        raise ValueError("unexpected first choice")
    end = begin + len(return_scan.LOOKS) * return_body.HZ
    active = [d for d in trace["decision"] if d[0] == end and d[-2] <= 0. and np.isfinite(d[11])]
    if bool(row["choice"]) != bool(active):
        raise ValueError("missing or extra second choice")
    if active:
        history = post_pair_report.history(trace)
        if history[1][-1, 0] != end:
            raise ValueError("wrong final departure tick")
        plan = decision(history, predict) if row["arm"].endswith("-read") else locked
        if plan != (row["choice"], int(row["goal"]), float(row["bend"]), float(row["second"])):
            raise ValueError("wrong endpoint or pair of offsets after probing")
        tick = follow(trace, end, plan)
        if row["handoff"] != ("" if tick is None else str(tick)):
            raise ValueError("wrong handoff tick")


def check(job):
    directory, out, old, key, rows, donor = job
    leg_trial.controller(directory)
    from robot import centre_audit, delivery_audit, leg_report, passage_audit, post_pair_report
    from robot import return_body, return_scan, sector_audit, speed_loop_trial, staged_audit

    condition, layout, seed = key
    start, posts, _, _ = trial.prior.draw(seed, layout)
    delays, _ = transport_trial.clocks(transport_trial.ages(directory), seed, "mid", seconds=trial.prior.SECONDS)
    name = mirror_trial.filename(key)
    with np.load(out / name) as z:
        data = dict(z)
    arm = rows["turn-keep"]["proposal"]
    with np.load(old / name) as z:
        ref = speed_loop_trial.trace(z, arm)
    original = post_pair_report.history(ref)
    verify = partial(route, original=original, predict=trial.model(directory))
    side = 1 if "+" in arm else -1
    begin = int(original[1][-1, 0])
    end = begin + len(return_scan.LOOKS) * return_body.HZ
    tracks = {"rank": ref}
    loads, records, histories = [], [], {}
    leg_report.audit(list(rows.values()), out, contacts=loads)
    for load in loads:
        arm = load["arm"]
        row = rows[arm]
        trace = tracks[arm] = dict(speed_loop_trial.trace(data, arm), detection=data[arm + "_detection"])
        if int(row["interrupt"]) != begin:
            raise ValueError("probe not at the initial departure")
        passage_audit.readings(row, trace, delays=delays, draw=trial.prior.draw, seconds=trial.prior.SECONDS,
                               sectors=lambda x: sector_audit.expected(x, layout.split("-")[1], {"block": donor}))
        errors = centre_audit.reconstruct(row, trace, model="nearby")
        np.testing.assert_allclose(errors, data[arm + "_error"], rtol=0., atol=1e-12)
        delivery_audit.local_stop(row, trace, trial.prior.SECONDS)
        echoes = weak_audit.sources(row, trace, start, posts, condition.split("-")[-1])
        event = sweep(trace, begin, side, arm.startswith("peer-"))
        stats = staged_audit.motion(row, data, trace, errors=errors, parent="spinhold", check_route=verify)
        if arm.endswith("-read") and row["choice"]:
            histories[arm.split("-")[0]] = post_pair_report.history(trace)
        records.append(dict(**load, **stats, **echoes, **event))
    changes = []
    for a, b in combinations(tracks, 2):
        same = a.split("-")[0] == b.split("-")[0]
        tick = closer_audit.branch(tracks[a], tracks[b], end if same else begin)
        if same and tick is not None and all(rows[a][k] == rows[b][k] for k in ("goal", "bend", "second")):
            raise ValueError("motion changed on an unchanged plan")
        changes.append(dict(condition=condition, layout=layout, seed=seed, base=a, arm=b, tick=tick))
    return key, records, changes, histories


def choices(directory, out, pilot):
    """Rerun both choices from onboard histories, without outcomes or future trajectories."""
    from robot import post_pair_report
    from robot.mat_replay import write

    original = post_pair_report.load(trial.reference(directory, pilot) / "histories.npz")
    predict = trial.model(directory)
    rows = []
    for motion in trial.MOTIONS:
        for key, history in post_pair_report.load(out / f"{motion}.npz").items():
            c, layout, seed = key
            for use, observations in (("keep", original[key]), ("read", history)):
                arm, goal, first, second = decision(observations, predict)
                rows.append(dict(condition=c, layout=layout, seed=seed, arm=f"{motion}-{use}",
                                 choice=arm, goal=goal, bend=first, second=second))
    write(out / "choices.tsv", rows)
    print(len(rows), "choices from observations only", flush=True)


def verify_choices(out, groups):
    from robot import speed_loop_report

    replay = speed_loop_report.indexed(out / "choices.tsv")
    for key, rows in groups.items():
        for arm, row in rows.items():
            if row["choice"]:
                other = replay.pop((*key, arm))
                if any(row[k] != other[k] for k in ("choice", "goal", "bend", "second")):
                    raise ValueError(f"wrong choice from withheld inputs: {key} {arm}")
    if replay:
        raise ValueError("choice without a completed sweep")


def audit(directory, out, workers, pilot):
    from robot import post_pair_report
    from robot.mat_replay import write

    old = trial.reference(directory, pilot)
    _, groups = trial.index(directory, out, pilot)
    plans = flank_audit.donors(directory, old, pilot)
    records, changes = [], []
    histories = {m: {} for m in trial.MOTIONS}
    jobs = ((directory, out, old, key, rows, plans[key[-1]]) for key, rows in groups.items())
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (key, stats, events, observations) in enumerate(pool.map(check, jobs), 1):
            records.extend(stats)
            changes.extend(events)
            for motion, history in observations.items():
                histories[motion][key] = history
            if i % 64 == 0 or i == len(groups):
                print(i, "proposals checked,", len(records), "walks", flush=True)
    write(out / "audit.tsv", records)
    write(out / "changes.tsv", changes)
    for motion, batch in histories.items():
        post_pair_report.save(out / f"{motion}.npz", batch)
    choices(directory, out, pilot)
    verify_choices(out, groups)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    leg_trial.controller(args.directory)
    choices(args.directory, args.out, args.pilot)
