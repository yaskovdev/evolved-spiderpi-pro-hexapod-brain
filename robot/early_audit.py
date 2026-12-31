"""Exp359. Check walks from delivered reports, then measure which side the body took in truth."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from robot import early_trial as trial, leg_trial, mirror_trial, transport_trial, weak_audit


def crossings(q, posts):
    """Side at the first forward crossing of each post. A shifted rear post may cross the centreline."""
    side = np.sign(posts[0][1])
    x, y = q[:, 0], q[:, 1]
    gaps = np.full(4, np.nan)
    for j, (u, v) in enumerate(posts):
        through = np.flatnonzero((x[:-1] < u) & (u <= x[1:]))
        if len(through):
            i = through[0]
            f = (u - x[i]) / (x[i + 1] - x[i])
            gaps[j] = side * (y[i] + f * (y[i + 1] - y[i]) - v)
    if np.all(gaps[:2] > 0.):
        route = "near"
    elif np.all(gaps[2:] < 0.):
        route = "far"
    elif np.all(gaps[:2] < 0.) and np.all(gaps[2:] > 0.):
        route = "between"
    else:
        route = "partial" if np.isnan(gaps).any() else "other"
    return dict(crossing=route, **{f"side{i}": v if np.isfinite(v) else None for i, v in enumerate(gaps)})


def fixed_route(row, trace):
    from robot import cause_report, early_routes, echo_clock, post_pair_report, return_body, return_scan, return_walk
    from robot import route_menu
    from spider import sonar_route

    first, second = early_routes.PATHS[row["arm"]]
    reports, views, _ = post_pair_report.history(trace)
    scan, _ = cause_report.replay(reports[-return_scan.BLOCK:], views[-len(return_scan.LOOKS):, 4:11],
                                  views[-1, 11:13], route_menu.Scan("residual", None))
    if first != float(row["bend"]) or scan.goal != int(row["goal"]):
        raise ValueError("wrong first offset or endpoint")
    actions = trace["action"]
    leg = 0 if first else 2
    handoff = None
    for d in trace["decision"][len(views) - 1:]:
        tick = int(d[0])
        if d[-2] > 0. or not np.isfinite(d[11]):
            continue
        yaw, echo = trace["signal"][tick // echo_clock.EVERY, 2:4]
        goal = scan.destination(0, d[11:13], yaw)
        expected, leg = sonar_route.follow(goal, scan.axis[0] - yaw, scan.distance[0], first, leg, return_walk.SPEEDS,
                                           second_fraction=second / first if first else 0.)
        if first and leg and handoff is None:
            handoff = tick
        if tick < len(actions):
            command = np.array(expected)
            sonar_route.brake(command, actions[tick - 1, :3], echo)
            if not np.all(actions[tick:tick + return_body.HZ, :3] == command):
                raise ValueError(f"wrong command: {row['seed']} {row['arm']} {tick}")
    if row["handoff"] != ("" if handoff is None else str(handoff)):
        raise ValueError("wrong first waypoint")


def check(job, *, draw=trial.prior.draw, reference="exp356", crossing_test=crossings, record_change=False,
          sectors=None):
    directory, out, key, group = job
    leg_trial.controller(directory)
    from robot import centre_audit, early_routes, leg_report, passage_audit, post_pair_report
    from robot import region_report, return_body, speed_loop_trial, staged_audit

    condition, layout, seed = key
    start, posts, _, _ = draw(seed, layout)
    delays, _ = transport_trial.clocks(transport_trial.ages(directory), seed, "mid", seconds=trial.SECONDS)
    name = mirror_trial.filename(key)
    with np.load(out / name) as z:
        data = {k: z[k] for k in z.files if not k.endswith("_height_mm")}
    if reference is not None:
        with np.load(directory.parent / reference / name) as old:
            for arm in trial.prior.CONTROLS:
                region_report.reference(data, old, arm)
                for field in ("detection", "error", "probe", "views"):
                    k = f"{arm}_{field}"
                    if k in old:
                        np.testing.assert_array_equal(data[k][:len(old[k])], old[k], err_msg=k)
    ref = speed_loop_trial.trace(data, "spinhold")
    history = post_pair_report.history(ref) if group["spinhold"]["bend"] else None
    loads, records = [], []
    leg_report.audit(list(group.values()), out, contacts=loads)
    for load in loads:
        arm = load["arm"]
        row = group[arm]
        trace = dict(speed_loop_trial.trace(data, arm), detection=data[f"{arm}_detection"])
        fixed = arm in early_routes.PATHS
        change = None
        if fixed:
            if not post_pair_report.same_inputs(history, post_pair_report.history(trace)):
                raise ValueError("changed delivered history before branching")
            change = staged_audit.divergence(ref, trace)
        passage_audit.readings(row, trace, delays=delays, draw=draw, seconds=trial.SECONDS, sectors=sectors)
        errors = centre_audit.reconstruct(row, trace, model="nearby")
        np.testing.assert_allclose(errors, data[arm + "_error"], rtol=0., atol=1e-12)
        stats = staged_audit.motion(row, data, trace, errors=errors, parent="spinhold" if fixed else arm,
                                    check_route=fixed_route if fixed else staged_audit.route)
        readings = weak_audit.sources(row, trace, start, posts, condition.split("-")[-1])
        crossing = crossing_test(trace["q"], posts) if crossing_test else {}
        if record_change:
            stats["change_tick"] = change
        if len(trace["action"]) > trial.SECONDS * return_body.HZ:
            raise ValueError("exceeded the extended clock")
        records.append(dict(**load, **stats, **readings, **crossing))
    return key, records, history


def audit(directory, out, groups, workers, *, verify=check):
    from robot import post_pair_report
    from robot.mat_replay import write

    records, histories = [], {}
    jobs = ((directory, out, key, group) for key, group in groups.items())
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (key, batch, history) in enumerate(pool.map(verify, jobs), 1):
            records.extend(batch)
            if history is not None:
                histories[key] = history
            if i % 64 == 0:
                print(i, "starts checked,", len(records), "motions", flush=True)
    write(out / "audit.tsv", records)
    post_pair_report.save(out / "histories.npz", histories)
