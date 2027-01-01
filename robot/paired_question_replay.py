"""Exp430. Recover the actual search and route from the unstepped checks and the walk's own prefix."""
import numpy as np

from robot import branch_audit, early_audit, gain_choices, paired_question as policy, post_pair_report
from robot import rank_routes, return_walk, search_menu, search_menu_fixed, staged_audit, view_route_trial as prior
from robot import view_route_walk


def search(track, scan, checks):
    request = scan.policy.search
    if request in policy.REACTIVE:
        actual = search_menu_fixed.controls(checks)[request]
    else:
        actual = request if request in search_menu.available(checks) else "turn"
    visited = checks[:1] if request == "reveal" else checks
    tick = view_route_walk.check_search(track, scan, actual, visited)
    if visited and tick is None:
        last = visited[-1]
        if prior.fingerprint(prior.delivered(track, last["tick"])) != last["prefix"]:
            raise ValueError("changed turn before final check")
    return actual, tick, search_menu.SCHEDULES[actual][1]


def decision(make, row, track, scan, checks, predict):
    schedule, tick, side = search(track, scan, checks)
    history = track["signal"][:, :4], track["decision"][:, :13], track["action"][:, :3]
    replay = branch_audit.replay_scan(make, history, policy.Scan(return_walk.SPEEDS, scan.policy, predict),
                                      fell=row["stop"] == "fall")
    answer = request = path = stamp = leave = None
    if row["bend"]:
        h = post_pair_report.history(track)
        stamp, leave = prior.fingerprint(h), len(h[2])
        observed = rank_routes.replay(h)
        np.testing.assert_array_equal(observed.inputs, scan.inputs)
        np.testing.assert_array_equal(observed.inputs, replay.inputs)
        x = policy.features(observed.inputs, bool(checks), side is not None)
        answer, request = scan.policy.decide(x)
        path = gain_choices.compare(*predict(observed.inputs))["gain"] if request == "gain" else request
    for actual in (scan, replay):
        if ((actual.checks, actual.side) != (scan.checks, side)
                or (actual.answer, actual.request, actual.choice) != (answer, request, path)):
            raise ValueError("online decision differs from delivered observations")
    return dict(schedule=schedule, tick=tick, side=side, inputs=stamp, leave=leave,
                answer=None if answer is None else int(answer), request=request, path=path)


def commands(rows, tracks, arm, tick):
    row, track = rows[arm], tracks[arm]
    if not row["path"] or row["path"] == "spinhold":
        staged_audit.route(row, track)
    else:
        early_audit.fixed_route(dict(row, arm=row["path"]), track)
    touched = np.flatnonzero(track["touch"])
    if len(touched) and touched[0] != round(500 * float(row["first_s"])):
        raise ValueError("different first contact time")
    return tick
