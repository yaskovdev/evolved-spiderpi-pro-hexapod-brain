"""Exp460. Recover both waypoints from the reports the client received, then check the gait clock."""
import math

import numpy as np

from robot import bend_report, cause_report, echo_clock, return_scan, return_walk, route_menu, staged_audit
from robot import turn_back_report
from spider import sonar_route


def route(row, trace, *, arm, info, entry=None, echoes=None):
    if not row["bend"]:
        staged_audit.route(row, trace)
        info.update(sonar=None, depart=None, second=None)
        return
    reports, views = bend_report.history(trace["action"], trace["signal"], trace["decision"])
    samples = reports[-return_scan.BLOCK:]
    target = views[-1, 11:13]
    region = return_scan.Scan("region", None)
    region.buffer = samples
    x, y, yaw, _ = samples[-1]
    region.axis[0] = yaw + math.atan2(target[1], target[0])
    region.distance[0] = math.hypot(*target)
    sonar = region.choose(0, region.route_points(0, x, y, echoes=echoes))
    scan, joint = cause_report.replay(samples, views[-len(return_scan.LOOKS):, 4:11], target,
                                      route_menu.Scan("residual", None), echoes=echoes)
    if entry is None:
        first = sonar if sonar and arm in ("wide", "both") else joint
        fraction = 1. if arm in ("level", "both") else .5
        remaining = .75
    else:
        first, remaining = entry(arm, joint)
        fraction = 1.
    if (region.goal != scan.goal or scan.goal != int(row["goal"]) or region.used != int(row["used"])
            or first != float(row["bend"]) or scan.reduced != (abs(sonar) >= .24)):
        raise ValueError("changed endpoint, evidence or first offset")
    handoff = turn_back_report.handoff(trace, first, scan.goal, first_remaining=remaining) if first else None
    if (int(row["handoff"]) if row["handoff"] else None) != handoff:
        raise ValueError("wrong first waypoint")
    info.update(sonar=sonar, depart=int(views[-1, 0]), second=fraction * first)
    queue = trace["queue"]
    leg = 0 if first else 2
    for j, d in enumerate(trace["decision"][len(views) - 1:], len(views) - 1):
        if d[-2] > 0. or not np.isfinite(d[11]):
            continue
        tick = int(d[0])
        yaw, echo = trace["signal"][tick // echo_clock.EVERY, 2:4]
        goal = scan.destination(0, d[11:13], yaw)
        expected, leg = sonar_route.follow(goal, scan.axis[0] - yaw, scan.distance[0], first, leg,
                                          return_walk.SPEEDS, second_fraction=fraction, first_remaining=remaining)
        command = np.array(expected)
        sonar_route.brake(command, queue[j - 1, 2:5], echo)
        if not queue[j, 5] and not np.array_equal(queue[j, 2:5], command):
            raise ValueError(f"wrong order at {tick}: {row['seed']} {arm}")


def prefix(a, b):
    """A different route can change a request at the same estimated pose, unlike exp459."""
    q, r = a["queue"], b["queue"]
    n = min(len(q), len(r))
    change = np.flatnonzero((q[:n, 2:] != r[:n, 2:]).any(axis=1))
    move = staged_audit.divergence(a, b)
    if not len(change):
        np.testing.assert_array_equal(q, r)
        if move is not None:
            raise ValueError("changed gait without a changed order")
        return dict(first_request=None, first_move=None)
    j = int(change[0])
    request, due = map(int, q[j, :2])
    np.testing.assert_array_equal(q[:j], r[:j])
    np.testing.assert_array_equal(q[j, :2], r[j, :2])
    for name in ("feedback", "detection", "error"):
        np.testing.assert_array_equal(a[name][:j + 1], b[name][:j + 1], err_msg=name)
    for name in ("views", "delivered", "initial"):
        np.testing.assert_array_equal(a[name], b[name], err_msg=name)
    end = min(len(a["action"]), len(b["action"]))
    if (move is not None and move != due) or (move is None and due < end):
        raise ValueError("gait did not change at delivery")
    return dict(first_request=request, first_move=move)
