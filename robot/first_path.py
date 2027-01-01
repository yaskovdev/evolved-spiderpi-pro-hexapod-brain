"""Exp443. Analyst-only map perturbations in the estimated aim frame of a completed walk."""
import math

import numpy as np

from robot import first_path_survey as survey, view_route_trial as trial

SHIFTS = (0, -2, 2, -5, 5, -10, 10, -20, 20)
RULES = ("gap", "pass", "back")


def label(rule, shift):
    return f"{rule}{shift:+d}" if shift else rule


def match(row, ref, prefix):
    if (row["policy"] != "retry" or any(row[k] != ref[k] for k in (
            "room", "layout", "seed", "digest", "schedule", "inputs", "departure"))
            or row["path"] != (ref["arm"] if ref["departure"] else "")):
        raise ValueError("changed Retry motion")
    if not ref["departure"]:
        if prefix is not None or any(row[k] for k in survey.POSE) or ref["stop"] != "timeout":
            raise ValueError("unexpected departure pose")
        return None
    if (prefix is None or len(prefix[-1]) != int(row["departure"])
            or trial.fingerprint(prefix) != row["inputs"]):
        raise ValueError("different search history")
    q = np.array([float(row[k]) for k in survey.POSE])
    if not np.isfinite(q).all() or abs(np.linalg.norm(q[3:]) - 1.) > 1e-8:
        raise ValueError("invalid body pose")
    return q


def frame(key, prefix, q):
    from robot import path_correction, rank_routes, settle_trial

    room, layout, seed = key
    posts = np.asarray(trial.draw(room, seed, layout)[1])
    scan = rank_routes.replay(prefix)
    # Only the aim relative to the estimated body heading transfers to the physical frame.
    aim = scan.axis[0] - prefix[0][-1, 2]
    yaw = math.radians(settle_trial.heading(q))
    return (posts - q[:2]) @ path_correction.axes(yaw + aim), aim, scan.distance[0]


def clearance(sites, reach):
    from robot import early_routes, path_maps, swept_clearance

    if (sites.shape != (4, 2) or not np.isfinite(sites).all() or not np.isfinite(reach) or reach <= 0.):
        raise ValueError("invalid survey or aim")
    lines = [swept_clearance.line(reach, a, b, np.eye(2)) for a, b in early_routes.PATHS.values()]
    lengths = np.linalg.norm(np.diff(lines, axis=1), axis=2).sum(axis=1)
    gaps = []
    for shift in SHIFTS:
        displaced = sites + [0., shift / 100]
        gaps.append([swept_clearance.line_gap(displaced, line) - path_maps.POST for line in lines])
    return np.array(gaps), lengths


def winners(gaps, lengths):
    def best(scores):
        return max(range(len(lengths)), key=lambda i: (scores[i], -lengths[i]))

    passes = gaps > 0.
    wide, short = best(np.round(gaps, 10)), best(passes)
    return wide, short, short if passes.any() else wide
