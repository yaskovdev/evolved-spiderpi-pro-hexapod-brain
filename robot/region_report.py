"""Exp310. Check the chosen goals, rescore physical contact and compare the same starts at two deadlines."""
import argparse
from itertools import groupby
from pathlib import Path

import numpy as np

from robot import guard_report, leg_report, region_trial, return_body, return_scan
from robot.mat_replay import write
from spider import sonar_route, world2d

FIRSTS = (return_body.FIRST, return_body.REVERSED)
METRICS = ("touch", "hit", "clean")
STEPS = 500 // return_body.HZ


def outcomes(r, actions, hits, seconds):
    """Do not lower a body at the reporting deadline. Include the full settle only for actual stops by then."""
    end = len(actions)
    n = min(end, seconds * return_body.HZ)
    finished = n == end
    looking = np.repeat(actions[:n, 3].astype(bool), STEPS)
    walking = hits[:n * STEPS] > 0
    lower = hits[n * STEPS:] > 0 if finished else np.empty(0, bool)
    hit = finished and bool(int(r["hit"]))
    touches = np.count_nonzero(walking) + np.count_nonzero(lower)
    return dict(batch=int(r["seed"]) // 1000, deadline=seconds, condition=r["condition"], layout=r["layout"],
                seed=int(r["seed"]), walk=r["walk"], arm=r["arm"], seconds=n / return_body.HZ,
                stop=r["stop"] if finished or r["arm"] == "still" else "cut",
                touch=int(touches > 0), contact_s=touches / 500, scan_touch=int(walking[looking].any()),
                lower_touch=int(lower.any()), first_scan=int(touches > 0 and int(r["first_scan"])),
                first_lower=int(finished and int(r["first_lower"])), projected=int(finished and int(r["projected"])),
                hit=int(hit), clean=int(hit and not touches))


def reference(z, prior, arm):
    """The old timeout was followed by a forced lowering, not a prediction of the next four seconds."""
    n = len(prior[arm + "_action"])
    for name in ("action", "decision", "signal", "initial", "q", "touch", "belly"):
        key = f"{arm}_{name}"
        old = prior[key]
        if name == "q":
            old = old[:n + 1]
        elif name in ("touch", "belly"):
            old = old[:n * STEPS]
        np.testing.assert_array_equal(z[key][:len(old)], old, err_msg=key)


def paths(distance, sites):
    """Independent check in the centre axes: rotate the paths, not the echoes."""
    shifts = np.array([(0., 0.), *return_scan.GOALS])
    goal = shifts + [distance, 0.]
    axis = goal / np.maximum(np.linalg.norm(goal, axis=1, keepdims=True), 1e-12)
    normal = np.column_stack((-axis[:, 1], axis[:, 0]))
    vertices = goal[:, None, None, :] * np.array([0., .25, .75, 1.])[:, None]
    offsets = np.outer(sonar_route.OFFSETS, [0., 1., 1., 0.])
    line = vertices + normal[:, None, None, :] * offsets[:, :, None]
    v = np.diff(line, axis=2)
    distance2 = (v * v).sum(axis=-1)
    r = sites[None, None, None, :, :2] - line[:, :, :-1, None, :]
    t = (r * v[:, :, :, None, :]).sum(axis=-1) / np.maximum(distance2[..., None], 1e-12)
    delta = r - np.clip(t, 0., 1.)[..., None] * v[:, :, :, None, :]
    clearance = np.linalg.norm(delta, axis=-1).min(axis=2)
    initial = np.minimum(world2d.RADIUS, np.linalg.norm(sites[:, :2], axis=1))
    intrusion = (initial - clearance).max(axis=2, initial=0.)
    length = np.sqrt(distance2).sum(axis=2) + np.linalg.norm(shifts, axis=1)[:, None]
    return length + 6 * (.36 - clearance.min(axis=2, initial=.36)), intrusion


def goals(group, z):
    main = group["sweep"]
    if not main["bend"]:
        assert not any(group[k]["goal"] for k in ("short", "region"))
        return
    distance, sites = leg_report.departure(z)
    costs, intrusion = paths(distance, sites)
    best = intrusion[0].min()
    assert np.isclose(100 * best, float(main["intrusion_cm"]))
    for arm, count in (("sweep", 1), ("short", 2), ("region", 9)):
        r = group[arm]
        goal, bend = int(r["goal"]), sonar_route.OFFSETS.index(float(r["bend"]))
        count = count if best > .02 else 1
        assert goal < count and abs(costs[goal, bend] - costs[:count].min()) < 1e-10
        if goal:
            assert costs[goal, bend] < costs[0].min()
        yield dict(condition=r["condition"], layout=r["layout"], seed=r["seed"], arm=arm, goal=goal,
                   bend=r["bend"], centre_cm=best * 100, chosen_cm=100 * intrusion[goal, bend],
                   least_cm=100 * intrusion[:count].min(), cost=costs[goal, bend], changed_tick=r["changed_tick"],
                   obstacle=r["obstacle"], touch=r["touch"], hit=r["hit"], clean=r["clean"])


def key(r):
    return r["condition"], r["layout"], int(r["seed"])


def measure(out, audit, prior):
    rows = guard_report.read(out / "returns.tsv")
    expected = {(c, k, first + i, arm) for first in FIRSTS for c, k in region_trial.GROUPS
                for i in range(12 * len(return_body.OFFSETS)) for arm in region_trial.ARMS}
    if len(rows) != len(expected) or {(*key(r), r["arm"]) for r in rows} != expected:
        raise ValueError("missing or duplicate row")
    if audit:
        leg_report.audit(rows, out)
    scores, routes, checked = [], [], 0
    for (condition, layout, seed), batch in groupby(sorted(rows, key=key), key):
        group = {r["arm"]: r for r in batch}
        filename = f"{condition}-{layout}-{seed}.npz"
        with np.load(out / filename) as z:
            if prior and seed < return_body.REVERSED:
                with np.load(prior / filename) as old:
                    for arm in ("stock", "slow", "sweep", "still"):
                        if arm == "still" and condition == "silent":
                            continue
                        reference(z, old, arm)
                        checked += 1
            routes.extend(goals(group, z))
            for arm, r in group.items():
                actions, hits = z[arm + "_action"], z[arm + "_touch"]
                for limit in (return_body.LIMIT, region_trial.SECONDS):
                    row = outcomes(r, actions, hits, limit)
                    scores.append(row)
                    if limit == region_trial.SECONDS:
                        assert row["stop"] in leg_report.STOPS and row["stop"] != "decline"
                        for k in (*METRICS, "first_scan", "first_lower", "seconds", "contact_s"):
                            assert np.isclose(row[k], float(r[k])), (filename, arm, k)
    if prior:
        print(checked, "on-foot histories reproduced from exp308")
    write(out / "goals.tsv", routes)
    write(out / "deadlines.tsv", scores)
    return scores


def totals(rows):
    counts = (*METRICS, "projected", "scan_touch", "lower_touch", "first_scan", "first_lower")
    return dict(n=len(rows), **{k: sum(r[k] for r in rows) for k in counts},
                **{k: sum(r["stop"] == k for r in rows) for k in ("rest", "near", "fall", "timeout", "cut", "still")},
                **{k: np.mean([r[k] for r in rows]) for k in ("seconds", "contact_s")})


def report(out, audit, prior):
    scores = measure(out, audit, prior)
    summary, pairs = [], []

    def group(r):
        return r["batch"], r["deadline"], r["condition"]

    for (batch, deadline, condition), part in groupby(sorted(scores, key=group), group):
        part = list(part)
        for layout in ("all", *sorted({r["layout"] for r in part})):
            indices = {arm: {} for arm in region_trial.ARMS}
            for r in part:
                if layout in ("all", r["layout"]):
                    indices[r["arm"]][key(r)] = r
            common = dict(batch=batch, deadline=deadline, condition=condition, layout=layout)
            for arm, cases in indices.items():
                row = dict(**common, arm=arm, **totals(cases.values()))
                summary.append(row)
                if deadline == region_trial.SECONDS and (layout == "all" or
                                                         (condition == "ordinary" and layout == "chair")):
                    print(batch, condition, layout, arm, *(row[k] for k in METRICS))
            for base in ("stock", "slow", "sweep", "short", "still"):
                paired = [(r, indices[base][k]) for k, r in indices["region"].items()]
                for metric in METRICS:
                    added = sum(a[metric] > b[metric] for a, b in paired)
                    removed = sum(a[metric] < b[metric] for a, b in paired)
                    pairs.append(dict(**common, arm="region", base=base, metric=metric, n=len(paired),
                                      added=added, removed=removed, points=100 * (added - removed) / len(paired)))
    write(out / "summary.tsv", summary)
    write(out / "pairs.tsv", pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--prior", type=Path, help="check the common histories against the exp308 repeat")
    args = parser.parse_args()
    report(args.out, args.audit, args.prior)
