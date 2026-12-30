"""Exp333. Carry a measured vector through a recorded approach before consulting phone measurements."""
import argparse
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from robot import belief_trial, paired_replay

CLOCKS = ("middle", "early", "late")
METHODS = ("still", "rotate", "last", "elapsed", "local", "one", "two")


def turn(xy, angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s], [s, c]]) @ xy


def carry(vector, start, end):
    """Same length units throughout. Express an old body-frame vector in the new body axes."""
    return turn(turn(vector, start[2]) + start[:2] - end[:2], -end[2])


def decompose(vector, last, a, b, first, final):
    measured = carry(vector, a, b)
    fixed = turn(first - b[:2], -b[2])
    actual = turn(final - b[:2], -b[2])
    initial = turn(vector - turn(first - a[:2], -a[2]), a[2] - b[2])
    travel = last - measured
    disc = turn(first - final, -b[2])
    np.testing.assert_allclose(initial + travel + disc, last - actual, rtol=0., atol=1e-12)
    return dict(initial=initial, travel=travel, disc=disc, measured=measured, fixed=fixed, actual=actual)


def joint(inputs, confirm):
    from robot import lie_check
    from spider import mat_slam

    slam = mat_slam.MatSlam(1, 4, confirm=confirm, belief=False, revisit=False)
    memory = SimpleNamespace(known=np.zeros_like(slam.known), food=np.zeros((1, slam.limit, 3)))
    k = -1
    for o in inputs:
        out = slam(o, memory)
        if out["which"][0] >= 0:
            k = int(out["which"][0])
        if k < 0:
            yield None
        else:
            yield lie_check.relative(slam.mean[0], slam.p[0], o["heading"][0], k)


def records(folder):
    from robot import paired_report
    from spider import forage2d

    _, log = paired_report.decisions(folder)
    frames = paired_report.events(folder / "ranges.jsonl")
    for i, (r, rays) in enumerate(zip(log, frames, strict=True)):
        found = rays["found"]
        seen = bool(found and forage2d.in_mat_sight(*found[:2]))
        if (r["frame"] != rays["frame"] or not r["frame_fresh"] or seen != r["seen"] or
                (r["which"] >= 0) != seen or (r["lie"] and i < len(log) - 1)):
            raise ValueError(f"unmatched decision {folder.name} {i}")
        yield dict(r, **rays, lie=False)


def align(log):
    offsets = [r["wall"] - r["time"] for r in log]
    lo, hi = max(offsets) - .0055, min(offsets) + .0055
    if hi < lo:
        raise ValueError("clock mismatch")
    return dict(zip(CLOCKS, ((lo + hi) / 2, lo, hi), strict=True))


def predictions(log, start):
    from spider import belief_rest, forage2d, local_mat, mat_slam

    path = list(paired_replay.odometry(log, start))
    elapsed = list(paired_replay.odometry(log, start, elapsed=True))
    inputs = [paired_replay.observation(r) for r in path]
    local = local_mat.LocalMat(1)
    anchor = None
    for i, (o, one, two) in enumerate(zip(inputs, joint(inputs, 1), joint(inputs, 2), strict=True)):
        delta = local.update(o, False)[0]
        yaw = path[i]["heading"]
        if o["seen"][0]:
            anchor = i
            zero = np.zeros(1)
            reading, _ = mat_slam.reading(forage2d.CAMERA_X, zero, zero, o["bearing"], o["distance"])
            vector = reading[0]
        vectors, covariance, chance = {}, {}, {}
        if anchor is not None:
            def pose(rows, j):
                return np.r_[rows[j]["pos"], rows[j]["heading"]]

            vectors.update(still=vector, rotate=turn(vector, path[anchor]["heading"] - yaw),
                           last=carry(vector, pose(path, anchor), pose(path, i)),
                           elapsed=carry(vector, pose(elapsed, anchor), pose(elapsed, i)))
            if local.valid[0]:
                vectors["local"] = turn(delta, -yaw)
            for name, estimate in (("one", one), ("two", two)):
                if estimate is not None:
                    mean, cov = estimate
                    vectors[name], covariance[name] = mean, cov
                    chance[name] = belief_rest.chance(mean[None], cov[None])[0]
        yield anchor, vectors, covariance, chance


def reference(row):
    if not row["support"]:
        return None
    return (np.array([float(row["x"]), float(row["y"]), math.radians(float(row["yaw"]))]),
            np.array([float(row["disc_x"]), float(row["disc_y"])]))


def selected(log, fixes):
    views = [i for i, r in enumerate(log) if r["seen"]]
    if not views:
        return None, "no_view"
    j = views[-1]
    if fixes[j] is None:
        return None, "no_anchor_fix"
    eligible = [i for i in range(j + 1, len(log)) if 3. <= round(log[i]["time"] - log[j]["time"], 2) <= 12.]
    if not eligible:
        return None, "too_short"
    for i in reversed(eligible):
        if fixes[i] is not None:
            return i, ""
    return None, "no_late_fix"


def score(prediction, fixes, i):
    from spider import landing

    j, vectors, covariance, chance = prediction
    detail = {}
    if j is not None and fixes[j] is not None and fixes[i] is not None:
        a, first = fixes[j]
        b, final = fixes[i]
        detail = decompose(vectors["still"], vectors["last"], a, b, first, final)
    row = {}
    for k in (*METHODS, "measured", "fixed", "actual", "initial", "travel", "disc"):
        xy = vectors.get(k, detail.get(k))
        for axis, value in zip(("x", "y"), 100 * xy if xy is not None else (None, None), strict=True):
            row[k + "_" + axis] = value
        cm = None
        if xy is not None and detail:
            cm = 100 * np.linalg.norm(xy if k in ("initial", "travel", "disc", "actual") else xy - detail["actual"])
        row[k + "_cm"] = cm
    row["overlap_cm"] = 100 * landing.overlap(detail["actual"]) if detail else None
    for k in ("one", "two"):
        nees = None
        if k in covariance and detail:
            error = vectors[k] - detail["actual"]
            nees = error @ np.linalg.solve(covariance[k], error)
        row[k + "_nees"] = nees
        row[k + "_prob"] = chance.get(k)
    return row


def evaluate(folder, rows):
    from robot import blind_reference

    log = list(records(folder))
    references = {}
    for r in rows:
        if r["walk"] != folder.name:
            continue
        k = float(r["shift"]), float(r["height"])
        if len(references.setdefault(k, [])) != int(r["index"]) or log[int(r["index"])]["time"] != float(r["time"]):
            raise ValueError("unmatched reference")
        references[k].append(reference(r))
    nominal = references[0., np.inf]
    chosen, reason = selected(log, nominal)
    for clock, start in align(log).items():
        inputs = list(predictions(log, start))
        for (shift, height), fixes in references.items():
            if len(fixes) != len(log):
                raise ValueError("incomplete reference table")
            for i, (r, estimate) in enumerate(zip(log, inputs, strict=True)):
                j = estimate[0]
                age = None if j is None else round(r["time"] - log[j]["time"], 2)
                yield dict(walk=folder.name, clock=clock, shift=shift, height=height, index=i, time=r["time"],
                           seen=int(r["seen"]), anchor=j, age=age, remaining=round(log[-1]["time"] - r["time"], 2),
                           selected=int(i == chosen), excluded=reason, **score(estimate, fixes, i))
    if len(references) != len(blind_reference.SHIFTS) * len(blind_reference.HEIGHTS):
        raise ValueError("missing alignment")


def summary(rows):
    valid = [r for r in rows if r["last_cm"] is not None]
    n = len(valid)
    result = dict(n=n, long=sum(r["age"] >= 6 for r in valid),
                  helped=sum(r["measured_cm"] < r["last_cm"] for r in valid),
                  overlaps=sum(r["overlap_cm"] >= 0. for r in valid))
    for k in (*METHODS, "initial", "travel", "disc", "measured"):
        available = [r for r in valid if r[k + "_cm"] is not None]
        result[k + "_cm"] = np.median([r[k + "_cm"] for r in available]) if available else None
        if k in ("one", "two"):
            result[k + "_n"] = len(available)
            result[k + "_inside"] = sum(r[k + "_nees"] <= 5.991 for r in available)
            result[k + "_tp"] = sum(r[k + "_prob"] >= .5 and r["overlap_cm"] >= 0. for r in available)
            result[k + "_fp"] = sum(r[k + "_prob"] >= .5 and r["overlap_cm"] < 0. for r in available)
    return result


def main(directory, out):
    belief_trial.stock(directory)
    from robot import blind_reference, guard_report, leg_trial, paired_report
    from robot.mat_replay import write
    from spider import landing

    for r in leg_trial.starts(directory):
        if math.hypot(float(r["dx"]), float(r["dy"])) <= landing.DISC + np.linalg.norm(landing.BELLY):
            raise ValueError("start within standing reach")
    measurements = guard_report.read(out / "reference.tsv")
    rows = [r for folder in paired_report.approaches(directory) for r in evaluate(folder, measurements)]
    nominal = [r for r in rows if r["clock"] == CLOCKS[0] and not r["shift"] and np.isinf(r["height"])]
    if len(nominal) != 121 or sum(r["seen"] for r in nominal) != 18:
        raise ValueError("incomplete decision log")
    chosen = [r for r in rows if r["selected"]]
    table = []
    for clock in CLOCKS:
        for shift in blind_reference.SHIFTS:
            for height in blind_reference.HEIGHTS:
                group = [r for r in chosen if (r["clock"], r["shift"], r["height"]) == (clock, shift, height)]
                table.append(dict(clock=clock, shift=shift, height=height, **summary(group)))
    for name, data in (("histories", rows), ("selected", chosen), ("summary", table)):
        write(out / f"{name}.tsv", data)
    for r in nominal:
        if r["selected"] or (r["excluded"] and not r["index"]):
            print(r["walk"], r["excluded"] or (r["time"], r["age"], r["last_cm"], r["measured_cm"]))
    print(table[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    main(args.directory, args.out)
