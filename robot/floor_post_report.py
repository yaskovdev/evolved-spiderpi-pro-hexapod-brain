"""Exp372. Pair first intersections over one second, with the post fixed to the floor."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from robot import floor_post as post, floor_post_audit, gait_envelope, guard_report, leg_reach as reach
from robot.mat_replay import write
from spider import model


def score(eligible, reference, forecast):
    inside = eligible & (reference <= post.EPS)
    free = eligible & ~inside
    miss = inside & (forecast > post.EPS)
    false = free & (forecast <= post.EPS)
    wide = forecast > post.BUFFER + post.EPS
    i = int(np.argmax(np.where(miss, forecast, -np.inf))) if miss.any() else None
    j = int(np.argmax(np.where(false, reference, -np.inf))) if false.any() else None
    return dict(positive=int(inside.sum()), clear=int(free.sum()), miss=int(miss.sum()), false=int(false.sum()),
                wide=int((inside & wide).sum()), blocked=int((free & ~wide).sum()), post=i,
                gap_mm=0. if i is None else 1000 * forecast[i], spurious=j,
                clear_mm=0. if j is None else 1000 * reference[j])


def blocks(root, out, row):
    walk = row["walk"]
    with np.load(root / f"exp371/{walk}.npz") as z:
        read = reach.reconstruct(z["read"])
        gait = reach.reconstruct(reach.readings(z["gait"]))
    with np.load(out / f"{walk}.npz") as z:
        path, track = z["gait"], z["track"]
    for index, gap, phone in post.windows(track, int(row["blocks"])):
        a = index * reach.HZ
        sel = slice(a, a + reach.HZ)
        # Exp371's reconstruction drops tick zero. The full path retains it.
        simulated = post.relative(path[a + 1:a + 1 + reach.HZ])
        angles = {clock: (read[clock][sel], gait[clock][sel]) for clock in read}
        yield index, gap, phone, simulated, angles


def evaluate(phone, simulated, angles, fixed, audit):
    stand, boxes = fixed
    stand_gap = post.gaps(stand, simulated).min(axis=0)
    parts_gap = post.parts(boxes, simulated).min(axis=0)
    measured = {clock: reach.links(read) for clock, (read, _) in angles.items()}
    first = {}
    for clock, (segments, radii) in measured.items():
        first[clock] = post.gaps((segments[:1], radii), simulated[:1])[0]
    eligible = np.minimum(first["held"], first["middle"]) > post.BUFFER + post.EPS
    for clock, (read, gait) in angles.items():
        shape = reach.links(gait)
        full = post.gaps(shape, simulated)
        base = post.gaps(measured[clock], simulated)
        if audit:
            floor_post_audit.check(gait, simulated, full)
            floor_post_audit.check(read, simulated, base)
        forecasts = dict(still=first[clock], stand=stand_gap, parts=parts_gap,
                         gait=full.min(axis=0), base=base.min(axis=0))
        for shift, original in zip(post.SHIFTS, phone, strict=True):
            for scale in post.SCALES:
                path = original.copy()
                path[:, :2] *= scale
                actual = post.gaps(measured[clock], path)
                np.testing.assert_allclose(actual[0], first[clock], atol=1e-12, rtol=0.)
                native = audit and not shift and scale == 1.
                if native:
                    floor_post_audit.check(read, path, actual)
                for name, poses in post.paths(simulated, path).items():
                    if name != "gait":
                        predicted = post.gaps(shape, poses)
                        if native:
                            floor_post_audit.check(gait, poses, predicted)
                        forecasts[name] = predicted.min(axis=0)
                truth = actual.min(axis=0)
                for method, forecast in forecasts.items():
                    yield dict(clock=clock, shift=shift, scale=scale, method=method,
                               **score(eligible, truth, forecast))


def totals(items):
    keys = ("positive", "clear", "miss", "false", "wide", "blocked")
    return {k: sum(r[k] for r in items) for k in keys}


def summarize(rows):
    walks, groups = [], defaultdict(list)
    by_walk = defaultdict(list)
    for r in rows:
        for sample in ("all", "dense") if r["max_gap"] <= .1671 else ("all",):
            key = (r["group"], sample, r["clock"], r["shift"], r["scale"], r["method"])
            by_walk[key, r["walk"]].append(r)
    for (key, walk), items in by_walk.items():
        row = dict(zip(("group", "sample", "clock", "shift", "scale", "method"), key, strict=True))
        row.update(walk=walk, blocks=len(items), **totals(items), worst_mm=max(r["gap_mm"] for r in items))
        for k in ("miss", "false", "wide", "blocked"):
            n = row["positive" if k in ("miss", "wide") else "clear"]
            row[k + "_pct"] = 100 * row[k] / n if n else np.nan
        row["balanced"] = .5 * (row["miss_pct"] + row["false_pct"])
        walks.append(row)
        groups[key].append(row)
    summary = []
    for key, items in groups.items():
        complete = [r for r in items if np.isfinite(r["balanced"])]
        rates = {k: np.mean([r[k] for r in complete]) if complete else np.nan
                 for k in ("miss_pct", "false_pct", "balanced", "wide_pct", "blocked_pct")}
        row = dict(zip(("group", "sample", "clock", "shift", "scale", "method"), key, strict=True))
        summary.append(dict(**row, walks=len(items), complete=len(complete), blocks=sum(r["blocks"] for r in items),
                            **totals(items), **rates, worst_mm=max(r["worst_mm"] for r in items)))
    return walks, summary


def main(root, out, audit):
    with np.load(root / "exp352/calibration.npz") as z:
        np.testing.assert_array_equal(z["names"], gait_envelope.NAMES)
        fixed = reach.links(np.ravel(model.stand_pose())[None]), z["boxes"][3:]
    coverage = guard_report.read(out / "coverage.tsv")
    if len(coverage) != 26 or len({r["walk"] for r in coverage}) != 26:
        raise ValueError("missing or duplicate walk")
    rows = []
    for row in coverage:
        cases = list(blocks(root, out, row))
        if len(cases) != int(row["used"]) or sum(c[1] <= .1671 for c in cases) != int(row["dense"]):
            raise ValueError("different phone coverage")
        for index, gap, phone, simulated, angles in cases:
            data = list(evaluate(phone, simulated, angles, fixed, audit))
            if len(data) != 96 or len({r["positive"] + r["clear"] for r in data}) != 1:
                raise ValueError("unpaired probe comparison")
            rows.extend(dict(group=row["group"], walk=row["walk"], block=index, max_gap=gap, **r) for r in data)
        print(row["walk"], len(cases), "blocks", flush=True)
    walks, summary = summarize(rows)
    for name, data in (("blocks", rows), ("walks", walks), ("summary", summary)):
        write(out / f"{name}.tsv", data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    main(args.root, args.out, args.audit)
