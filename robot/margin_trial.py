"""Exp373. Fit on even resets, calibrate on odd resets, never use approaches to set the cut."""
import argparse
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple

import numpy as np

from robot import floor_post as post, floor_post_report, guard_report, leg_reach as reach, motion_margin as margin
from robot.mat_replay import write


class Sample(NamedTuple):
    walk: str
    block: int
    dense: bool
    sites: np.ndarray
    truth: np.ndarray
    scores: np.ndarray


def split(row):
    walk = row["walk"]
    if row["group"] == "reset" and walk.startswith("reset"):
        return "calibrate" if int(walk[5:].removesuffix("b")) % 2 else "fit"
    if row["group"] == "approach" and walk[0] in "ab" and walk[1:].isdigit():
        return "test"
    raise ValueError(f"unexpected recording {walk}")


def windows(root, subset):
    folder = root / "exp372"
    rows = guard_report.read(folder / "coverage.tsv")
    if len(rows) != 26 or len({r["walk"] for r in rows}) != len(rows):
        raise ValueError("missing or repeated recording")
    for row in rows:
        if split(row) not in subset:
            continue
        cases = list(floor_post_report.blocks(root, folder, row))
        if len(cases) != int(row["used"]) or sum(gap <= .1671 for _, gap, *_ in cases) != int(row["dense"]):
            raise ValueError("changed phone coverage")
        for case in cases:
            yield row["walk"], *case


def fit(root):
    residuals = defaultdict(list)
    for walk, _, _, phone, simulated, _ in windows(root, {"fit"}):
        residuals[walk].append(margin.error(phone[0], simulated))
    if len(residuals) < 5:
        raise ValueError("not enough walks for the motion error")
    return margin.moment([np.array(errors) for errors in residuals.values()])


def eligible(angles):
    initial = [post.gaps(reach.links(read[:1]), np.zeros((1, 3)))[0] for read, _ in angles.values()]
    return np.flatnonzero(np.min(initial, axis=0) > post.BUFFER + post.EPS)


def samples(case, moments, *, nominal=False, audit=None):
    walk, block, gap, phone, simulated, angles = case
    sites = eligible(angles)
    for clock, (read, gait) in angles.items():
        if nominal and clock != "held":
            continue
        forecast = margin.forecast(gait, simulated, moments)
        if audit is not None:
            from robot import margin_audit
            clear = margin_audit.perturb(gait, simulated, moments, forecast)
            audit.append(dict(walk=walk, block=block, clock=clock, clear=clear))
        scores = forecast.min(axis=0)[sites]
        shape = reach.links(read)
        for shift, original in zip(post.SHIFTS, phone, strict=True):
            for scale in post.SCALES:
                if nominal and (shift or scale != 1.):
                    continue
                path = original.copy()
                path[:, :2] *= scale
                truth = post.gaps(shape, path).min(axis=0)[sites]
                yield (clock, shift, scale), Sample(walk, block, gap <= .1671, sites, truth, scores)


def by_walk(batch):
    grouped = defaultdict(list)
    for row in batch:
        grouped[row.walk].append(row)
    return grouped


def positives(batch):
    result = {}
    for walk, rows in by_walk(batch).items():
        inside = np.concatenate([r.truth for r in rows]) <= post.EPS
        if inside.any() and not inside.all():
            result[walk] = np.concatenate([r.scores for r in rows])[inside]
    return result


def calibrate(root, moments, *, coverage=None):
    batch = [r for case in windows(root, {"calibrate"}) for _, r in samples(case, moments, nominal=True)]
    pos = positives(batch)
    if len(pos) < 5:
        raise ValueError("not enough walks with both classes")
    if coverage is not None:
        grouped = by_walk(batch)
        for r in guard_report.read(root / "exp372/coverage.tsv"):
            walk = r["walk"]
            part = split(r)
            row = dict(walk=walk, split=part, blocks=int(r["used"]), dense=int(r["dense"]),
                       positive=None, clear=None)
            if part == "calibrate":
                truth = np.concatenate([block.truth for block in grouped[walk]]) if grouped[walk] else np.empty(0)
                row.update(positive=int((truth <= post.EPS).sum()), clear=int((truth > post.EPS).sum()))
            coverage.append(row)
    cuts = []
    for omitted in ("none", *pos):
        use = [s for walk, s in pos.items() if walk != omitted]
        cut = margin.thresholds(use, .10)
        miss = np.mean([(s > cut).mean(axis=0) for s in use], axis=0)
        previous = np.mean([(s >= cut).mean(axis=0) for s in use], axis=0)
        if np.any(miss > .10 + 1e-12) or np.any((cut > 0.) & (previous <= .10 + 1e-12)):
            raise ValueError("not the smallest qualifying threshold")
        cuts.append(dict(omitted=omitted, walks=len(use), **dict(zip(margin.METHODS, cut, strict=True))))
    return cuts


def main(root, out):
    moments = fit(root)
    coverage = []
    cuts = calibrate(root, moments, coverage=coverage)
    out.mkdir(parents=True)
    np.save(out / "moment.npy", moments)
    write(out / "split.tsv", coverage)
    write(out / "limits.tsv", cuts)
    print(cuts[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    main(args.root, args.out)
