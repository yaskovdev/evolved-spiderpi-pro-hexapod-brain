"""Exp386. Test the fitted response on the same views and stationary post sites as before."""
import argparse
from pathlib import Path

import numpy as np

from robot import floor_post as post, floor_post_report as posts, guard_report, leg_reach as reach
from robot import motion_replay, side_view
from robot.mat_replay import write


def views(root, out):
    for group, walk, _, _, data in motion_replay.recordings(root / "exp297", root / "exp309"):
        with np.load(root / f"exp372/{walk}.npz") as old, np.load(out / f"{walk}.npz") as new:
            current, fit = old["gait"], new["poses"]
        for start, kind, gap, side, phone in side_view.windows(data["track"], data["command"]):
            key = dict(group=group, walk=walk, start=start, kind=kind, gap=gap)
            sl = slice(start * reach.HZ, start * reach.HZ + phone.shape[1])
            paths = dict(still=np.zeros_like(phone[0]), gait=post.relative(current[sl]), fit=post.relative(fit[sl]))
            yield from side_view.compare(key, side, phone, paths)


def blocks(root, out, row):
    with np.load(out / f"{row['walk']}.npz") as z:
        fit = reach.reconstruct(reach.readings(z["gait"]))
        path = z["poses"]
    for index, gap, phone, current, angles in posts.blocks(root, root / "exp372", row):
        a = index * reach.HZ
        sel = slice(a, a + reach.HZ)
        fitted = post.relative(path[a + 1:a + 1 + reach.HZ])
        shapes = {clock: (read, gait, fit[clock][sel]) for clock, (read, gait) in angles.items()}
        yield index, gap, phone, current, fitted, shapes


def forecasts(phone, current, fitted, shapes):
    measured = {k: reach.links(v[0]) for k, v in shapes.items()}
    first = {k: post.gaps((s[:1], r), current[:1])[0] for k, (s, r) in measured.items()}
    eligible = np.minimum(first["held"], first["middle"]) > post.BUFFER + post.EPS
    for clock, (_, gait, fit) in shapes.items():
        forecasts = dict(still=first[clock], gait=post.gaps(reach.links(gait), current).min(axis=0),
                         fit=post.gaps(reach.links(fit), fitted).min(axis=0))
        for shift, positions in zip(post.SHIFTS, phone, strict=True):
            for scale in post.SCALES:
                truth = post.gaps(measured[clock], positions * (scale, scale, 1.)).min(axis=0)
                for name, estimate in forecasts.items():
                    yield dict(clock=clock, shift=shift, scale=scale, method=name,
                               **posts.score(eligible, truth, estimate))


def fixed_posts(root, out):
    for row in guard_report.read(root / "exp372/coverage.tsv"):
        for index, gap, *case in blocks(root, out, row):
            for result in forecasts(*case):
                yield dict(group=row["group"], walk=row["walk"], block=index, max_gap=gap, **result)


def check(summary, reference, keys, fields):
    def key(r):
        return tuple(str(r[k]) for k in keys)

    old = {key(r): r for r in guard_report.read(reference) if r["method"] in ("still", "gait")}
    for row in summary:
        if row["method"] != "fit":
            previous = old.pop(key(row))
            for field in fields:
                np.testing.assert_allclose(row[field], float(previous[field]), atol=1.e-8, rtol=0.)
    if old:
        raise ValueError(f"lost cases from {reference}")


def main(root, out):
    groups = ("group", "sample", "method", "shift", "scale")
    for name, source, evaluator, summarize, extra, fields in (
            ("views", "exp385", views, side_view.summarize, "kind", ("windows", "lateral_mm", "point_mm")),
            ("posts", "exp372", fixed_posts, posts.summarize, "clock",
             ("blocks", "positive", "clear", "miss", "wide", "false", "balanced"))):
        details = list(evaluator(root, out))
        walks, summary = summarize(details)
        check(summary, root / source / "summary.tsv", (*groups, extra), fields)
        for suffix, table in (("-details", details), ("-walks", walks), ("", summary)):
            write(out / f"{name}{suffix}.tsv", table)
        print(name, len(details), "cases,", len(summary), "summaries")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    main(args.root, args.out)
