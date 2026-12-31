"""Exp371. Score wall reach and thin-post intersections separately on ticks and one-second unions."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from robot import guard_report, leg_reach as reach, reach_audit
from robot.mat_replay import write


def compare(reference, estimate):
    wall, gap = reference
    predicted, forecast = estimate
    forecast = np.broadcast_to(forecast, gap.shape)
    error = 1000 * (wall - predicted)
    inside, warning = gap <= 1e-12, forecast <= 1e-12
    missed = inside & ~warning
    false = ~inside & warning
    rows = []
    for i in range(len(error)):
        worst = int(np.argmax(error[i]))
        post = int(np.argmax(np.where(missed[i], forecast[i], -np.inf)))
        rows.append(dict(mae=np.abs(error[i]).mean(), short=max(0., error[i, worst]),
                         excess=max(0., -error[i].min()), normal=worst * 5, positive=int(inside[i].sum()),
                         miss=int(missed[i].sum()), false=int(false[i].sum()),
                         wide=int((missed[i] & (forecast[i] > .02)).sum()),
                         post=post if missed[i].any() else None,
                         gap=1000 * forecast[i, post] if missed[i].any() else 0.))
    return rows


def rates(rows):
    counts = {k: sum(r[k] for r in rows) for k in ("positive", "miss", "false", "wide")}
    miss = counts["miss"] / counts["positive"]
    false = counts["false"] / (len(rows) * len(reach.POSTS) - counts["positive"])
    return dict(**counts, mae=np.mean([r["mae"] for r in rows]), miss_pct=100 * miss, false_pct=100 * false,
                balanced=50 * (miss + false))


def evaluate(data, fixed, audit):
    recon = {k: reach.reconstruct(data["read"] if k == "read" else reach.readings(data[k]))
             for k in ("read", "gait", "motors")}
    n = len(recon["read"]["held"])
    exact = reach.probes(data["gait"][1:n + 1])
    for clock in recon["read"]:
        shapes = {}
        for k, poses in recon.items():
            angles = poses[clock]
            shapes[k] = reach.probes(angles)
            if audit:
                reach_audit.check(angles, shapes[k])
        reference = shapes.pop("read")
        for unit, combine in (("tick", lambda x: x), ("block", reach.blocks)):
            truth = combine(reference)
            for method, shape in {**fixed, **shapes}.items():
                yield clock, unit, method, compare(truth, combine(shape))
            yield clock, unit, "clock", compare(combine(exact), combine(shapes["gait"]))


def main(root, out, audit):
    fixed = reach.fixed(root / "exp352/calibration.npz")
    all_rows, walks, totals = [], [], []
    groups = defaultdict(list)
    per_walk = defaultdict(list)
    coverage = guard_report.read(out / "coverage.tsv")
    if len({r["walk"] for r in coverage}) != len(coverage) or len(coverage) != 26:
        raise ValueError("incomplete walk list")
    for r in coverage:
        walk = r["walk"]
        with np.load(out / f"{walk}.npz") as z:
            data = dict(z)
        for clock, unit, method, rows in evaluate(data, fixed, audit):
            if len(rows) != int(r["blocks"]) * (reach.HZ if unit == "tick" else 1):
                raise ValueError("unpaired comparison")
            key = dict(group=r["group"], clock=clock, unit=unit, method=method)
            settings = tuple(key.items())
            groups[settings].extend(rows)
            detail = dict(**key, walk=walk, times=len(rows), **rates(rows))
            walks.append(detail)
            per_walk[settings].append(detail)
            all_rows.extend(dict(**key, walk=walk, index=i, **item) for i, item in enumerate(rows))
    for settings, rows in groups.items():
        items = per_walk[settings]
        means = {k: np.mean([r[k] for r in items]) for k in ("mae", "miss_pct", "false_pct", "balanced")}
        counts = {k: sum(r[k] for r in items) for k in ("positive", "miss", "false", "wide")}
        tails = {k + "95": np.percentile([r[k] for r in rows], 95) for k in ("short", "excess")}
        total = dict(settings, walks=len(items), times=len(rows), **means, **tails, **counts,
                     worst_gap=max(r["gap"] for r in rows))
        totals.append(total)
        if total["unit"] == "block":
            print(*dict(settings).values(), *(round(x, 3) for x in (*means.values(), *tails.values())), counts["wide"])
    write(out / "probes.tsv", all_rows)
    write(out / "walks.tsv", walks)
    write(out / "summary.tsv", totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    main(args.root, args.out, args.audit)
