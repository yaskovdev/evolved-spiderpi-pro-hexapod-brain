"""Exp323. Audit routes against the common scan, split outcomes by the simulated fault for scoring only."""
import argparse
import math
from pathlib import Path

import numpy as np

from robot import bend_report, forecast_trial, guard_report, leg_report, path_correction, region_report
from robot import return_body, return_scan, visual_route, visual_trial
from robot.mat_replay import write
from spider import sonar_route


def departure(z, ref):
    reports, views = bend_report.history(z["simple_action"], z["simple_signal"], z["simple_decision"])
    samples = reports[-return_scan.BLOCK:]
    walls = views[-len(return_scan.LOOKS):, 4:11]
    x, y, yaw, _ = samples[-1]
    tx, ty = views[-1, 11:13]
    axis = yaw + math.atan2(ty, tx)
    distance = math.hypot(tx, ty)
    goal = int(ref["goal"])
    dx, dy = return_scan.GOALS[goal - 1] if goal else (0., 0.)
    shifted = axis + math.atan2(dy, distance + dx)
    echoes = sonar_route.arcs(samples, x, y, axis)[:, :2] @ path_correction.axes(shifted - axis)
    return samples, walls, shifted, math.hypot(distance + dx, dy), echoes, (axis, distance)


def audit(groups, out, prior):
    for (condition, layout, seed), group in groups.items():
        name = f"{condition}-{layout}-{seed}.npz"
        with np.load(prior / name) as old, np.load(out / name) as z:
            for field in old.files:
                if field.split("_", 1)[0] in visual_trial.CONTROLS:
                    np.testing.assert_array_equal(z[field], old[field], err_msg=f"{name} {field}")
            ref = group["simple"]
            if not ref["bend"] or float(ref["bend"]):
                continue
            samples, walls, axis, distance, echoes, _ = departure(z, ref)
            for arm in visual_route.ARMS:
                row = group[arm]
                cells = visual_route.grid(samples, walls, axis, arm == "memory")
                scores = visual_route.costs(distance, echoes, cells)
                np.testing.assert_array_equal(cells, z[arm + "_cells"])
                np.testing.assert_array_equal(scores, z[arm + "_costs"])
                selected = np.argmin(scores) if len(cells) else 0
                if sonar_route.OFFSETS[selected] != float(row["bend"]):
                    raise ValueError(f"wrong route: {name} {arm}")
                yield dict(condition=condition, layout=layout, seed=seed, walk=ref["walk"], arm=arm,
                           goal=ref["goal"], bend=row["bend"], cells=len(cells), older=(cells[:, 2] < 1.).sum(),
                           straight=scores[0], chosen=scores[selected],
                           **{f"offset_{b:.2f}": v for b, v in zip(sonar_route.OFFSETS, scores, strict=True)})


def batches(groups):
    sets = {}
    for (condition, layout, _), group in groups.items():
        ref = group["simple"]
        for arm in visual_route.ARMS:
            row = group[arm]
            eligible = bool(ref["bend"]) and float(ref["bend"]) == 0.
            changed = row["bend"] != ref["bend"]
            if int(row["eligible"]) != eligible or (changed and not eligible) or changed != (row["selected"] == "visual"):
                raise ValueError("invalid visual choice")
            if not changed and any(row[k] != ref[k] for k in ("stop", "contact_s", "hit", "clean", "mat_cm")):
                raise ValueError("motion changed without a new route")
        sets.setdefault((condition, layout), []).append(group)
        if layout in return_body.TRANSFER:
            furniture = "hidden" if int(ref["hidden"]) else "shown"
            mat = "ghost" if int(ref["ghost"]) else "plain"
            for k in ("new", furniture, mat, f"{furniture}-{mat}"):
                sets.setdefault((condition, k), []).append(group)
    return sets


def report(out, prior, verify):
    rows = guard_report.read(out / "returns.tsv")
    groups = bend_report.index(rows, forecast_trial.batches, visual_trial.ARMS)
    bend_report.check(rows, prior, visual_trial.CONTROLS)
    sets = batches(groups)
    if verify:
        leg_report.audit(rows, out)
        write(out / "routes.tsv", list(audit(groups, out, prior)))
    summary, pairs = bend_report.summarize(sets, visual_trial.ARMS)
    for row in summary:
        condition, layout, arm = row["condition"], row["layout"], row["arm"]
        batch = sets[condition, layout]
        row["visual"] = sum(g[arm]["selected"] == "visual" for g in batch)
        if layout == "new" or arm in ("simple", *visual_route.ARMS):
            print(condition, layout, arm, row["touch"], row["hit"], row["clean"], row["visual"])
    write(out / "summary.tsv", summary)
    write(out / "pairs.tsv", pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("prior", type=Path, help="exp320")
    parser.add_argument("--audit", action="store_true", help="verify scored motions and recover visual choices")
    args = parser.parse_args()
    report(args.out, args.prior, args.audit)
