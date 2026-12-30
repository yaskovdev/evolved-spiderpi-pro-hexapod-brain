"""Exp326. Check which channel changed and compare whole paired approaches, clustered by draw."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from robot import bend_report, cause_report, echo_clock, guard_report, leg_report, region_report, return_scan
from robot import wall_trial as trial
from robot.mat_replay import write


def prefix(a, b, echo):
    """At the first different command the observations can already differ, but only on the selected channel."""
    x, y = a["action"], b["action"]
    n = min(len(x), len(y))
    different = np.flatnonzero((x[:n, :3] != y[:n, :3]).any(axis=1))
    end = int(different[0]) if len(different) else n
    np.testing.assert_array_equal(a["q"][:end + 1], b["q"][:end + 1])
    k = end // echo_clock.EVERY + 1
    sx, sy = a["signal"][:k], b["signal"][:k]
    dx, dy = [z["decision"][z["decision"][:, 0] <= end] for z in (a, b)]
    if echo:
        np.testing.assert_array_equal(sx[:, [0, 1, 2, 5]], sy[:, [0, 1, 2, 5]])
        # A short echo may stop the robot before the camera is read at the very same tick.
        if len(dx) != len(dy):
            longer = dx if len(dx) > len(dy) else dy
            if abs(len(dx) - len(dy)) != 1 or longer[-1, 0] != end:
                raise ValueError("lost a view before changing command")
        m = min(len(dx), len(dy))
        np.testing.assert_array_equal(dx[:m, :11], dy[:m, :11])
        seen = np.flatnonzero(sx[:, 3] != sy[:, 3]) * echo_clock.EVERY
    else:
        np.testing.assert_array_equal(sx, sy)
        np.testing.assert_array_equal(dx[:, :4], dy[:, :4])
        seen = dx[(dx[:, 4:11] != dy[:, 4:11]).any(axis=1), 0]
    changed = bool(len(different) or len(x) != len(y))
    if changed and not len(seen):
        raise ValueError("changed action without a changed report")
    return dict(first_read=int(seen[0]) if len(seen) else None, first_action=end if changed else None)


def decision(group, traces):
    row = group["simple"]
    if not row["bend"]:
        return
    z = traces["simple"]
    reports, views = bend_report.history(z["action"], z["signal"], z["decision"])
    scan, bend = cause_report.replay(reports[-return_scan.BLOCK:], views[-len(return_scan.LOOKS):, 4:11],
                                     views[-1, 11:13])
    if scan.goal != int(row["goal"]) or bend != float(group["spread"]["bend"]):
        raise ValueError("unreproduced goal or route")
    if (scan.proposal or float(row["bend"])) != float(group["memory"]["bend"]):
        raise ValueError("unreproduced Memory")
    for arm, keep in scan.keep.items():
        if keep != (group[arm]["selected"] == "memory"):
            raise ValueError(f"unreproduced {arm}")


def audit(groups, out):
    for layout in trial.LAYOUTS:
        seeds = sorted({seed for _, name, seed in groups if name == layout})
        for seed in seeds:
            for floor in trial.FLOORS:
                scans = {}
                for factors in product(*trial.FACTORS[1:]):
                    condition = "-".join((floor, *factors))
                    with np.load(out / f"{condition}-{layout}-{seed}.npz") as z:
                        scans[factors] = {arm: {k: z[f"{arm}_{k}"] for k in ("action", "decision", "signal", "q")}
                                          for arm in trial.ARMS}
                    decision(groups[condition, layout, seed], scans[factors])
                for factors, traces in scans.items():
                    for i, (low, high) in enumerate(trial.FACTORS[1:]):
                        if factors[i] != low:
                            continue
                        other = scans[(*factors[:i], high, *factors[i + 1:])]
                        for arm in trial.ARMS:
                            check = prefix(traces[arm], other[arm], i == 0)
                            yield dict(condition="-".join((floor, *factors)), layout=layout, seed=seed,
                                       switch=high, arm=arm, **check)


def batches(groups):
    sets = {}
    for (condition, layout, seed), group in groups.items():
        floor, echo, camera, disc = condition.split("-")
        ref = groups["drag-ordinary-shown-plain", layout, seed]["simple"]
        for arm, r in group.items():
            if any(r[k] != ref[k] for k in ("walk", "heading", "distance", "offset")):
                raise ValueError("unmatched physical start")
            if (r["floor"], r["echo"], int(r["hidden"]), int(r["ghost"])) != (
                    floor, echo, int(camera == "hidden"), int(disc == "ghost")):
                raise ValueError("inconsistent switch")
            if arm == "still" and (int(r["touch"]) or float(r["loaded"])):
                raise ValueError("nonzero standing outcome")
            if arm in ("centre", "spread"):
                source = group[r["selected"]]
                if any(r[k] != source[k] for k in r if k not in ("arm", "selected")):
                    raise ValueError("not the selected motion")
        for section in ("all", layout, camera, disc, f"{camera}-{disc}"):
            sets.setdefault((f"{floor}-{echo}", section), []).append(group)
    return sets


def differences(groups, floor, echo, *, base="simple", compare=("memory", "centre", "spread"), subsets=False):
    """Keep the two matched interventions inside each draw. Never bootstrap their four cells separately."""
    draws = sorted({(layout, seed) for _, layout, seed in groups})
    metrics = (*region_report.METRICS, "contact_s")

    def outcomes(layout, seed, camera, disc, arm):
        row = groups[f"{floor}-{echo}-{camera}-{disc}", layout, seed][arm]
        return [float(row[k]) for k in metrics]

    scores = {arm: np.array([[[outcomes(layout, seed, camera, disc, arm) for disc in trial.FACTORS[3]]
                              for camera in trial.FACTORS[2]] for layout, seed in draws])
              for arm in next(iter(groups.values()))}
    for arm, values in scores.items():
        yield "ghost-plain", arm, values[:, :, 1] - values[:, :, 0]
        yield "hidden-shown", arm, values[:, 1] - values[:, 0]
        if arm in compare:
            delta = values - scores[base]
            yield f"vs-{base}", arm, delta.reshape(len(draws), 4, len(metrics))
            if subsets:
                yield f"vs-{base}-ghost", arm, delta[:, :, 1]
                yield f"vs-{base}-plain", arm, delta[:, :, 0]
                yield f"vs-{base}-hidden", arm, delta[:, 1]


def intervals(groups, **comparison):
    rng = np.random.default_rng(326)
    weights = rng.multinomial(trial.COUNT, np.full(trial.COUNT, 1. / trial.COUNT), (10000, len(trial.LAYOUTS)))
    weights = weights.reshape(len(weights), -1)
    for floor, echo in product(trial.FLOORS, trial.ECHOES):
        for change, arm, delta in differences(groups, floor, echo, **comparison):
            total = delta.sum(axis=1)
            low, high = np.percentile(weights @ total, [2.5, 97.5], axis=0)
            for k, metric in enumerate((*region_report.METRICS, "contact_s")):
                diff = delta[:, :, k]
                yield dict(floor=floor, echo=echo, change=change, arm=arm, metric=metric, n=diff.size,
                           draws=len(total), increased=(diff > 0).sum(), decreased=(diff < 0).sum(),
                           net=total[:, k].sum(), low=low[k], high=high[k])


def report(out, verify):
    rows = guard_report.read(out / "returns.tsv")
    groups = bend_report.index(rows, trial.batches, trial.ARMS)
    sets = batches(groups)
    if verify:
        leg_report.audit(rows, out)
        checks = list(audit(groups, out))
        print(len(rows), "motion histories and", len(checks), "paired interventions checked")
        write(out / "switches.tsv", checks)
    summary, pairs = bend_report.summarize(sets, trial.ARMS)
    for r in summary:
        arm = r["arm"]
        batch = sets[r["condition"], r["layout"]]
        r["visual"] = sum(g[arm]["selected"] == "memory" for g in batch)
        if r["layout"] == "all" and arm in ("simple", "memory", "centre", "spread"):
            print(*(r[k] for k in ("condition", "arm", "touch", "hit", "clean", "visual")))
    write(out / "summary.tsv", summary)
    write(out / "pairs.tsv", pairs)
    write(out / "intervals.tsv", list(intervals(groups)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--audit", action="store_true", help="check sensor pairs, reproduce choices and rescore walks")
    args = parser.parse_args()
    report(args.out, args.audit)
