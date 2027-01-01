"""Exp325. Replay the decisions from common observations, then score the corresponding complete walks."""
import argparse
import math
from pathlib import Path

import numpy as np

from robot import bend_report, forecast_trial, guard_report, leg_report, leg_trial, region_report, return_causes
from robot import return_scan, visual_report, visual_trial
from robot.mat_replay import write
from spider import sonar_route

ARMS = (*visual_trial.ARMS, *return_causes.ARMS)


def extract(groups, prior, path):
    keys, samples, walls, targets = [], [], [], []
    for (condition, layout, seed), group in groups.items():
        name = f"{condition}-{layout}-{seed}"
        with np.load(prior / f"{name}.npz") as z:
            a, b = [{k: z[f"{arm}_{k}"] for k in ("action", "signal", "decision", "q", "touch", "belly", "initial")}
                    for arm in ("simple", "memory")]
            end = leg_trial.match(a, b)
            if group["simple"]["bend"] == group["memory"]["bend"]:
                for field in a:
                    np.testing.assert_array_equal(a[field], b[field], err_msg=f"{name} {field}")
            if not group["simple"]["bend"]:
                continue
            reports, views = bend_report.history(a["action"], a["signal"], a["decision"])
            other = bend_report.history(b["action"], b["signal"], b["decision"])
            if end < views[-1, 0]:
                raise ValueError(f"different commands before departure: {name}")
            for x, y in zip((reports, views), other, strict=True):
                np.testing.assert_array_equal(x, y, err_msg=name)
            keys.append(name)
            samples.append(reports[-return_scan.BLOCK:])
            walls.append(views[-len(return_scan.LOOKS):, 4:11])
            targets.append(views[-1, 11:13])
    np.savez_compressed(path, keys=keys, samples=samples, walls=walls, targets=targets)


def replay(samples, walls, target, scan=None, *, echoes=None):
    if scan is None:
        scan = return_causes.Scan("spread", None)
    scan.buffer = samples
    scan.walls.extend(walls)
    x, y, yaw, _ = samples[-1]
    scan.axis[0] = yaw + math.atan2(target[1], target[0])
    scan.distance[0] = math.hypot(*target)
    points = scan.route_points(0, x, y) if echoes is None else scan.route_points(0, x, y, echoes=echoes)
    bend = scan.choose(0, points)
    return scan, bend


def choose(groups, prior, path):
    saved = {region_report.key(r): r for r in guard_report.read(prior / "routes.tsv") if r["arm"] == "memory"}
    keys = [k for k, g in groups.items() if g["simple"]["bend"]]
    with np.load(path) as z:
        np.testing.assert_array_equal(z["keys"], [f"{c}-{layout}-{seed}" for c, layout, seed in keys])
        scans = {key: replay(s, w, t) for key, s, w, t in zip(keys, z["samples"], z["walls"], z["targets"],
                                                               strict=True)}
    choices, comparisons = [], []
    for key, group in groups.items():
        ref, memory = group["simple"], group["memory"]
        identity = dict(zip(("condition", "layout", "seed"), key, strict=True), walk=ref["walk"])
        selected = dict.fromkeys(return_causes.ARMS, "simple")
        if key in scans:
            scan, bend = scans[key]
            if scan.goal != int(ref["goal"]) or memory["goal"] != ref["goal"]:
                raise ValueError(f"changed goal: {key}")
            if len(scan.costs):
                row = saved.pop(key)
                expected = [float(row[f"offset_{b:.2f}"]) for b in sonar_route.OFFSETS]
                np.testing.assert_array_equal(scan.costs, expected, err_msg=str(key))
                if float(ref["bend"]) or (scan.proposal or 0.) != float(memory["bend"]):
                    raise ValueError(f"unreproduced Memory: {key}")
                if scan.proposal:
                    for shift, mask, costs in zip(return_causes.SHIFTS, scan.omit, scan.comparison, strict=True):
                        comparisons.append(dict(**identity, along=shift[0], across=shift[1], removed=mask.sum(),
                                                straight=costs[0], detour=costs[1], delta=costs[1] - costs[0]))
                    selected.update({arm: "memory" for arm, keep in scan.keep.items() if keep})
            if bend != float(group[selected["spread"]]["bend"]):
                raise ValueError(f"unmatched departure: {key}")
        choices.append(dict(**identity, goal=ref["goal"], simple=ref["bend"], memory=memory["bend"], **selected))
    if saved:
        raise ValueError("unused original decisions")
    print(len(scans), "departures,", sum(bool(len(s.costs)) for s, _ in scans.values()), "cost vectors checked")
    return choices, comparisons


def score(groups, choices):
    for row in choices:
        group = groups[region_report.key(row)]
        if any(int(group["still"][k]) for k in region_report.METRICS):
            raise ValueError("nonzero standing outcome")
        for arm in return_causes.ARMS:
            group[arm] = group[row[arm]]
    sets = visual_report.batches(groups)
    summary, pairs = bend_report.summarize(sets, ARMS)
    for row in summary:
        condition, layout, arm = row["condition"], row["layout"], row["arm"]
        batch = sets[condition, layout]
        row["visual"] = sum(g[arm]["selected"] == "visual" for g in batch)
        if layout == "new" and arm in ("simple", "memory", *return_causes.ARMS):
            print(condition, arm, row["touch"], row["hit"], row["clean"], row["visual"])
    return summary, pairs


def report(prior, out, audit):
    out.mkdir(parents=True, exist_ok=True)
    rows = guard_report.read(prior / "returns.tsv")
    groups = bend_report.index(rows, forecast_trial.batches, visual_trial.ARMS)
    path = out / "departures.npz"
    if audit:
        extract(groups, prior, path)
    choices, comparisons = choose(groups, prior, path)
    if audit:
        leg_report.audit(rows, prior)
    summary, pairs = score(groups, choices)
    for table, data in (("choices", choices), ("comparisons", comparisons), ("summary", summary), ("pairs", pairs)):
        write(out / f"{table}.tsv", data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prior", type=Path, help="exp323")
    parser.add_argument("out", type=Path)
    parser.add_argument("--audit", action="store_true", help="check the histories and extract departure observations")
    args = parser.parse_args()
    report(args.prior, args.out, args.audit)
