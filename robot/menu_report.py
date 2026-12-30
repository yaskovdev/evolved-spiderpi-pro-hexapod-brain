"""Exp329. Compare choices made from scans with complete paths, including paths no rule chose."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from robot import bend_report, guard_report, leg_report, menu_trial, region_report, return_causes
from robot import route_menu, visual_report, visual_route, wall_report, wall_trial
from robot.mat_replay import write
from spider import sonar_route

ARMS = (*wall_trial.ARMS, *route_menu.ARMS)
OFFSETS = sonar_route.OFFSETS


def choices(costs):
    if costs.shape != (10, len(OFFSETS)) or not np.isfinite(costs).all():
        raise ValueError("invalid cost table")
    first = int(costs[0].argmin())
    improves = costs[:, first] < costs[:, 0]
    return dict(simple=0, memory=first, centre=first if improves[:2].all() else 0,
                spread=first if improves.all() else 0, **route_menu.select(costs))


def check_history(prior, out, name, group, costs, extra):
    def trace(z, arm):
        return {k: z[f"{arm}_{k}"] for k in ("q", "action", "signal", "decision")}

    with np.load(prior / name) as z:
        ref = trace(z, "simple")
        wall_report.decision(group, {"simple": ref})
        menu_trial.match(ref, trace(z, "memory"))
        samples, walls, axis, distance, echoes, centre = visual_report.departure(z, group["simple"])
        cells = visual_route.grid(samples, walls, axis, True)
        original = visual_route.costs(distance, echoes, cells)
        _, table = return_causes.table(samples, walls, axis, distance, echoes, original, centre=centre)
        np.testing.assert_array_equal(costs, table, err_msg=name)
    if extra:
        with np.load(out / name) as z:
            for row in extra:
                menu_trial.match(ref, trace(z, row["arm"]))


def expand(group, costs, extra, full):
    ref = group["simple"]
    if costs is None:
        if extra or any(group[k]["bend"] != ref["bend"] for k in ("memory", "centre", "spread")):
            raise ValueError("changed an ineligible route")
        for arm in route_menu.ARMS:
            group[arm] = dict(ref, arm=arm, selected="simple")
        return {}

    selected = choices(costs)
    for arm in ("simple", "memory", "centre", "spread"):
        if OFFSETS[selected[arm]] != float(group[arm]["bend"]) or group[arm]["goal"] != ref["goal"]:
            raise ValueError(f"failed to reconstruct {arm}")
    paths = {0: ref}
    if selected["memory"]:
        paths[selected["memory"]] = group["memory"]
    for row in extra:
        index = OFFSETS.index(float(row["bend"]))
        if index in paths or row["arm"] != f"path{index}":
            raise ValueError("duplicate or mislabelled detour")
        for k in ("walk", "goal", "scan_s", "used", "gap", "intrusion_cm", "distance", "heading", "offset",
                  "hidden", "ghost", "floor", "echo"):
            if row[k] != ref[k]:
                raise ValueError(f"different {k} on the same approach")
        paths[index] = row
    required = set(range(len(OFFSETS))) if full else set(selected.values())
    if paths.keys() != required:
        raise ValueError("wrong set of alternatives")
    for arm in route_menu.ARMS:
        source = paths[selected[arm]]
        group[arm] = dict(source, arm=arm, selected=source["arm"])
    return paths


def opportunities(groups, prior, out, additions, verify):
    branches = defaultdict(list)
    for row in additions:
        branches[region_report.key(row)].append(row)
    with np.load(out / "costs.npz") as saved:
        tables = dict(zip(saved["names"], saved["costs"], strict=True))
        if len(tables) != len(saved["names"]):
            raise ValueError("duplicate cost table")
    for key, group in groups.items():
        c, layout, seed = key
        name = f"{c}-{layout}-{seed}.npz"
        full = c.endswith("-silent-shown-ghost")
        costs = tables.pop(name) if menu_trial.eligible(group) else None
        extra = branches.pop(key, [])
        if verify and costs is not None:
            check_history(prior, out, name, group, costs, extra)
        paths = expand(group, costs, extra, full)
        if not full:
            continue
        clean = sorted(i for i, r in paths.items() if int(r["clean"]))
        old = any(int(group[a]["clean"]) for a in ("simple", "memory"))
        yield dict(condition=c, layout=layout, seed=seed, walk=group["simple"]["walk"], paths=len(paths),
                   clean_indices=",".join(map(str, clean)), spread_touch=group["spread"]["touch"],
                   any_clean=int(bool(clean) or old), outside=int(bool(clean) and not old),
                   **{a: group[a]["clean"] for a in ("simple", "memory", "spread", *route_menu.ARMS)})
    if branches or tables:
        raise ValueError("unmatched alternatives or scans")


def recover(prior, out, verify):
    controls = guard_report.read(prior / "returns.tsv")
    groups = bend_report.index(controls, wall_trial.batches, wall_trial.ARMS)
    additions = guard_report.read(out / "paths.tsv")
    if verify:
        leg_report.audit(controls, prior)
        leg_report.audit(additions, out)
    counterfactuals = list(opportunities(groups, prior, out, additions, verify))
    return groups, counterfactuals, len(additions)


def report(prior, out, verify):
    groups, counterfactuals, count = recover(prior, out, verify)
    sets = wall_report.batches(groups)
    rows = [g[a] for g in groups.values() for a in ARMS]
    print(len(rows), "policy outcomes,", count, "new motions,", len(counterfactuals), "diagnostic starts")
    summary, pairs = bend_report.summarize(sets, ARMS)
    for row in summary:
        c, layout, arm = row["condition"], row["layout"], row["arm"]
        row["changed"] = sum(g[arm]["bend"] != g["simple"]["bend"] for g in sets[c, layout])
        if arm in ("simple", "centre", "spread", *route_menu.ARMS) and layout in ("all", "ghost"):
            print(c, layout, arm, *(row[k] for k in ("touch", "hit", "clean", "changed")))
    intervals = wall_report.intervals(groups, base="spread", compare=route_menu.ARMS, subsets=True)
    for name, table in (("returns", rows), ("opportunities", counterfactuals), ("summary", summary),
                        ("pairs", pairs), ("intervals", list(intervals))):
        write(out / f"{name}.tsv", table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prior", type=Path, help="exp326")
    parser.add_argument("out", type=Path)
    parser.add_argument("--audit", action="store_true", help="rescore old and new motions and recover costs from scans")
    args = parser.parse_args()
    report(args.prior, args.out, args.audit)
