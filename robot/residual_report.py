"""Exp331. Apply three support checks to the same five views and score the selected complete motions."""
import argparse
from pathlib import Path

import numpy as np

from robot import bend_report, cause_report, menu_report, menu_trial, region_report, route_menu, wall_report
from robot.mat_replay import write

ARMS = (*menu_report.ARMS, *route_menu.CHECKS)


def decide(group, scan, costs):
    if costs is None:
        if scan is not None and scan.table is not None:
            raise ValueError("compared a non-straight departure")
        return dict.fromkeys(route_menu.CHECKS, "spread")
    np.testing.assert_array_equal(scan.table, costs)
    old = menu_report.choices(costs)
    for arm in ("spread", "regret"):
        row = group[arm]
        if menu_report.OFFSETS[old[arm]] != float(row["bend"]) or scan.goal != int(row["goal"]):
            raise ValueError(f"unreproduced {arm}")
    source = {}
    for arm, evidence in zip(route_menu.CHECKS, (costs[0], costs[1], scan.residual), strict=True):
        a = "regret" if evidence[old["regret"]] < evidence[old["spread"]] else "spread"
        if scan.choices[arm] != old[a]:
            raise ValueError("choice does not match the recorded costs")
        source[arm] = a
    return source


def replay(groups, path, menu):
    with np.load(menu / "costs.npz") as z:
        tables = dict(zip(z["names"], z["costs"], strict=True))
    with np.load(path) as z:
        records = dict(zip(z["keys"], zip(z["samples"], z["walls"], z["targets"], strict=True), strict=True))
        if len(records) != len(z["keys"]):
            raise ValueError("duplicate scan")
    for (condition, layout, seed), group in groups.items():
        key = f"{condition}-{layout}-{seed}"
        ref = group["simple"]
        scan = None
        if ref["bend"]:
            scan, bend = cause_report.replay(*records.pop(key), route_menu.Scan("residual", None))
            if scan.goal != int(ref["goal"]):
                raise ValueError("changed the aim")
        costs = tables.pop(key + ".npz") if menu_trial.eligible(group) else None
        source = decide(group, scan, costs)
        for arm, a in source.items():
            group[arm] = dict(group[a], arm=arm, selected=a)
        if scan is not None and bend != float(group["residual"]["bend"]):
            raise ValueError("selected a different motion")
        row = dict(condition=condition, layout=layout, seed=seed, walk=ref["walk"], goal=ref["goal"],
                   spread=group["spread"]["bend"], regret=group["regret"]["bend"], **source)
        row["removed_core"] = int(scan.omit[0].sum()) if costs is not None else None
        row["removed_union"] = int(scan.omit.any(axis=0).sum()) if costs is not None else None
        for j, a in enumerate(route_menu.CHECKS):
            row[f"delta_{a}"] = scan.delta[j] if costs is not None else None
        yield row
    if records or tables:
        raise ValueError("unused observation or cost table")


def adoption(batch, arm):
    changes = [g for g in batch if g["spread"]["bend"] != g["regret"]["bend"]]
    accepted = [g for g in changes if g[arm]["selected"] == "regret"]
    clean = [g for g in changes if int(g["spread"]["touch"]) and int(g["regret"]["clean"])]
    row = dict(disagreements=len(changes), accepted=len(accepted), rescues=len(clean),
               kept=sum(g[arm]["selected"] == "regret" for g in clean))
    # Inclusion probability for a uniform subset of the same size, conditional on these disagreements.
    p = len(accepted) / len(changes) if changes else 0.
    for metric in (*region_report.METRICS, "contact_s"):
        def gain(items):
            return sum(float(g["regret"][metric]) - float(g["spread"][metric]) for g in items)

        row[f"net_{metric}"] = gain(accepted)
        row[f"uniform_{metric}"] = p * gain(changes)
    return row


def report(prior, menu, out, audit):
    out.mkdir(parents=True, exist_ok=True)
    groups, _, _ = menu_report.recover(prior, menu, audit)
    path = out / "departures.npz"
    if audit:
        cause_report.extract(groups, prior, path)
    choices = list(replay(groups, path, menu))
    sets = wall_report.batches(groups)
    rows = [g[arm] for g in groups.values() for arm in ARMS]
    print(len(rows), "outcomes,", sum(r["removed_union"] is not None for r in choices), "tables reproduced")
    summary, pairs = bend_report.summarize(sets, ARMS)
    support = []
    for (condition, layout), batch in sets.items():
        for arm in route_menu.CHECKS:
            row = adoption(batch, arm)
            support.append(dict(condition=condition, layout=layout, arm=arm, **row))
            if condition.endswith("silent") and layout in ("ghost", "hidden", "shown-ghost"):
                print(condition, layout, arm, row["accepted"], "/", row["disagreements"],
                      row["kept"], "/", row["rescues"], *(round(row[f"net_{k}"], 2)
                                                         for k in (*region_report.METRICS, "contact_s")))
    intervals = wall_report.intervals(groups, base="spread", compare=route_menu.CHECKS, subsets=True)
    for name, data in (("choices", choices), ("returns", rows), ("support", support), ("summary", summary),
                       ("pairs", pairs), ("intervals", list(intervals))):
        write(out / f"{name}.tsv", data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prior", type=Path, help="exp326")
    parser.add_argument("menu", type=Path, help="exp329")
    parser.add_argument("out", type=Path)
    parser.add_argument("--audit", action="store_true", help="extract common scans and rescore source histories")
    args = parser.parse_args()
    report(args.prior, args.menu, args.out, args.audit)
