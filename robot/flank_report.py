"""Exp383. Separate the effect of a real obstruction from extra sector reports on the same draw."""
import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path

from robot import decoy_report, flank_audit, flank_trial as trial, frozen_sweep_report, leg_trial

METRICS = (*frozen_sweep_report.METRICS, "gate", "flank", "wall", "near", "timeout")
PAIRED = ("two_clean", "two_hit", "two_load", "either_touch")
CONTRASTS = tuple(product(trial.METHODS, (*trial.early_trial.prior.CONTROLS, *trial.WIDE)))


def score(row):
    obj = row["obstacle"]
    gate, flank = obj in ("leg0", "leg1"), obj in ("leg2", "leg3")
    wall = obj in ("x-1", "x1", "y-1", "y1")
    if gate + flank + wall != int(row["touch"]) or flank and row["layout"].startswith("open-"):
        raise ValueError(f"wrong first contact: {obj}")
    return dict(row, gate=int(gate), flank=int(flank), wall=int(wall), near=int(row["stop"] == "near"),
                timeout=int(row["stop"] == "timeout"))


def together(left, right):
    if left["seed"] != right["seed"]:
        raise ValueError("different gate draws")
    return dict(seed=left["seed"], two_clean=int(left["clean"]) * int(right["clean"]),
                two_hit=int(left["hit"]) * int(right["hit"]), two_load=left["any_load"] * right["any_load"],
                either_touch=max(int(left["touch"]), int(right["touch"])))


def collect(out, pilot):
    from robot import post_pair_report

    groups = trial.index(out, pilot)
    flank_audit.verify_choices(out, groups)
    frozen_sweep_report.join(out, groups, extras=())
    histories = post_pair_report.load(out / "histories.npz")
    return paired_sets(groups, histories, trial.ARMS, trial.METHODS, trial.selected)


def paired_sets(groups, histories, arms, methods, selected):
    from robot import post_pair_report

    cases, sets, paired, details = {}, defaultdict(list), defaultdict(list), []
    if histories.keys() != {k for k, g in groups.items() if g["spinhold"]["bend"]}:
        raise ValueError("different prefix population")
    for (condition, layout, seed), group in groups.items():
        room, stream = layout.split("-")
        name = condition.split("-")[-1] + "-" + stream
        case = cases[condition, layout, seed] = {a: score(selected(group, a)) for a in arms}
        sets[name, room].append(case)
        if room != "open":
            sets[name, "busy"].append(case)
        if room != "right":
            continue
        left, right = (condition, "left-" + stream, seed), (condition, layout, seed)
        both = left in histories and right in histories
        same = both and post_pair_report.same_inputs(histories[left], histories[right])
        joint = {}
        for a in arms:
            x, y = cases[left][a], cases[right][a]
            if same and a in methods and (x["arm"], x["goal"], x["bend"]) != (y["arm"], y["goal"], y["bend"]):
                raise ValueError("different choice on identical observations")
            joint[a] = together(x, y)
            details.append(dict(condition=name, arm=a, **joint[a], departures=int(both), same=int(same),
                                left=x["arm"], right=y["arm"]))
        paired[name, "paired"].append(joint)
    return cases, sets, paired, details


def flows(batch, arm, base):
    counts = defaultdict(int)
    if base != "spinhold":
        counts["changed"] = None
    for g in batch:
        a, b = g[base], g[arm]
        decoy_report.transitions(counts, a, b)
        if base == "spinhold":
            counts["changed"] += bool(b["audit"]["change_tick"])
        for obj in ("gate", "flank", "wall"):
            counts["new_" + obj] += not int(a["touch"]) and b[obj]
            counts["saved_" + obj] += a[obj] and not int(b["touch"])
    return counts


def effects(out, cases):
    from robot import guard_report

    sets = defaultdict(list)
    seen = set()
    for name in ("sectors", "placements"):
        for r in guard_report.read(out / f"{name}.tsv"):
            if name == "sectors":
                a, b = (r["room"] + "-" + stream for stream in trial.STREAMS)
            else:
                a, b = (r[k] + "-" + r["stream"] for k in ("base", "room"))
            c, seed, arm = r["condition"], int(r["seed"]), r["arm"]
            key = c, a, b, seed, arm
            if key in seen:
                raise ValueError("duplicate intervention")
            seen.add(key)
            before, after = (cases[c, l, seed][arm] for l in (a, b))
            sets[c.split("-")[-1] + "-" + arm, a + "-to-" + b].append(
                dict(region=before, before=before, after=after, moved=bool(r["first_action"]),
                     indistinguishable=r["same_reports"] == "1" if name == "placements" else None))
    if len(seen) != len(cases) * len(trial.ARMS) * 9 // 6:
        raise ValueError("missing paired intervention")
    return sets


def totals(sets, metrics, *, arms=trial.ARMS):
    for (condition, layout), batch in sets.items():
        for arm in arms:
            scores = {k: sum(float(g[arm][k]) for g in batch) for k in metrics}
            yield dict(condition=condition, layout=layout, n=len(batch), arm=arm, **scores)


def report(directory, out, pilot):
    leg_trial.controller(directory)
    from robot import width_pair_report
    from robot.mat_replay import write

    cases, sets, paired, details = collect(out, pilot)
    interventions = effects(out, cases)
    switches, impacts, intervals = [], [], []
    for (c, layout), batch in sets.items():
        for arm, base in CONTRASTS:
            switches.append(dict(condition=c, layout=layout, n=len(batch), arm=arm, base=base,
                                 **flows(batch, arm, base)))
    for (c, layout), batch in interventions.items():
        same = None if batch[0]["indistinguishable"] is None else sum(g["indistinguishable"] for g in batch)
        impacts.append(dict(condition=c, layout=layout, n=len(batch), moved=sum(g["moved"] for g in batch),
                            same_through_touch=same, **flows(batch, "after", "before")))
    for table, metrics, contrasts in ((sets, METRICS, CONTRASTS), (paired, PAIRED, CONTRASTS),
                                      (interventions, METRICS, (("after", "before"),))):
        intervals.extend(width_pair_report.intervals(table, seed=383, contrasts=contrasts, metrics=metrics))
    summary = list(totals(sets, METRICS))
    for row in summary:
        if row["layout"] == "busy" and row["arm"] in ("spinhold", *trial.METHODS):
            print(row["condition"], row["arm"], *(int(row[k]) for k in (*METRICS[:5], "gate", "flank")))
    for name, rows in (("summary", summary), ("joint", list(totals(paired, PAIRED))), ("pairs", details),
                       ("flows", switches), ("effects", impacts), ("intervals", intervals)):
        write(out / f"{name}.tsv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    report(args.directory, args.out, args.pilot)
