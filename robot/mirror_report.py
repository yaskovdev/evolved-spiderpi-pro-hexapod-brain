"""Exp349. Choose from the paired walks without giving the selector access to the outcomes."""
import argparse
from pathlib import Path

import numpy as np

from robot import leg_trial, mirror_audit, mirror_trial as trial

CONTROLS = ("still", "stock", "slow", "region", "joint", "wait", "spinhold")


def scans(out, groups):
    with np.load(out / "scans.npz") as z:
        keys = [(c, layout, int(seed)) for c, layout, seed in z["keys"]]
        histories = dict(zip(keys, zip(z["samples"], z["walls"], z["targets"], strict=True), strict=True))
    expected = {k for k, g in groups.items() if g["spinhold"]["bend"]}
    if len(histories) != len(keys) or histories.keys() != expected:
        raise ValueError("missing or duplicate departure")
    return histories


def choices(history, goal, bend):
    from robot import cause_report, mirror_route

    samples, _, target = history
    wide = mirror_audit.clearances(samples, target, goal, 2 * bend, 1.)
    gaps = mirror_audit.clearances(samples, target, goal, bend, .5)
    if wide[1].min() > wide[0].min() + 1e-12:
        raise ValueError("original broad route lost to its reflection")
    expected = dict(mirror=True, axis=gaps[1, 2] > gaps[0, 2] + 1e-12,
                    worst=min(gaps[1]) > min(gaps[0]) + 1e-12, mean=gaps[1].mean() > gaps[0].mean() + 1e-12)
    for rule, flip in expected.items():
        scan, selected = cause_report.replay(*history, mirror_route.Approach(None, rule))
        if selected != (-bend if flip else bend) or scan.goal != (mirror_route.reflected(goal) if flip else goal):
            raise ValueError("selector mismatch")
        np.testing.assert_allclose(scan.gaps, gaps, atol=1e-12, rtol=0.)
        np.testing.assert_allclose(scan.wide, wide, atol=1e-12, rtol=0.)
    return expected, gaps, wide


def extend(groups, out, histories, motions):
    from robot import mirror_route, speed_loop_report, staged_report

    events = speed_loop_report.indexed(out / "audit.tsv")
    fixed = ("walk", "offset", "hidden", "masked", "ghost", "heading", "distance", "used", "gap", "intrusion_cm",
             "trigger_tick", "mark_tick", "search_s", "scan_s", "touched_before", "moved_before")
    for key, g in groups.items():
        c, layout, seed = key
        ref = g["spinhold"]
        alt = motions.get(key)
        flags = dict.fromkeys(mirror_route.RULES, False)
        gaps = wide = np.full((2, 5), np.nan)
        tick = None
        if alt:
            goal, b = int(ref["goal"]), float(ref["bend"])
            if (float(alt["bend"]) != -b or int(alt["goal"]) != mirror_route.reflected(goal)
                    or any(alt[k] != ref[k] for k in fixed)):
                raise ValueError(f"not a reflection on {key}")
            flags, gaps, wide = choices(histories[key], goal, b)
            event = events.pop((*key, "mirror"))
            tick = event["changed"]
            if not tick and any(alt[k] != ref[k] for k in ("touch", "contact_s", "stop", "hit", "clean", "loaded")):
                raise ValueError("different outcome without a changed action")
            alt.update(staged_report.measures(alt, dict(event, search_change=ref["changed_search"], turn_change=None)))
        for rule, flip in flags.items():
            g[rule] = alt if flip else ref
        yield dict(condition=c, layout=layout, seed=seed, bend=ref["bend"], goal=ref["goal"], changed=tick,
                   **{rule: int(flip) for rule, flip in flags.items()},
                   **{f"{side}_{k}": value for side, pair in zip(("original", "other"), zip(wide, gaps), strict=True)
                      for k, value in zip(("wide", "axis", "worst", "mean"),
                                          (pair[0].min(), pair[1][2], pair[1].min(), pair[1].mean()), strict=True)})
    if events:
        raise ValueError("surplus audit records")


def comparisons(sets):
    from robot import four_post_report, mirror_route, width_pair_report

    contrasts = [(arm, b) for arm in mirror_route.RULES for b in (*CONTROLS, "axis", "mirror") if b != arm]
    for r in width_pair_report.intervals(sets, seed=349, contrasts=contrasts, metrics=four_post_report.METRICS):
        batch = sets[r["condition"], r["layout"]]
        a, b, m = r["arm"], r["base"], r["metric"]
        delta = [float(g[a][m]) - float(g[b][m]) for g in batch]
        yield dict(**r, increased=sum(d > 0 for d in delta), decreased=sum(d < 0 for d in delta))


def report(directory, prior, out, verify, workers):
    leg_trial.controller(directory)
    from robot import guard_report, mirror_route, region_report, staged_report
    from robot.mat_replay import write

    groups = staged_report.index(prior, schedule=trial.passage.batches, draw=trial.passage.draw)
    sets = staged_report.collect(groups, prior)
    histories = scans(out, groups)
    walks = guard_report.read(out / "returns.tsv")
    motions = {region_report.key(r): r for r in walks if r["arm"] == "mirror"}
    expected = {k for k, h in histories.items() if trial.replay(h, groups[k]["spinhold"])}
    if len(walks) != len(motions) or motions.keys() != expected:
        raise ValueError("missing or duplicate reflection")
    if verify:
        mirror_audit.audit(directory, prior, out, groups, motions, histories, workers)
    records = list(extend(groups, out, histories, motions))
    summary, pairs = staged_report.summarize(sets, (*CONTROLS, *mirror_route.RULES))
    for r in summary:
        batch = sets[r["condition"], r["layout"]]
        arm = r["arm"]
        r.update(offered=sum(g["mirror"] is not g["spinhold"] for g in batch),
                 flipped=sum(g[arm] is not g["spinhold"] for g in batch) if arm in mirror_route.RULES else 0,
                 rescued=sum(int(g["spinhold"]["touch"]) and int(g[arm]["clean"]) for g in batch),
                 spoiled=sum(int(g["spinhold"]["clean"]) and int(g[arm]["touch"]) for g in batch))
        if r["layout"] == "all" and arm in mirror_route.RULES:
            print(*(r[k] for k in ("condition", "arm", "flipped", "touch", "hit", "clean", "any_load", "rescued")))
    for name, rows in (("choices", records), ("summary", summary), ("pairs", pairs),
                       ("intervals", list(comparisons(sets)))):
        write(out / f"{name}.tsv", rows)
    print(len(groups), "starts,", len(histories), "departures,", len(motions), "reflections")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("prior", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    report(args.directory, args.prior, args.out, args.audit, args.workers)
