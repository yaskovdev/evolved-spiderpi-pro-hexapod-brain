"""Exp354. Score the interventions on the entire population, including unchanged starts."""
import argparse
from pathlib import Path

from robot import closer_audit, closer_trial, leg_trial, omit_report


def join(directory, prior, weak, out, verify, workers):
    from robot import bend_report, closer_route, guard_report, speed_loop_report, staged_report

    groups, sets, straight = closer_trial.controls(prior, weak)
    rows = bend_report.index(guard_report.read(out / "returns.tsv"),
                             lambda: ((*k, 1) for k in straight), closer_route.RULES)
    if verify:
        closer_audit.audit(directory, prior, weak, out, rows, workers)
    records = speed_loop_report.indexed(out / "audit.tsv")
    for key, g in groups.items():
        ref = g["spinhold"]
        if key not in rows:
            g.update(dict.fromkeys(closer_route.RULES, ref))
            continue
        for arm, r in rows[key].items():
            if any(r[k] != ref[k] for k in ("walk", "heading", "distance", "offset", "hidden", "masked",
                                             "ghost", "mark_tick", "trigger_tick", "goal", "bend")):
                raise ValueError("changed start or first route")
            a = records.pop((*key, arm))
            if float(r["seconds"]) > closer_trial.region_trial.SECONDS or bool(a["phase"]) != bool(int(r["touch"])):
                raise ValueError("inconsistent motion")
            r.update(staged_report.measures(r, dict(a, search_change=None, turn_change=None)))
            r["audit"] = a
            g[arm] = r
        for arm, base in (("lookplan", "look"), ("stillplan", "pause")):
            x, y = g[arm], g[base]
            if not x["audit"]["rerouted"] and any(
                    x[k] != y[k] for k in ("stop", "seconds", "touch", "contact_s", "hit", "clean", "any_load")):
                raise ValueError("result changed without a change of motion")
            if x["audit"]["closer"] != y["audit"]["closer"]:
                raise ValueError("replanning changed earlier observations")
    if records:
        raise ValueError("extra audit rows")
    return sets


def coverage(sets, rules):
    for (condition, layout), batch in sets.items():
        for arm in rules:
            rows = [g[arm] for g in batch if g[arm]["arm"] == arm]
            events = [r["audit"] for r in rows]
            phases = {k: sum(e["phase"] == k for e in events) for k in ("uninterrupted", "before", "during", "after")}
            yield dict(condition=condition, layout=layout, arm=arm, n=len(batch), straight=len(rows),
                       interrupt=sum(bool(r["interrupt"]) for r in rows),
                       changed=sum(bool(e["changed"]) for e in events),
                       nearer=sum(int(e["closer"]) > 0 for e in events), echoes=sum(int(e["closer"]) for e in events),
                       chosen=sum(bool(r["new_goal"]) for r in rows),
                       bend=sum(float(r["new_bend"] or 0.) != 0. for r in rows),
                       rerouted=sum(bool(e["rerouted"]) for e in events), **phases)


def report(directory, prior, weak, out, verify, workers):
    leg_trial.controller(directory)
    from robot import bend_report, closer_route, four_post_report, guard_report, width_pair_report
    from robot.mat_replay import write

    sets = join(directory, prior, weak, out, verify, workers)
    rules = closer_route.RULES
    arms = (*omit_report.CONTROLS, *rules)
    summary, pairs = bend_report.summarize(sets, arms)
    old = {(r["condition"], r["layout"], r["arm"]): r for r in guard_report.read(weak / "summary.tsv")}
    for r in summary:
        key = r["condition"], r["layout"], r["arm"]
        r["any_load"] = sum(int(g[r["arm"]]["any_load"]) for g in sets[key[:2]])
        if r["arm"] in omit_report.CONTROLS and any(old[key][k] != str(v) for k, v in r.items()):
            raise ValueError(f"changed control {key}")
        if r["arm"] == "still" and any(r[k] for k in ("touch", "hit", "any_load")):
            raise ValueError("nonzero standing")
    contrasts = [("lookplan", a) for a in arms if a != "lookplan"]
    contrasts.extend((a, "spinhold") for a in rules if a != "lookplan")
    contrasts.extend([("look", "pause"), ("stillplan", "pause")])
    intervals = width_pair_report.intervals(sets, seed=354, contrasts=contrasts, metrics=four_post_report.METRICS)
    for name, data in (("summary", summary), ("pairs", pairs), ("coverage", list(coverage(sets, rules))),
                       ("intervals", list(intervals))):
        write(out / f"{name}.tsv", data)
    for r in summary:
        if r["layout"] == "all" and r["arm"] in ("spinhold", *rules):
            print(*(r[k] for k in ("condition", "arm", "touch", "hit", "clean", "any_load", "contact_s")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("prior", type=Path, help="exp348")
    parser.add_argument("weak", type=Path, help="exp351")
    parser.add_argument("out", type=Path)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    report(args.directory, args.prior, args.weak, args.out, args.audit, args.workers)
