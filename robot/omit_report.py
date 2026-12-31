"""Exp353. Pair first contacts with the corresponding omission and score all four omissions on every start."""
import argparse
from pathlib import Path

import numpy as np

from robot import leg_trial, omit_audit, omit_trial as trial

CONTROLS = ("still", "stock", "slow", "region", "wait", *trial.SEARCHES)
EVENTS = ("sonar", "wall", "read", "action", "shorter", "longer")


def inputs(prior, weak, out):
    from robot import bend_report, guard_report, staged_report, weak_report

    groups = weak_report.index(prior, weak)
    sets = staged_report.collect(groups, weak)
    rows = bend_report.index(guard_report.read(out / "returns.tsv"), trial.batches, trial.ARMS)
    refs = {k: g for k, g in groups.items() if k[0].split("-")[-1] in trial.MODES}
    if rows.keys() != refs.keys():
        raise ValueError("unmatched interventions")
    for key, batch in rows.items():
        for arm, r in batch.items():
            parent, i = trial.ARMS[arm]
            base = refs[key][parent]
            mask = base["masked"]
            if (r["parent"] != parent or int(r["omit"]) != i or r["masked"] != mask[:i] + "1" + mask[i + 1:]
                    or any(r[k] != base[k] for k in ("walk", "offset", "hidden", "ghost", "heading", "distance"))):
                raise ValueError("wrong post or start")
    return refs, {k: b for k, b in sets.items() if k[0].split("-")[-1] in trial.MODES}, rows


def attach(groups, rows, out):
    from robot import speed_loop_report, staged_report

    audits = speed_loop_report.indexed(out / "audit.tsv")
    for key, batch in rows.items():
        g = groups[key]
        for arm, r in batch.items():
            a = audits.pop((*key, arm))
            r.update(staged_report.measures(r, dict(a, search_change=None, turn_change=None)))
            g[arm] = r
            if not a["first_action"] and any(r[k] != g[r["parent"]][k] for k in
                                             ("stop", "seconds", "touch", "contact_s", "any_load", "hit", "clean")):
                raise ValueError("changed outcome without a response")
            r["audit"] = a
    if audits:
        raise ValueError("extra audits")


def response(g, arm):
    r = g[arm]
    if not r["obstacle"].startswith("leg"):
        return
    alt = g[arm + r["obstacle"][3:]]
    onset = round(float(r["first_s"]) * 500)
    event = dict(condition=r["condition"], layout=r["layout"], seed=r["seed"], arm=arm,
                 post=alt["omit"], part=r["part"], first_s=r["first_s"], hit=r["hit"],
                 other_touch=alt["touch"], other_hit=alt["hit"], other_clean=alt["clean"])
    for source in EVENTS:
        t = alt["audit"]["first_" + source]
        event[source + "_ms"] = (onset - 20 * int(t)) * 2 if t else None
    return event


def coverage(sets):
    for (condition, section), batch in sets.items():
        for arm in trial.SEARCHES:
            events = [e for g in batch if (e := response(g, arm))]
            counts = {}
            for k in EVENTS:
                leads = [e[k + "_ms"] for e in events if e[k + "_ms"] is not None]
                counts[k] = sum(t > 0 for t in leads)
                counts[k + "_early"] = sum(t >= 1000 for t in leads)
            yield dict(condition=condition, layout=section, arm=arm, n=len(batch),
                       touch=sum(int(g[arm]["touch"]) for g in batch), posts=len(events), **counts,
                       still_touched=sum(int(e["other_touch"]) for e in events),
                       clean_without=sum(int(e["other_clean"]) for e in events))


def differences(sets):
    from robot import four_post_report, width_pair_report

    metrics = four_post_report.METRICS
    for g in next(iter(sets.values())):
        if "still" not in g:
            raise ValueError("missing standing reference")
    for (_, section), batch in sets.items():
        if section != "all":
            continue
        for g in batch:
            for arm in trial.SEARCHES:
                g[arm + "_omit"] = {k: np.mean([float(g[f"{arm}{i}"][k]) for i in trial.POSTS]) for k in metrics}
    contrasts = [(a, b) for a in trial.SEARCHES for b in (a + "_omit", "region", "stock", "slow", "wait", "still")]
    for r in width_pair_report.intervals(sets, seed=353, contrasts=contrasts, metrics=metrics):
        a, b, k = r["arm"], r["base"], r["metric"]
        batch = sets[r["condition"], r["layout"]]
        others = [f"{a}{i}" for i in trial.POSTS] if b == a + "_omit" else [b]
        delta = [float(g[a][k]) - float(g[o][k]) for g in batch for o in others]
        yield dict(**r, increase=sum(v > 0 for v in delta) / len(others),
                   decrease=sum(v < 0 for v in delta) / len(others))


def report(directory, prior, weak, out, audit, workers):
    leg_trial.controller(directory)
    from robot import bend_report, guard_report
    from robot.mat_replay import write

    groups, sets, rows = inputs(prior, weak, out)
    if audit:
        omit_audit.audit(directory, prior, weak, out, groups, rows, workers)
    attach(groups, rows, out)
    summary, pairs = bend_report.summarize(sets, (*CONTROLS, *trial.ARMS))
    old = {(r["condition"], r["layout"], r["arm"]): r for r in guard_report.read(weak / "summary.tsv")}
    for r in summary:
        key = r["condition"], r["layout"], r["arm"]
        batch = sets[key[:2]]
        r["any_load"] = sum(int(g[key[2]]["any_load"]) for g in batch)
        if key[2] in CONTROLS and any(old[key][k] != str(v) for k, v in r.items()):
            raise ValueError(f"changed control {key}")
        if key[2] == "still" and any(r[k] for k in ("touch", "hit", "any_load")):
            raise ValueError("nonzero standing")
    events = [e for g in groups.values() for arm in trial.SEARCHES if (e := response(g, arm))]
    for name, data in (("summary", summary), ("pairs", pairs), ("contacts", events),
                       ("coverage", list(coverage(sets))), ("intervals", list(differences(sets)))):
        write(out / f"{name}.tsv", data)
    print(len(groups), "starts,", len(groups) * len(trial.ARMS), "omissions,", len(events), "reference post contacts")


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
