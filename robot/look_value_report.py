"""Exp355. Rebuild each question from a shared prefix, then score the chosen complete continuation."""
import argparse
from pathlib import Path

import numpy as np

from robot import closer_report, leg_trial, mirror_trial, omit_audit, omit_report, passage_trial


def extract(groups, prior, weak, closer, path):
    from robot import bend_report, look_value, return_body, return_scan

    length = len(return_scan.LOOKS) * return_body.HZ
    histories = {}
    for key, g in groups.items():
        filename = mirror_trial.filename(key)
        folder = omit_audit.source(prior, weak, key[0].split("-")[-1])
        with np.load(folder / filename) as ref, np.load(closer / filename) as z:
            signal, decision = ref["spinhold_signal"], ref["spinhold_decision"]
            _, views = bend_report.history(ref["spinhold_action"], signal, decision)
            tick = int(views[-1, 0])
            if tick != int(g["lookplan"]["departure"]):
                raise ValueError("incorrect first clock")
            start, interrupt = tick - length, tick + 2 * return_body.HZ
            release = interrupt + length
            original = look_value.prefix(signal, decision, start, interrupt)
            look = look_value.prefix(z["look_signal"], z["look_decision"], start, release)
            plan = look_value.prefix(z["lookplan_signal"], z["lookplan_decision"], start, release)
            for old, held, new in zip(original, look, plan, strict=True):
                np.testing.assert_array_equal(old, held[:len(old)])
                np.testing.assert_array_equal(held, new)
            for name, data in zip(("signal", "decision", "rest"), look, strict=True):
                histories[f"{filename}_{name}"] = data
    np.savez_compressed(path, **histories)


def learn(groups, path):
    from robot import look_value as policy, region_report

    first, last, labels, folds = [], [], [], []
    with np.load(path) as z:
        for key, g in groups.items():
            row = g["lookplan"]
            data = (z[f"{mirror_trial.filename(key)}_{k}"] for k in ("signal", "decision", "rest"))
            x, w = policy.features(*data, int(row["departure"]), row)
            first.append(x)
            last.append(w)
            folds.append((key[2] - passage_trial.FIRST) // 8)
            labels.append([[int(g[a][k]) for k in region_report.METRICS] for a in policy.BRANCHES])
        if len(z.files) != 3 * len(groups) or set(folds) != set(range(8)):
            raise ValueError("unexpected histories or draw groups")
    x, w, y, block = map(np.asarray, (first, last, labels, folds))
    available = np.isfinite(w).all(axis=1)
    if not np.isfinite(x).all() or not np.isnan(w[~available]).all():
        raise ValueError("incomplete decision")
    np.testing.assert_array_equal(y[~available, 1], y[~available, 2])
    changes, actions = policy.predict(x, w, y.astype(float), block, verify=True)
    records = {}
    for i, (key, g) in enumerate(groups.items()):
        row = g["lookplan"]
        decision = dict(fold=folds[i], interrupt=row["interrupt"], release=int(available[i]),
                        proposed=row["new_bend"], rerouted=row["audit"]["rerouted"])
        for j, rule in enumerate(policy.RULES):
            decision[rule] = policy.BRANCHES[actions[i, j]]
            for k, forecast in zip(region_report.METRICS, changes[i, j], strict=True):
                decision[f"{rule}_{k}"] = forecast if np.isfinite(forecast) else None
        records[key] = decision
    return records


def population(sets, source):
    from robot import bend_report, closer_route, guard_report, region_report

    old = {(r["condition"], r["layout"], r["arm"]): r for r in guard_report.read(source / "summary.tsv")}
    arms = (*omit_report.CONTROLS, *closer_route.RULES)
    summary, _ = bend_report.summarize(sets, arms)
    for r in summary:
        key = r["condition"], r["layout"], r["arm"]
        r["any_load"] = sum(int(g[r["arm"]]["any_load"]) for g in sets[key[:2]])
        if old.pop(key) != {k: str(v) for k, v in r.items()}:
            raise ValueError(f"changed control: {key}")
        if r["arm"] == "still" and any(r[k] for k in (*region_report.METRICS, "any_load", "contact_s")):
            raise ValueError("nonzero standing outcome")
    if old:
        raise ValueError("missing controls")
    return {region_report.key(g["spinhold"]): g for (_, layout), batch in sets.items() if layout == "all"
            for g in batch if g["lookplan"]["arm"] == "lookplan"}


def apply(sets, decisions, metrics):
    from robot import look_value as policy, region_report

    empty = dict.fromkeys(next(iter(decisions.values())))
    empty.update(dict.fromkeys(policy.RULES, "spinhold"))
    for (condition, layout), batch in sets.items():
        if layout != "all":
            continue
        eligible = [decisions[region_report.key(g["region"])] for g in batch if g["lookplan"]["arm"] == "lookplan"]
        counts = [sum(r["bothsteps"] == a for r in eligible) for a in policy.BRANCHES]
        if sum(counts) != len(eligible):
            raise ValueError("unassigned action")
        # Secondary diagnostic: match Finish's acceptance frequency only where there is a proposal.
        released = [r for r in eligible if r["release"]]
        accept = sum(r["finish"] == "lookplan" for r in released) / len(released)
        for g in batch:
            key = region_report.key(g["region"])
            info = decisions.get(key, empty)
            g.update({a: g[info[a]] for a in policy.RULES})
            g["rate"] = {k: np.average([float(g[a][k]) for a in policy.BRANCHES], weights=counts)
                         for k in metrics} if key in decisions else g["spinhold"]
            g["finishrate"] = {k: (1. - accept) * float(g["look"][k]) + accept * float(g["lookplan"][k])
                               for k in metrics} if info["release"] else g["look"]
            row = dict(condition=condition, layout=key[1], seed=key[2], eligible=int(key in decisions), **info)
            for arm in policy.BRANCHES:
                row.update({f"{arm}_{k}": float(g[arm][k]) for k in metrics})
            yield row


def score(sets, arms, metrics):
    from robot import look_value as policy

    for (c, layout), batch in sets.items():
        available = [g for g in batch if g["lookplan"]["arm"] == "lookplan"]
        best = sum(any(int(g[a]["clean"]) for a in policy.BRANCHES) for g in batch)
        for arm in arms:
            totals = {k: sum(float(g[arm][k]) for g in batch) for k in metrics}
            selected = [g[arm] for g in available] if arm in (*policy.RULES, *policy.BRANCHES) else []
            counts = dict(looks=sum(r["arm"] in ("look", "lookplan") for r in selected),
                          kept=sum(g[arm]["arm"] == "look" and bool(g["lookplan"]["new_goal"]) for g in available)
                          if selected else 0,
                          accepted=sum(r["arm"] == "lookplan" and bool(r["new_goal"]) for r in selected),
                          changed=sum(r["arm"] == "lookplan" and bool(r["audit"]["rerouted"]) for r in selected))
            yield dict(condition=c, layout=layout, arm=arm, n=len(batch), eligible=len(available),
                       **(counts if selected else dict.fromkeys(counts)),
                       **totals, possible_clean=best)


def report(directory, prior, weak, closer, out, rebuild):
    leg_trial.controller(directory)
    from robot import closer_route, look_value, region_report, width_pair_report
    from robot.mat_replay import write

    sets = closer_report.join(directory, prior, weak, closer, False, 1)
    groups = population(sets, closer)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "histories.npz"
    if rebuild:
        extract(groups, prior, weak, closer, path)
    decisions = learn(groups, path)
    arms = (*omit_report.CONTROLS, *closer_route.RULES, *look_value.RULES, "rate", "finishrate")
    metrics = (*region_report.METRICS, "any_load", "contact_s")
    choices = list(apply(sets, decisions, metrics))
    for layout in sorted({l for _, l in sets}):
        sets["both+mixed", layout] = sets["view-mid-both", layout] + sets["view-mid-mixed", layout]
    summary = list(score(sets, arms, metrics))
    contrasts = [("bothsteps", a) for a in arms if a != "bothsteps"]
    contrasts.extend((a, "spinhold") for a in ("start", "finish"))
    contrasts.extend(("finish", a) for a in ("look", "lookplan", "finishrate", "joint"))
    intervals = width_pair_report.intervals(sets, seed=355, contrasts=contrasts, metrics=metrics)
    for name, rows in (("choices", choices), ("summary", summary), ("intervals", list(intervals))):
        write(out / f"{name}.tsv", rows)
    for r in summary:
        if r["layout"] == "all" and r["arm"] in ("spinhold", *look_value.RULES, "rate"):
            print(*(r[k] for k in ("condition", "arm", "looks", "kept", "accepted", "changed")),
                  *(round(r[k], 2) for k in metrics))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297")
    parser.add_argument("prior", type=Path, help="exp348")
    parser.add_argument("weak", type=Path, help="exp351")
    parser.add_argument("closer", type=Path, help="exp354")
    parser.add_argument("out", type=Path)
    parser.add_argument("--rebuild", action="store_true", help="extract and match prefixes from complete traces")
    args = parser.parse_args()
    report(args.directory, args.prior, args.weak, args.closer, args.out, args.rebuild)
