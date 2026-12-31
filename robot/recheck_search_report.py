"""Exp427. Count the price of recovery through lowering, including searches without a route."""
import argparse
from pathlib import Path

from robot import blank_turn_report as prior, early_branch_report, flank_report, leg_trial, recheck_prefix

BASES = (*prior.BASES, "reveal", "reveal-gain")
NEW = ("hold", "hold-gain", "retry", "retry-gain")
ARMS = (*BASES, *NEW)


def controls(directory):
    from robot import guard_report, post_pair_report, region_report, route_support_choices, route_support_report

    root = directory.parent
    locked = root / "exp422"
    runs = {}
    for name, source in route_support_choices.SOURCES.items():
        rows = guard_report.read(locked / f"{name}-choices.tsv")
        choices = {region_report.key(r): dict(gain=r["gain"], goal=int(r["goal"]), bend=float(r["bend"]))
                   for r in rows}
        if len(choices) != len(rows):
            raise ValueError("duplicate Gain choice")
        histories = post_pair_report.load(root / f"{source}.npz") if name.endswith("-step") else None
        runs[name] = histories, choices
    _, _, sets, _ = route_support_report.approaches(directory, runs, ("gain",))
    sets = {k: v for k, v in sets.items() if k[0].startswith("both-")}
    saved = {(r["condition"], r["layout"], r["arm"]): r for r in guard_report.read(locked / "summary.tsv")
             if r["condition"].startswith("both-") and r["arm"] in BASES}
    for r in flank_report.totals(sets, prior.METRICS, arms=BASES):
        if saved.pop((r["condition"], r["layout"], r["arm"])) != {k: str(v) for k, v in r.items()}:
            raise ValueError("changed exp422 totals")
    if saved or len(sets) != 4 or any(len(g) != 256 for g in sets.values()):
        raise ValueError("missing controls")
    return sets


def pair(group, trigger, fresh):
    for arm in NEW:
        group[arm] = group["reveal-gain" if arm.endswith("-gain") else "reveal"]
    if not trigger["retry_tick"]:
        return
    for arm in ("reveal", "reveal-gain", *NEW):
        key = trigger["room"], trigger["condition"], trigger["layout"], trigger["seed"], arm
        row = fresh.pop(key)
        if arm in BASES:
            ref = group[arm]
            if (row["change_tick"] or any(row[k] != ref[k] for k in row if k in ref and k != "arm")
                    or row["path"] != (ref["arm"] if ref["bend"] else "")
                    or any(row[k] != ref["audit"][k] for k in ("walking_ms", "lowering_ms"))):
                raise ValueError(f"changed original motion: {key}")
        elif row["change_tick"] != str(trigger["retry_tick"]) or not int(row["override"]):
            raise ValueError(f"wrong search change: {key}")
        group[arm] = prior.score(row, row)
    for search in ("reveal", "hold", "retry"):
        a, b = group[search], group[search + "-gain"]
        if any(a[k] != b[k] for k in ("override", "during", "lateral_cm", "mark_tick", "goal", "departed")):
            raise ValueError("route altered search or destination")


def collect(directory, out):
    checks = early_branch_report.index(recheck_prefix.locked(directory, out))
    sets = controls(directory)
    fresh = prior.indexed(out / "returns.tsv")
    for batch in sets.values():
        for g in batch:
            trigger = checks.pop(early_branch_report.identity(g["choice"]))
            g["check"] = trigger
            pair(g, trigger, fresh)
    if checks or fresh:
        raise ValueError("unmatched decision or extra walk")
    return sets


def recovery(batch, arm):
    from robot import return_body

    vetoes = [g for g in batch if g["check"]["veto"]]
    changed = [g for g in vetoes if g["check"]["retry_tick"]]
    missing = [g for g in vetoes if not g["reveal"]["departed"]]
    new = [g[arm] for g in missing if g[arm]["departed"]]
    return dict(vetoes=len(vetoes), releases=len(changed), no_route=len(missing), recovered=len(new),
                full=sum(int(g[arm]["override"]) == 2 * return_body.HZ for g in changed),
                during=sum(int(g[arm]["during"]) for g in changed),
                **{f"recovered_{k}": sum(int(r[k]) for r in new) for k in ("touch", "hit", "clean", "any_load")})


def report(directory, out):
    leg_trial.controller(directory)
    from robot import width_pair_report
    from robot.mat_replay import write

    sets = collect(directory, out)
    pairs = [(a, b) for a in NEW for b in ARMS[:ARMS.index(a)]]
    write(out / "summary.tsv", list(flank_report.totals(sets, prior.METRICS, arms=ARMS)))
    write(out / "changes.tsv", [dict(condition=c, room=r, arm=a, base=b, **prior.transitions(batch, a, b))
                                for (c, r), batch in sets.items() for a, b in pairs])
    write(out / "recovery.tsv", [dict(condition=c, room=r, arm=a, **recovery(batch, a))
                                 for (c, r), batch in sets.items() for a in NEW])
    write(out / "intervals.tsv", list(width_pair_report.intervals(sets, seed=427, contrasts=pairs,
                                                                 metrics=prior.METRICS)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    report(args.directory, args.out)
