"""Exp428. Compare the frozen shared schedule with earlier searches and hindsight bounds."""
import argparse
from pathlib import Path

from robot import blank_turn_report as prior, flank_report, search_menu_fixed as fixed, search_menu_pairs as pairs


def selected(sets, choices):
    for (mode, room), batch in sets.items():
        for g in batch:
            seed = int(g["choice"]["seed"])
            fold, schedule = choices[seed]
            actual = schedule if schedule in g["motions"] else "turn"
            g["fixed"] = fixed.execute(g, schedule)
            yield dict(condition=mode, room=room, layout=g["choice"]["layout"], seed=seed, fold=fold,
                       schedule=schedule, actual=actual, **g["search"],
                       **{k: g["fixed"][k] for k in prior.METRICS})


def interventions(sets):
    from robot import return_body, search_menu

    for (mode, room), batch in sets.items():
        for schedule, (delay, side) in search_menu.SCHEDULES.items():
            if side is None:
                continue
            runs = [g["motions"][schedule] for g in batch if schedule in g["motions"]]
            yield dict(condition=mode, room=room, schedule=schedule, delay=delay, side=side, n=len(runs),
                       full=sum(int(r["override"]) == 2 * return_body.HZ for r in runs),
                       during=sum(int(r["during"]) for r in runs),
                       **{k: sum(float(r[k]) for r in runs) for k in prior.METRICS})


def report(directory, out):
    sets = fixed.collect(directory, out)
    from robot import guard_report, width_pair_report
    from robot.mat_replay import write

    choices = fixed.frozen(sets, out)
    executions = list(selected(sets, choices))
    details, paired = pairs.report(sets)
    totals = list(flank_report.totals(sets, prior.METRICS, arms=pairs.POLICIES))
    controls = {(r["condition"], r["layout"], r["arm"]): r for r in
                guard_report.read(directory.parent / "exp427/summary.tsv") if r["arm"] in pairs.POLICIES}
    for r in totals:
        if r["arm"] in ("fixed", "turn"):
            continue
        key = r["condition"], r["layout"], r["arm"]
        if controls.pop(key) != {k: str(v) for k, v in r.items()}:
            raise ValueError(f"changed control: {key}")
    if controls:
        raise ValueError("missing exp427 totals")
    comparisons = [("fixed", b) for b in pairs.POLICIES if b != "fixed"]
    bounds = [("full", b) for b in (*pairs.BOUNDS, *pairs.POLICIES) if b != "full"]
    write(out / "executions.tsv", executions)
    write(out / "interventions.tsv", list(interventions(sets)))
    write(out / "summary.tsv", totals)
    write(out / "changes.tsv", [dict(condition=c, room=r, arm=a, base=b, **prior.transitions(batch, a, b))
                                for (c, r), batch in sets.items() for a, b in comparisons])
    write(out / "intervals.tsv", list(width_pair_report.intervals(sets, seed=428, contrasts=comparisons,
                                                                 metrics=prior.METRICS)))
    write(out / "pairs.tsv", details)
    write(out / "bounds.tsv", list(pairs.totals(details)))
    write(out / "pair-intervals.tsv", list(width_pair_report.intervals(paired, seed=428, contrasts=bounds,
                                                                      metrics=("shared",))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    report(args.directory, args.out)
