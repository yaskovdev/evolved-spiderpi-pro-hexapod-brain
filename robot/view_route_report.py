"""Exp429. Compare the held-out policy with controls and report hindsight limits separately."""
import argparse
from collections import defaultdict
from pathlib import Path

from robot import blank_turn_report as prior, flank_report, leg_trial, view_route_fixed as fixed
from robot import view_route_pairs as bounds


def select(starts, frozen):
    from robot import view_route

    for (room, layout, seed), g in starts.items():
        fold, requested, path = frozen[seed]
        r = g["constant"] = view_route.execution(g["menus"], bool(g["offers"]), requested, path)
        yield dict(room=room, layout=layout, seed=seed, fold=fold, blank=int(bool(g["offers"])), request=requested,
                   route=path, actual=r["schedule"], path=r["arm"] if r["bend"] else "", digest=r["digest"],
                   **{k: r[k] for k in prior.METRICS})


def locked(out):
    starts = fixed.collect(out)
    frozen = fixed.freeze(starts, out, verify=True)
    return starts, list(select(starts, frozen))


def compare(starts):
    groups, matched, paired = defaultdict(list), defaultdict(list), defaultdict(list)
    details = []
    for seed, room, stream, pair in fixed.pairs(starts):
        groups[stream, room].extend(pair)
        d = dict(room=room, stream=stream, seed=seed, **bounds.compare(pair))
        details.append(d)
        for group in ("all", "blank") if d["blank"] else ("all",):
            matched[stream, room, group].append(d)
            paired[stream + "-" + group, room].append({
                k: dict(seed=seed, shared=d[k]) for k in (*bounds.POLICIES, *bounds.BOUNDS)})
    totals = [dict(room=r, stream=s, group=g, **bounds.totals(batch)) for (s, r, g), batch in matched.items()]
    return groups, details, totals, paired


def interventions(starts):
    events = defaultdict(list)
    for (room, layout, _), g in starts.items():
        for name, menu in g["menus"].items():
            if name != "turn":
                events[room, layout.split("-")[1], name].append(menu["spinhold"])
    for (room, stream, name), rows in sorted(events.items()):
        yield dict(room=room, stream=stream, schedule=name, n=len(rows), during=sum(int(r["during"]) for r in rows),
                   departed=sum(r["departed"] for r in rows))


def report(out, shards=None):
    from robot import guard_report, view_route_replay, width_pair_report
    from robot.mat_replay import write

    starts, executions = locked(out)
    if shards:
        view_route_replay.merge(starts, out, shards)
    view_route_replay.verify(starts, guard_report.read(out / "online.tsv"))
    groups, details, totals, paired = compare(starts)
    comparisons = [("constant", a) for a in bounds.POLICIES if a != "constant"]
    contrasts = [("common", "view"), ("common", "first"), ("split", "either"), ("separate", "split"),
                 ("constant", "reveal"), ("constant", "retry")]
    write(out / "executions.tsv", executions)
    write(out / "interventions.tsv", list(interventions(starts)))
    write(out / "summary.tsv", list(flank_report.totals(groups, prior.METRICS, arms=bounds.POLICIES)))
    write(out / "changes.tsv", [dict(stream=s, room=r, arm=a, base=b, **prior.transitions(batch, a, b))
                                for (s, r), batch in groups.items() for a, b in comparisons])
    write(out / "intervals.tsv", list(width_pair_report.intervals(groups, seed=429, contrasts=comparisons,
                                                                 metrics=prior.METRICS)))
    write(out / "pairs.tsv", details)
    write(out / "bounds.tsv", totals)
    write(out / "pair-intervals.tsv", list(width_pair_report.intervals(paired, seed=429, contrasts=contrasts,
                                                                      metrics=("shared",))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--shards", nargs="+", type=Path, help="original shards with the lock and online replays")
    args = parser.parse_args()
    leg_trial.controller(args.directory)
    report(args.out, args.shards)
