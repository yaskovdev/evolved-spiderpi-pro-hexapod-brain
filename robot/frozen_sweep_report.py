"""Exp356. Score the full population by paired room, without conditioning on getting a second choice."""
import argparse
from collections import defaultdict
import math
from pathlib import Path

from robot import frozen_sweep_audit, frozen_sweep_trial as trial, leg_trial

METRICS = ("touch", "hit", "clean", "any_load", "any_clean", "contact_s")
ARMS = (*trial.CONTROLS, *trial.EXTRA)


def index(out, *, schedule=trial.keys, draw=trial.draw):
    from robot import leg_report, speed_loop_report

    rows = speed_loop_report.indexed(out / "returns.tsv")
    groups = {}
    for key in schedule():
        _, layout, seed = key
        g = groups[key] = {a: rows.pop((*key, a)) for a in trial.CONTROLS}
        ref = g["spinhold"]
        start, _, mask, ghost = draw(seed, layout)
        if (not math.isclose(float(ref["heading"]), math.remainder(math.radians(start["heading"]), math.tau))
                or not math.isclose(float(ref["distance"]), start["dx"]) or ref["walk"] != start["walk"]
                or ref["masked"] != "".join(map(str, mask.astype(int))) or int(ref["ghost"]) != ghost
                or int(ref["hidden"]) != mask.all()):
            raise ValueError(f"wrong start {key}")
        if ref["bend"] and float(ref["bend"]) == 0.:
            for a in trial.EXTRA:
                r = g[a] = rows.pop((*key, a))
                if any(r[k] != ref[k] for k in ("bend", "goal", "mark_tick", "trigger_tick")):
                    raise ValueError("different first route")
            if bool(g["lookplan"]["new_goal"]) != bool(g["finish"]["accepted"]):
                raise ValueError("missing or unexpected choice")
            selected = g["lookplan"] if g["finish"]["accepted"] == "1" else g["look"]
            if any(g["finish"][k] != v for k, v in selected.items() if k not in ("accepted", "arm")):
                raise ValueError("wrong online outcome")
        for a, r in g.items():
            if any(r[k] != ref[k] for k in ("walk", "distance", "heading", "offset", "masked", "hidden", "ghost")):
                raise ValueError("unpaired controls")
            if r["stop"] not in leg_report.STOPS or (a == "still") != (r["stop"] == "still"):
                raise ValueError("wrong stop")
    if rows:
        raise ValueError("unmatched trial rows")
    return groups


def join(out, groups):
    from robot import speed_loop_report

    events = speed_loop_report.indexed(out / "audit.tsv")
    for key, g in groups.items():
        for a, r in g.items():
            event = events.pop((*key, a))
            load = int(event["walking_ms"]) + int(event["lowering_ms"]) > 0
            r.update(any_load=int(load), any_clean=int(load and not int(r["touch"])), audit=event)
            if int(r["hit"]) and not load or a == "still" and (int(r["touch"]) or load):
                raise ValueError("invalid physical result")
        if "finish" not in g:
            g.update(dict.fromkeys(trial.EXTRA, g["spinhold"]))
    if events:
        raise ValueError("extra audited motion")


def collect(out, groups):
    join(out, groups)
    sets = defaultdict(list)
    for (c, layout, seed), g in groups.items():
        facing, passage = layout.split("-")
        shape = "shift" if passage == "shift" else "original"
        source = trial.layout(seed, False).split("-")[1]
        mode = c.split("-")[-1]
        for setting in (mode, "both+mixed") if mode in ("both", "mixed") else (mode,):
            for section in (shape, f"{shape}-{facing}", f"{shape}-{source}"):
                sets[setting, section].append(g)
    for (setting, section), batch in sets.items():
        if setting == "both+mixed" or "-" in section:
            continue
        released = [g for g in batch if g["finish"]["accepted"]]
        if not released:
            raise ValueError("no proposals to match")
        p = sum(int(g["finish"]["accepted"]) for g in released) / len(released)
        for g in batch:
            g["rate"] = {k: (1. - p) * float(g["look"][k]) + p * float(g["lookplan"][k]) for k in METRICS}
    return sets


def coverage(batch):
    eligible = [g for g in batch if g["finish"]["arm"] == "finish"]
    offered = [g for g in eligible if g["finish"]["accepted"]]
    active = [g for g in offered if g["finish"]["accepted"] == "1"]
    phases = ("before", "during", "after", "uninterrupted")
    return dict(straight=len(eligible), swept=sum(bool(g["finish"]["interrupt"]) for g in eligible),
                offered=len(offered), accepted=len(active),
                changed=sum(bool(g["finish"]["audit"]["rerouted"]) for g in active),
                available=sum(bool(g["lookplan"]["audit"]["rerouted"]) for g in offered),
                possible_clean=sum(any(int(g[a]["clean"]) for a in ("spinhold", "look", "lookplan")) for g in batch),
                **{p: sum(g["finish"]["audit"]["phase"] == p for g in eligible) for p in phases})


def report(directory, out, verify, workers):
    leg_trial.controller(directory)
    from robot import bend_report, width_pair_report
    from robot.mat_replay import write

    groups = index(out)
    if verify:
        frozen_sweep_audit.audit(directory, out, groups, workers)
    sets = collect(out, groups)
    summary, opportunities = [], []
    for (mode, section), batch in sets.items():
        start = dict(condition=mode, layout=section, n=len(batch))
        opportunities.append(dict(**start, **coverage(batch)))
        for a in (*ARMS, "rate"):
            scores = {k: sum(float(g[a][k]) for g in batch) for k in METRICS}
            summary.append(dict(**start, arm=a, **scores))
            if section in ("original", "shift") and a in ("spinhold", "lookplan", "finish", "rate"):
                print(mode, section, a, *(round(v, 2) for v in scores.values()))
    _, pairs = bend_report.summarize(sets, ARMS)
    contrasts = [("finish", a) for a in (*ARMS, "rate") if a != "finish"]
    intervals = width_pair_report.intervals(sets, seed=356, contrasts=contrasts, metrics=METRICS)
    for name, rows in (("summary", summary), ("coverage", opportunities), ("pairs", pairs),
                       ("intervals", list(intervals))):
        write(out / f"{name}.tsv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297")
    parser.add_argument("out", type=Path)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    report(args.directory, args.out, args.audit, args.workers)
