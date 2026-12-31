"""Exp379. Count physical opportunities separately from outcomes of a causal intervention."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from robot import clear_stop_audit, clear_stop_trial as trial, early_trial, frozen_sweep_report
from robot import leg_trial, rank_report, rank_trial

ARMS = (*early_trial.prior.CONTROLS, "forward", "late")
METRICS = (*rank_report.METRICS, "held", "held_clean")


def totals(batch, arm):
    scores = rank_report.totals(batch, arm)
    held = np.array([float(g[arm]["loaded"]) >= .5 for g in batch])
    return np.column_stack((scores, held, held & (scores[:, rank_report.METRICS.index("touch")] == 0.)))


def opportunity(grid):
    from robot import return_body

    # Latest poll first. A later clear descent need not imply an earlier one is clear.
    clear = [r for r in grid if not int(r["touch"])]
    held = [r for r in clear if float(r["loaded"]) >= .5]
    decisions = [r for r in clear if int(r["cut"]) > 0 and int(r["cut"]) % return_body.HZ == 0]
    lead = int(clear[0]["lead_ms"]) if clear else None
    reversal = any(int(r["touch"]) for r in grid[int(clear[0]["back"]) + 1:]) if clear else False
    return dict(polls=len(grid), clear=len(clear), last=int(bool(grid) and not int(grid[0]["touch"])),
                latest_ms=lead, held=len(held), decisions=len(decisions),
                held_decisions=sum(float(r["loaded"]) >= .5 for r in decisions),
                reversal=int(reversal))


def assign(g, start, branches):
    from robot import echo_clock, region_report

    ref = g["spinhold"]
    end = int(start["end"])
    first = round(float(ref["first_s"]) * 500) if ref["first_s"] else None
    if (start["first"] != (str(first) if first is not None else "")
            or end != round(float(ref["seconds"]) * echo_clock.HZ)):
        raise ValueError("wrong SpinHold baseline")
    polls = trial.polls(end, first)
    alarm = int(start["alarm"]) if start["alarm"] else None
    late = alarm + echo_clock.EVERY if alarm is not None and alarm + echo_clock.EVERY < end else None
    if start["late"] != ("" if late is None else str(late)):
        raise ValueError("late stop went past the original stop")
    expected = set(polls) | ({alarm, late} - {None})
    by_tick = {int(r["cut"]): r for r in branches}
    if by_tick.keys() != expected or len(branches) != len(expected) or len(expected) != int(start["branches"]):
        raise ValueError("missing, duplicate or unexpected cuts")
    for k, r in by_tick.items():
        back = str(polls.index(k)) if k in polls else ""
        lead = str(2 * (first - k * region_report.STEPS)) if first is not None else ""
        if (k >= end or k < 0 or k % echo_clock.EVERY or r["back"] != back or r["lead_ms"] != lead
                or int(r["forward"]) != (k == alarm) or int(r["late"]) != (k == late)
                or int(r["hit"]) or int(r["clean"])):
            raise ValueError("invalid stop branch")
    g["forward"] = by_tick.get(alarm, ref)
    g["late"] = by_tick.get(late, ref)
    g["grid"] = [by_tick[k] for k in polls]
    g["opportunity"] = opportunity(g["grid"])
    g["alarmed"] = alarm is not None
    g["delayed"] = late is not None
    g["early"] = first is not None and alarm is not None and alarm * region_report.STEPS < first


def collect(directory, out, pilot, audit, workers):
    leg_trial.controller(directory)
    from robot import guard_report, region_report

    train = directory.parent / "exp360/train"
    groups = rank_trial.index(train, "train")
    frozen_sweep_report.join(train, groups, extras=())
    starts = guard_report.read(out / "starts.tsv")
    if [region_report.key(r) for r in starts] != list(trial.keys(pilot)):
        raise ValueError("wrong Scatter starts")
    if audit:
        clear_stop_audit.audit(directory, out, starts, workers)
    by_key = defaultdict(list)
    for r in guard_report.read(out / "branches.tsv"):
        by_key[region_report.key(r)].append(r)
    sets, cases = defaultdict(list), []
    for start in starts:
        key = region_report.key(start)
        g = groups[key]
        assign(g, start, by_key.pop(key, []))
        sets[key[0].split("-")[-1]].append(g)
        cases.append(dict(**start, **g["opportunity"]))
    if by_key:
        raise ValueError("unexpected start")
    return sets, cases


def diagnostic(mode, batch):
    contacts = [g for g in batch if int(g["spinhold"]["touch"])]
    rows = [g["opportunity"] for g in contacts]
    lead = [r["latest_ms"] for r in rows if r["latest_ms"] is not None]
    counts = {k: sum(r[k] > 0 for r in rows)
              for k in ("polls", "clear", "last", "reversal", "held", "decisions", "held_decisions")}
    return dict(mode=mode, n=len(batch), contacts=len(rows), **counts,
                median_ms=np.median(lead) if lead else None, alarms=sum(g["alarmed"] for g in batch),
                early=sum(g["early"] for g in contacts), on_contact=sum(g["alarmed"] for g in contacts),
                delayed=sum(g["delayed"] for g in batch))


def profile(mode, batch):
    for back in range(11):
        rows = [g["grid"][back] for g in batch if back < len(g["grid"])]
        clear = [r for r in rows if not int(r["touch"])]
        leads = [int(r["lead_ms"]) for r in rows]
        if rows:
            yield dict(mode=mode, back=back, n=len(rows), clear=len(clear), min_ms=min(leads),
                       median_ms=np.median(leads), max_ms=max(leads),
                       held=sum(float(r["loaded"]) >= .5 for r in clear))


def report(directory, out, pilot, audit, workers):
    sets, cases = collect(directory, out, pilot, audit, workers)
    from robot.mat_replay import write

    rng = np.random.default_rng(379)
    samples = {}
    for mode, batch in sets.items():
        n = len(batch)
        w = rng.multinomial(n, np.full(n, 1. / n), size=10000).astype(float)
        base = totals(batch, "spinhold")
        samples[mode] = {a: w @ (totals(batch, a) - base) for a in ("forward", "late")}
    sets["both+mixed"] = sets["both"] + sets["mixed"]
    samples["both+mixed"] = {a: v + samples["mixed"][a] for a, v in samples["both"].items()}
    scores, intervals, changes = [], [], []
    for mode, batch in sets.items():
        base = totals(batch, "spinhold")
        for a in ARMS:
            x = totals(batch, a)
            info = dict(mode=mode, n=len(batch), arm=a)
            scores.append(dict(**info, **dict(zip(METRICS, x.sum(axis=0), strict=True))))
            if a not in samples[mode]:
                continue
            low, high = np.percentile(samples[mode][a], [2.5, 97.5], axis=0)
            for i, metric in enumerate(METRICS):
                d = x[:, i] - base[:, i]
                intervals.append(dict(**info, metric=metric, net=d.sum(), low=low[i], high=high[i]))
                if metric != "contact_s":
                    changes.append(dict(**info, metric=metric, added=(d > 0).sum(), lost=(d < 0).sum()))
    rows = [diagnostic(mode, batch) for mode, batch in sets.items()]
    print(rows[-1])
    write(out / "cases.tsv", cases)
    write(out / "diagnostic.tsv", rows)
    write(out / "profile.tsv", [r for mode, batch in sets.items() for r in profile(mode, batch)])
    write(out / "summary.tsv", scores)
    write(out / "intervals.tsv", intervals)
    write(out / "changes.tsv", changes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    report(args.directory, args.out, args.pilot, args.audit, args.workers)
