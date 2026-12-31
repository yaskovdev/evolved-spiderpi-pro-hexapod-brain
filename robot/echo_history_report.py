"""Exp392. Separate transport, age on receipt and prediction of the next two board reads."""
import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean

from robot import command_clock, echo_history as history, paired_report
from robot.mat_replay import write
from spider import world2d

CAPACITIES = (1, 5, 12)


def predict(rows):
    for r in rows:
        estimates = {}
        for field in ("last", "history"):
            training = [x["target"] for x in rows if x["walk"][1:] != r["walk"][1:] and x[field] == r[field]]
            p = (sum(training) + 1) / (len(training) + 2)
            estimates.update({f"n_{field}": len(training), f"p_{field}": p, f"loss_{field}": (p - r["target"]) ** 2})
        yield dict(**r, **estimates)


def scores(predictions):
    for name in ("all", "long", "after_short", "short"):
        walks = defaultdict(list)
        for r in predictions:
            if (name == "all" or name == "long" and not r["last"] or name == "after_short" and r["history"] == 2
                    or name == "short" and r["last"]):
                walks[r["walk"]].append(r)
        for pair in ("all", *sorted({w[1:] for w in walks})):
            subset = [v for k, v in walks.items() if pair in ("all", k[1:])]
            if subset:
                last, packet = (mean(mean(x[f"loss_{f}"] for x in group) for group in subset)
                                for f in ("last", "history"))
                yield dict(group=name, pair=pair, walks=len(subset), n=sum(map(len, subset)),
                           positive=sum(r["target"] for group in subset for r in group),
                           last=last, history=packet, saved=last - packet)


def measure(tables, key, reads, replies, sources, bursts):
    for capacity in CAPACITIES:
        row = dict(**key, capacity=capacity)
        for drop in (None, *(r["decision"] for r in replies[1:-1])):
            batch = list(history.packets(reads, replies, sources, capacity, omit=drop))
            delivered = list(history.arrivals(batch))
            runs = list(history.arrivals_by_run(bursts, delivered))
            missed = [r for r in runs if not r["possible"]]
            missing = sum(p["missing"] for p in batch)
            if len(delivered) + missing != sources[-1] or len({p["seq"] for p in delivered}) != len(delivered):
                raise ValueError("inconsistent stream")
            tables["coverage"].append(dict(**row, omit=drop, snapshots=len(batch), polls=sources[-1],
                                           delivered=len(delivered), lost=missing,
                                           runs=sum(bool(r["received"]) for r in runs),
                                           recent=sum(bool(r["received"]) and r["max_ms"] <= 400 for r in missed)))
            if drop is not None:
                continue
            if capacity == 1:
                for r, p in zip(replies, delivered, strict=True):
                    if not r["fresh"] or p["raw"] is None or min(max(p["raw"], .02), world2d.SONAR_MAX) != r["reading"]:
                        raise ValueError("latest reading differs from log")
                if any(not r["certain"] <= bool(r["received"]) <= r["possible"] for r in runs):
                    raise ValueError("incompatible short run")
            tables["arrivals"].extend(dict(**row, **r) for r in delivered)
            tables["runs"].extend(dict(**row, **r) for r in runs)
            if capacity == 12:
                yield from history.windows(batch, reads)


def bounds(tables):
    # A walk with several possible source sequences is still one walk.
    turns = defaultdict(list)
    for r in tables["arrivals"]:
        if r["raw"] is not None and 0 < r["raw"] < world2d.SONAR_MAX:
            turns[r["slack_ms"], r["capacity"], r["walk"], r["schedule"]].append(r)
    for slack, capacity, skip in product(command_clock.SLACK_MS, CAPACITIES, (False, True)):
        by_walk = defaultdict(list)
        metrics = ("snapshots", "polls", "delivered", "lost", "runs", "recent")
        for r in tables["coverage"]:
            if (r["slack_ms"], r["capacity"], r["omit"] is not None) != (slack, capacity, skip):
                continue
            values = {k: r[k] for k in metrics}
            if not skip:
                valid = turns[slack, capacity, r["walk"], r["schedule"]]
                values.update(valid=len(valid), turned=sum(abs(p["turn_deg"]) > 8 for p in valid),
                              short_turned=sum(abs(p["turn_deg"]) > 8 and history.short(p["raw"]) for p in valid))
            by_walk[r["walk"]].append(values)
        result = dict(slack_ms=slack, capacity=capacity, omit_each=int(skip), walks=len(by_walk),
                      scenarios=sum(map(len, by_walk.values())))
        for k in metrics + (() if skip else ("valid", "turned", "short_turned")):
            for suffix, limit in (("min", min), ("max", max)):
                result[f"{k}_{suffix}"] = sum(limit(x[k] for x in rows) for rows in by_walk.values())
        yield result


def replay(directory, out):
    tables, forecasts = defaultdict(list), defaultdict(list)
    for folder in paired_report.approaches(directory):
        body, decisions = paired_report.decisions(folder)
        commands = list(command_clock.commands(body, decisions))
        for slack in command_clock.SLACK_MS:
            reads = history.samples(body, slack)
            replies = list(command_clock.echoes(reads, commands))
            bursts = list(command_clock.bursts(reads, replies))
            schedules = list(history.schedules(replies))
            if not schedules:
                raise ValueError("no compatible snapshot sequence")
            for i, sources in enumerate(schedules):
                key = dict(walk=folder.name, slack_ms=slack, schedule=i)
                rows = list(measure(tables, key, reads, replies, sources, bursts))
                for extreme, seq in (("early", schedules[0]), ("late", schedules[-1])):
                    if sources == seq:
                        forecasts[slack, extreme].extend(dict(walk=folder.name, **r) for r in rows)
    for (slack, extreme), rows in forecasts.items():
        key = dict(slack_ms=slack, source_choice=extreme)
        predictions = list(predict(rows))
        tables["forecasts"].extend(dict(**key, **r) for r in predictions)
        for r in scores(predictions):
            tables["scores"].append(dict(**key, **r))
            if r["pair"] == "all":
                print(slack, extreme, r["group"], r["n"], r["positive"], round(r["saved"], 6))
    tables["bounds"] = list(bounds(tables))
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        write(out / f"{name}.tsv", rows)
    print({k: len(rows) for k, rows in tables.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    replay(args.directory, args.out)
