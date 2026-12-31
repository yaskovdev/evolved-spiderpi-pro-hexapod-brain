"""Exp351. Pair interventions on the same draw, including missing marks and stopped approaches."""
import argparse
from pathlib import Path

from robot import leg_trial, weak_audit, weak_trial as trial


def index(prior, out):
    from robot import staged_report

    groups = staged_report.index(out, schedule=trial.batches, draw=trial.passage.draw)
    old = staged_report.index(prior, schedule=trial.transport.batches, draw=trial.passage.draw,
                              arms=trial.transport.ARMS)
    for key, rows in old.items():
        if key[0] in ("view-mid-ordinary", "view-mid-silent"):
            groups[key] = {a: rows[a] for a in trial.staged_trial.ARMS}
    for (_, layout, seed), rows in groups.items():
        ref = groups["view-mid-ordinary", layout, seed]["region"]
        for k in ("walk", "heading", "distance", "offset", "masked", "hidden", "ghost"):
            if ref[k] != rows["region"][k]:
                raise ValueError("unmatched passage")
    return groups


def attach(groups, prior, out):
    from robot import guard_report, region_report, speed_loop_report

    events = speed_loop_report.indexed(out / "audit.tsv")
    old = speed_loop_report.indexed(prior / "audit.tsv")
    for key, rows in groups.items():
        mode = key[0].split("-")[-1]
        for arm, row in rows.items():
            record = events[(*key, arm)]
            if mode in weak_audit.REFERENCES and any(record[k] != v for k, v in old[(*key, arm)].items()):
                raise ValueError("changed control audit")
            if bool(record["departure"]) != bool(row["bend"]) or bool(record["before_touch"]) != bool(row["first_s"]):
                raise ValueError("wrong echo coverage")
            row["echo"] = record
            row["changes"] = dict.fromkeys(weak_audit.baselines(mode))
    for r in guard_report.read(out / "switches.tsv"):
        condition, layout, seed = region_report.key(r)
        arm, base = r["arm"], r["base"]
        row = groups[condition, layout, seed][arm]
        other = groups[f"view-mid-{base}", layout, seed][arm]
        if row["changes"][base] is not None:
            raise ValueError("duplicate comparison")
        read, action = r["first_read"], r["first_action"]
        if action and (not read or int(read) > int(action)):
            raise ValueError("action before changed sonar")
        if not action and any(row[k] != other[k] for k in
                              ("seconds", "stop", "touch", "contact_s", "loaded", "hit", "clean", "any_load")):
            raise ValueError("changed outcome without changed action")
        row["changes"][base] = r
    if any(None in row["changes"].values() for g in groups.values() for row in g.values()):
        raise ValueError("missing comparison")


def comparisons(groups, sets):
    from robot import four_post_report, passage_report, width_pair_report

    for (condition, layout), batch in sets.items():
        mode = condition.split("-")[-1]
        pairs = list(passage_report.CONTRASTS)
        pairs.extend((arm, "still") for arm in passage_report.CANDIDATES)
        paired = [g.copy() for g in batch]
        for base in weak_audit.baselines(mode):
            for arm in trial.staged_trial.ARMS:
                name = f"{arm}-{base}"
                pairs.append((arm, name))
                for g in paired:
                    ref = g["region"]
                    g[name] = groups[f"view-mid-{base}", ref["layout"], int(ref["seed"])][arm]
        for r in width_pair_report.intervals({(condition, layout): paired}, seed=351,
                                             contrasts=pairs, metrics=four_post_report.METRICS):
            a, b, m = r["arm"], r["base"], r["metric"]
            delta = [float(g[a][m]) - float(g[b][m]) for g in paired]
            yield dict(**r, increased=sum(x > 0 for x in delta), decreased=sum(x < 0 for x in delta))


def coverage(sets):
    for (condition, layout), batch in sets.items():
        for arm in trial.staged_trial.ARMS:
            rows = [g[arm] for g in batch]
            events = [r["echo"] for r in rows]
            counts = {}
            for k in ("samples", "raw_post", "post", "before_departure", "in_scan", "before_touch", "raw_burst", "burst"):
                values = [int(r[k]) for r in events if r[k]]
                counts[k] = sum(values)
                counts[k + "_starts"] = sum(x > 0 for x in values)
            for base in rows[0]["changes"] or ("",):
                changes = [r["changes"][base] for r in rows] if base else []
                yield dict(condition=condition, layout=layout, arm=arm, base=base, n=len(rows),
                           departures=sum(bool(r["departure"]) for r in events),
                           touch=sum(bool(r["first_s"]) for r in rows), **counts,
                           readings=sum(bool(r["first_read"]) for r in changes),
                           changed=sum(bool(r["first_action"]) for r in changes))


def report(directory, prior, out, verify, workers):
    leg_trial.controller(directory)
    from robot import staged_report
    from robot.mat_replay import write

    groups = index(prior, out)
    if verify:
        weak_audit.audit(directory, prior, out, groups, workers)
    sets = staged_report.collect(groups, out)
    attach(groups, prior, out)
    summary, pairs = staged_report.summarize(sets)
    for name, rows in (("summary", summary), ("pairs", pairs), ("coverage", list(coverage(sets))),
                       ("intervals", list(comparisons(groups, sets)))):
        write(out / f"{name}.tsv", rows)
    print(len(groups), "starts,", len(groups) * len(trial.staged_trial.ARMS), "motions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("prior", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    report(args.directory, args.prior, args.out, args.audit, args.workers)
