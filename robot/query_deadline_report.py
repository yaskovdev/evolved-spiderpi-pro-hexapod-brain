"""Exp447. Compare frozen sensor-only choices at the same actual deadline, including the descent."""
import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from zipfile import Path as ZipPath, ZipFile

import numpy as np

from robot import approach_deadline_report as clocks, body_query_report as prior, flank_report, leg_trial
from robot import post_ambiguity_report, search_drift, search_drift_lock

EXTENDED = "12151512f117541392e3593a9cb950c660ff8bf1d83eeb5e196229d9712fff05"
SHORT = "fda513a50a259f71e528ef15801f8e6ef069eef027f5cc475203ad33a8a0c57d"
DRIFT = "ad7f6b4300eefc1285ec2887338827078275dd2a1f439b53c0bee1de9a20c86c"
DIFFERENCES = (("field", "retry"), ("min", "field"), ("field", "yaw"), ("plus", "rate"))


def archive(path, expected):
    if sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"not the published archive: {path}")
    return ZipFile(path)


def choices(data):
    with archive(data / "exp445.zip", SHORT) as z:
        rows = clocks.read([ZipPath(z, "exp445/main/routes.tsv")])
    for number, expected in ((445, search_drift_lock.REFERENCE), (446, DRIFT)):
        with archive(data / f"exp{number}-fixed.zip", expected) as z:
            fixed = clocks.read([ZipPath(z, f"exp{number}/fixed.tsv")])
        if fixed.keys() != rows.keys():
            raise ValueError("different start populations")
        for key, r in fixed.items():
            if any(rows[key][k] != r[k] for k in r.keys() & rows[key].keys()):
                raise ValueError(f"different departure or shared decision: {key}")
            rows[key].update(r)
    return rows


def paired(cases, methods):
    for stamp, pair in cases.items():
        if len(pair) == 1:
            continue
        (a, x, left), (b, y, right) = pair
        for clock in clocks.CLOCKS:
            common = left[clock] & right[clock]
            for method in methods:
                label = clocks.label(clock, method)
                p, q = x[label], y[label]
                if any(p[k] != q[k] for k in ("arm", "goal", "bend")):
                    raise ValueError(f"different route on identical histories: {stamp}")
                opposite = int(p["clean"]) * int(q["touch"]) + int(q["clean"]) * int(p["touch"])
                both = int(p["clean"]) * int(q["clean"])
                # Retry can retain the original bend, outside the menu of 21 fixed paths.
                if both and p["arm"] != "spinhold" and p["arm"] not in common:
                    raise ValueError("missing shared path")
                yield dict(inputs=stamp, a="-".join(map(str, a)), b="-".join(map(str, b)), clock=clock,
                           arm=method, route=p["arm"], clean=both, opposite=opposite, common=len(common))


def collect(data, rows, methods):
    starts, histories = post_ambiguity_report.load(data / "exp429.zip", data / "exp429-offers.zip")
    if rows.keys() != starts.keys():
        raise ValueError("unmatched choices")
    with archive(data / "exp444.zip", EXTENDED) as z:
        extended = clocks.read([ZipPath(z, "exp444/main/extended.tsv")], "request")
    groups, repeated = defaultdict(list), defaultdict(list)
    for key, case in starts.items():
        room, layout, seed = key
        r = rows[key]
        ref = case["retry"]
        if any(r[k] != ref[k] for k in ("schedule", "departure", "inputs")):
            raise ValueError("unmatched Retry history")
        post_ambiguity_report.approach(case, histories[room])
        batch, clean = clocks.endings(case, r, extended, key, methods)
        if r["inputs"]:
            if any(batch[m]["inputs"] != r["inputs"] for m in methods):
                raise ValueError("different short motion prefix")
            repeated[r["inputs"]].append((key, batch, clean))
            groups["turn" if r["schedule"] == "turn" else "step", "all"].append(batch)
        stream = layout.split("-")[1]
        for scope in ((stream, room), (stream, "all"), ("all", "all")):
            groups[scope].append(batch)
    if extended or len(repeated) != 786 or sum(map(len, repeated.values())) != 882:
        raise ValueError("unmatched continuations or missing departures")
    return groups, list(paired(repeated, methods))


def arrivals(batch, arm):
    # The decision time counts only if the completed descent was a clean hit.
    seconds = [float(g[arm]["seconds"]) for g in batch if int(g[arm]["clean"])]
    times = np.ceil(seconds).astype(int)
    if (times < 0).any() or (times > clocks.study.LONG).any():
        raise ValueError("rest outside the walk")
    return np.bincount(times, minlength=clocks.study.LONG + 1).cumsum()


def curves(groups, arms):
    for (stream, room), batch in groups.items():
        by_arm = {arm: arrivals(batch, clocks.label("finish", arm)) for arm in arms}
        for second, counts in enumerate(zip(*by_arm.values(), strict=True)):
            yield dict(stream=stream, room=room, n=len(batch), second=second, **dict(zip(arms, counts, strict=True)))


def gain(g, clock, arm):
    late, short = g[clocks.label(clock, arm)], g[arm]
    return {m: float(late[m]) - float(short[m]) for m in prior.METRICS}


def interactions(groups):
    # Form both differences within each start, before resampling the draws.
    compared = {m for pair in DIFFERENCES for m in pair}
    for clock in ("late", "finish"):
        gains = {scope: [dict(region=g["region"], **{m: gain(g, clock, m) for m in compared}) for g in batch]
                 for scope, batch in groups.items()}
        for r in prior.intervals(gains, DIFFERENCES, seed=447):
            yield dict(clock=clock, **r)


def comparisons(arms):
    for clock in clocks.CLOCKS:
        for base in arms:
            if base != "field":
                yield clocks.label(clock, "field"), clocks.label(clock, base)
        for a, b in (("min", "field"), ("plus", "rate")):
            yield clocks.label(clock, a), clocks.label(clock, b)
        if clock != "short":
            for arm in arms:
                yield clocks.label(clock, arm), arm


def report(data, out):
    from robot import body_query, midpost_report, path_maps_report
    from robot.mat_replay import write

    original = (*prior.APPROACHES, *body_query.METHODS)
    methods = (*original, *(m for m in search_drift.METHODS if m not in original))
    arms = (*clocks.study.BASES, *methods)
    labels = [clocks.label(c, a) for c in clocks.CLOCKS for a in arms]
    rows = choices(data)
    groups, pairs = collect(data, rows, methods)
    short = {k: v for k, v in groups.items() if k[0] != "turn"}
    full = {k: v for k, v in short.items() if k[0] != "step"}
    with ZipFile(data / "exp445.zip") as z:
        midpost_report.check_prior(ZipPath(z, "exp445/main/summary.tsv"), short, prior.METRICS,
                                   (*clocks.study.BASES, *original), ignore=("reveal",))
    controls = [clocks.label(c, a) for c in clocks.CLOCKS for a in (*clocks.study.BASES, *prior.APPROACHES)]
    with ZipFile(data / "exp444.zip") as z:
        ignore = [clocks.label(c, a) for c in clocks.CLOCKS for a in clocks.SURVEYS]
        midpost_report.check_prior(ZipPath(z, "exp444/main/summary.tsv"), full, clocks.METRICS, controls, ignore=ignore)
    contrasts = list(comparisons(arms))
    out.mkdir(parents=True, exist_ok=True)
    write(out / "routes.tsv", list(rows.values()))
    write(out / "summary.tsv", list(flank_report.totals(groups, clocks.METRICS, arms=labels)))
    write(out / "pairs.tsv", pairs)
    write(out / "curves.tsv", list(curves(groups, arms)))
    write(out / "costs.tsv", list(clocks.costs(groups, arms=arms)))
    write(out / "changes.tsv", list(path_maps_report.changes(groups, contrasts)))
    write(out / "intervals.tsv", list(prior.intervals(groups, contrasts, seed=447)))
    write(out / "interactions.tsv", list(interactions(groups)))
    print(len(rows), "starts,", len(labels), "clock and policy combinations,", len(pairs), "paired comparisons")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    leg_trial.controller(args.directory)
    report(args.data, args.out)
