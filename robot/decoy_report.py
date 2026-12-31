"""Exp374. Paired sensor effects and common clean first choices, not a hindsight policy."""
import argparse
from collections import defaultdict
import math
from pathlib import Path

from robot import decoy_audit, decoy_trial as trial, frozen_sweep_report, leg_trial

METRICS = frozen_sweep_report.METRICS


def compare(a, b, paths, same):
    refs = a["spinhold"], b["spinhold"]
    both = all(r["bend"] for r in refs)
    if same and (not both or any(refs[0][k] != refs[1][k] for k in ("goal", "bend"))):
        raise ValueError("different decisions on identical input histories")
    left, right = ([p for p in paths if p in g and int(g[p]["clean"])] for g in (a, b))
    common = [p for p in left if p in right]
    split = any(int(x["clean"]) and int(y["touch"]) for x, y in (refs, refs[::-1]))
    return dict(both=int(both), same=int(same), split=int(split), left=",".join(left), right=",".join(right),
                common=",".join(common), shared=int(bool(common)), disjoint=int(bool(left and right and not common)),
                wide_only=int(bool(common) and all(p.startswith("wide") for p in common)))


def matches(out, groups, paths):
    from robot import guard_report, post_pair_report

    histories = post_pair_report.load(out / "histories.npz")
    if histories.keys() != {k for k, g in groups.items() if g["spinhold"]["bend"]}:
        raise ValueError("missing or spurious departure")
    expected = {(condition, seed) for condition, _, seed in groups}
    for event in guard_report.read(out / "twins.tsv"):
        condition, seed = event["condition"], int(event["seed"])
        expected.remove((condition, seed))
        keys = [(condition, f"{side}-twin", seed) for side in trial.SIDES]
        same = all(k in histories for k in keys) and post_pair_report.same_inputs(*(histories[k] for k in keys))
        pair = compare(*(groups[k] for k in keys), paths, same)
        refs = [groups[k]["spinhold"] for k in keys]
        contact = min((float(r["first_s"]) for r in refs if r["first_s"]), default=None)
        if ((contact is None) != (not event["first_s"]) or
                contact is not None and not math.isclose(contact, float(event["first_s"]), abs_tol=1e-10)):
            raise ValueError("wrong first contact in the matched rooms")
        if contact is not None and (event["same_reports"] not in ("0", "1") or
                                    event["same_reports"] == "1" and event["same_motion"] != "1"):
            raise ValueError("incomplete pre-contact evidence")
        yield dict(**event, **pair)
    if expected:
        raise ValueError("missing room pair")


def common_choices(pairs, paths):
    for mode in trial.MODES:
        same = [r for r in pairs if r["condition"] == f"view-mid-{mode}" and r["same"]]
        splits = [r for r in same if r["split"]]
        through = [r for r in splits if r["same_reports"] == "1"]
        for name, cases in (("same", same), ("split", splits), ("through", through)):
            choices = [r["common"].split(",") if r["common"] else [] for r in cases]
            for path in paths:
                yield dict(mode=mode, subset=name, arm=path, n=len(cases),
                           possible=sum(map(bool, choices)), common=sum(path in c for c in choices),
                           only=sum(c == [path] for c in choices))


def transitions(counts, a, b):
    counts["clean_to_contact"] += int(a["clean"]) * int(b["touch"])
    counts["contact_to_clean"] += int(a["touch"]) * int(b["clean"])
    counts["safe_stop_to_contact"] += (a["stop"] in ("near", "timeout", "decline")
                                       and not int(a["touch"]) and int(b["touch"]))
    for metric in METRICS[:-1]:
        delta = int(b[metric]) - int(a[metric])
        counts["added_" + metric] += delta > 0
        counts["lost_" + metric] += delta < 0


def reversals(groups):
    for mode in trial.MODES:
        batch = [g for (condition, layout, _), g in groups.items()
                 if condition == "view-mid-" + mode and layout.endswith("-twin")]
        for arm in trial.CONTROLS:
            if arm == "spinhold":
                continue
            counts = defaultdict(int)
            for g in batch:
                transitions(counts, g[arm], g["spinhold"])
            yield dict(mode=mode, base=arm, arm="spinhold", n=len(batch), **counts)


def switches(out, groups):
    from robot import guard_report, region_report

    counts = defaultdict(lambda: defaultdict(int))
    seen = set()
    for event in guard_report.read(out / "switches.tsv"):
        c, seed, side = event["condition"], int(event["seed"]), event["side"]
        base, stream, arm = (event[k] for k in ("base", "stream", "arm"))
        key = c, seed, side, base, stream, arm
        if key in seen or (base, stream) not in decoy_audit.EDGES or arm not in trial.CONTROLS:
            raise ValueError(f"unexpected sensor pair: {key}")
        seen.add(key)
        a, b = (groups[c, f"{side}-{s}", seed][arm] for s in (base, stream))
        tick = int(event["first_action"]) if event["first_action"] else None
        touch = min((round(float(r["first_s"]) * 500) for r in (a, b) if r["first_s"]), default=None)
        early = tick is not None and (touch is None or tick * region_report.STEPS <= touch)
        if (tick is not None and (not event["first_read"] or int(event["first_read"]) > tick)
                or event["first_touch_sample"] != ("" if touch is None else str(touch))
                or int(event["before_contact"]) != early):
            raise ValueError("changed motion before a new report or wrong event order")
        total = counts[c, base, stream, arm]
        total["n"] += 1
        total["read"] += bool(event["first_read"])
        total["motion"] += tick is not None
        total["early"] += early
        total["route_status"] += bool(a["bend"]) != bool(b["bend"])
        total["bend"] += bool(a["bend"] and b["bend"] and a["bend"] != b["bend"])
        transitions(total, a, b)
        for metric in METRICS[:-1]:
            delta = int(b[metric]) - int(a[metric])
            if delta and (tick is None or metric == "touch" and not early):
                raise ValueError(f"unexplained {metric}: {key}")
    if len(seen) * len(trial.STREAMS) != len(groups) * len(decoy_audit.EDGES) * len(trial.CONTROLS):
        raise ValueError("missing sensor comparisons")
    for (c, base, stream, arm), total in counts.items():
        yield dict(condition=c, base=base, stream=stream, arm=arm, **total)


def totals(groups):
    from robot import early_routes, leg_report

    sets = defaultdict(list)
    for (condition, layout, _), g in groups.items():
        sets[condition, layout.split("-")[1]].append(g)
    for (condition, stream), batch in sets.items():
        paths = tuple(early_routes.PATHS) if stream == "twin" else ()
        for arm in (*trial.CONTROLS, *paths):
            rows = [g[arm] for g in batch if arm in g]
            if not rows:
                continue
            scores = leg_report.totals(rows)
            scores.update(contact_s=sum(float(r["contact_s"]) for r in rows),
                          any_load=sum(r["any_load"] for r in rows), any_clean=sum(r["any_clean"] for r in rows),
                          forced_on=sum(r["stop"] != "rest" and float(r["loaded"]) >= .5 for r in rows))
            yield dict(condition=condition, stream=stream, arm=arm, **scores)


def intervals(groups):
    from robot import width_pair_report

    paired = defaultdict(dict)
    for (condition, layout, seed), group in groups.items():
        side, stream = layout.split("-")
        block = paired[condition, "streams"].setdefault((seed, side), {})
        for arm in trial.CONTROLS:
            block[f"{stream}-{arm}"] = group[arm]
        if stream == "twin":
            block["region"] = group["region"]
    sets = {k: list(b.values()) for k, b in paired.items()}
    pairs = [(f"{s}-{a}", f"{base}-{a}") for base, s in decoy_audit.EDGES for a in trial.CONTROLS]
    pairs.extend(("twin-spinhold", f"twin-{a}") for a in trial.CONTROLS if a != "spinhold")
    return width_pair_report.intervals(sets, seed=374, contrasts=pairs, metrics=METRICS)


def fixed_routes(groups, paths):
    """Supplement the conditional path table with a comparison including every non-departure."""
    sets = defaultdict(list)
    for (condition, layout, _), g in groups.items():
        if not layout.endswith("-twin"):
            continue
        ref = g["spinhold"]
        if any((arm in g) != bool(ref["bend"]) for arm in paths):
            raise ValueError("missing path or departure")
        batch = {"region": g["region"]}
        for arm in ("spinhold", *paths):
            row = g.get(arm, ref)
            batch[arm] = dict(row, timeout=int(row["stop"] == "timeout"))
        sets[condition, "twin"].append(batch)
    return sets


def fixed_report(out, groups, paths):
    from robot import width_pair_report
    from robot.mat_replay import write

    sets = fixed_routes(groups, paths)
    metrics = (*METRICS, "timeout")
    rows = []
    for (condition, _), batch in sets.items():
        for arm in ("spinhold", *paths):
            counts = defaultdict(int)
            for g in batch:
                transitions(counts, g["spinhold"], g[arm])
            totals = {m: sum(float(g[arm][m]) for g in batch) for m in metrics}
            rows.append(dict(condition=condition, arm=arm, n=len(batch), **totals, **counts))
    pairs = [(a, "spinhold") for a in paths]
    write(out / "fixed.tsv", rows)
    write(out / "fixed-intervals.tsv", list(width_pair_report.intervals(sets, seed=374, contrasts=pairs,
                                                                       metrics=metrics)))


def report(directory, out, pilot):
    leg_trial.controller(directory)
    from robot import early_routes
    from robot.mat_replay import write

    groups = trial.index(out, pilot)
    frozen_sweep_report.join(out, groups, extras=())
    pairs = list(matches(out, groups, early_routes.PATHS))
    summary = list(totals(groups))
    common = list(common_choices(pairs, early_routes.PATHS))
    fixed_report(out, groups, early_routes.PATHS)
    for name, rows in (("summary", summary), ("matches", pairs), ("common", common),
                       ("motions", list(switches(out, groups))), ("reversals", list(reversals(groups))),
                       ("intervals", list(intervals(groups)))):
        write(out / f"{name}.tsv", rows)
    for r in summary:
        if r["arm"] == "spinhold":
            print(r["condition"], r["stream"], r["n"], *(r[k] for k in METRICS))
    for mode in trial.MODES:
        selected = [r for r in pairs if r["condition"] == "view-mid-" + mode and r["same"]]
        splits = [r for r in selected if r["split"]]
        print(mode, "same", len(selected), "splits", len(splits),
              "through contact", sum(r["same_reports"] == "1" for r in splits),
              "shared", sum(r["shared"] for r in splits), "wide only", sum(r["wide_only"] for r in splits))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    report(args.directory, args.out, args.pilot)
