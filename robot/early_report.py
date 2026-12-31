"""Exp359. Count clean alternatives and common choices, not a selector that knows the room."""
import argparse
from collections import defaultdict
import math
from pathlib import Path

import numpy as np

from robot import early_trial as trial, frozen_sweep_report, leg_trial


def index(out, *, schedule=trial.keys, draw=trial.prior.draw, alternatives=None, paths=None, seconds=trial.SECONDS):
    from robot import early_routes, leg_report, speed_loop_report

    rows = speed_loop_report.indexed(out / "returns.tsv")
    if paths is None:
        paths = early_routes.PATHS
    groups = {}
    for key in schedule():
        _, layout, seed = key
        start, posts, mask, ghost = draw(seed, layout)
        g = groups[key] = {a: rows.pop((*key, a)) for a in trial.prior.CONTROLS}
        ref = g["spinhold"]
        if (not np.isclose(float(ref["distance"]), start["dx"]) or float(ref["offset"]) != posts[0][1]
                or float(ref["heading"]) != math.remainder(math.radians(start["heading"]), math.tau)
                or ref["masked"] != "".join(map(str, mask.astype(int))) or int(ref["ghost"]) != ghost
                or int(ref["hidden"]) != mask.all() or ref["walk"] != str(seed)):
            raise ValueError("wrong start or mask")
        if ref["bend"] and (alternatives is None or alternatives(key)):
            for a in paths:
                first, _ = early_routes.PATHS[a]
                r = g[a] = rows.pop((*key, a))
                if (float(r["bend"]) != first or any(r[k] != ref[k] for k in
                        ("goal", "used", "scan_s", "gap", "intrusion_cm", "trigger_tick", "mark_tick"))):
                    raise ValueError(f"different scan, endpoint or offset: {key} {a}")
        for a, r in g.items():
            if any(r[k] != ref[k] for k in ("walk", "heading", "distance", "masked", "offset", "ghost", "hidden")):
                raise ValueError("unpaired starts")
            if r["stop"] not in leg_report.STOPS or (r["stop"] == "still") != (a == "still"):
                raise ValueError("invalid stop")
            if float(r["seconds"]) > seconds or r["stop"] in ("timeout", "still") and float(r["seconds"]) != seconds:
                raise ValueError("wrong deadline")
    if rows:
        raise ValueError("unexpected route or motion without a departure")
    return groups


def opportunities(g, paths):
    from robot import return_body

    ref = g["spinhold"]
    fixed = [a for a in paths if ref["bend"] and int(g[a]["clean"])]
    wide = [a for a in fixed if a.startswith("wide")]
    other = [a for a in fixed if a not in wide]
    extra = bool(wide and not other and not int(ref["clean"]))
    outside = [a for a in wide if g[a]["audit"]["crossing"] in ("near", "far")]
    options = ["spinhold", *paths] if ref["bend"] else ["spinhold"]
    earliest = min((float(g[a]["seconds"]) for a in options if int(g[a]["clean"])), default=np.inf)
    return dict(departed=int(bool(ref["bend"])), fixed=",".join(fixed),
                possible=int(bool(fixed) or int(ref["clean"])),
                possible40=int(earliest <= 40), done40=int(earliest + return_body.SETTLE <= 40),
                safe=int(any(not int(g[a]["touch"]) for a in options)), wide_only=int(extra),
                wide_outside=int(extra and bool(outside)), outside=",".join(outside),
                rescued=int(int(ref["touch"]) and bool(fixed)))


def shared(original, shift, same):
    a, b = (set(row["fixed"].split(",")) if row["fixed"] else set() for row in (original, shift))
    both = original["departed"] and shift["departed"]
    if same and not both:
        raise ValueError("identical departures need two complete histories")
    return dict(both=both, same=int(same), common=",".join(sorted(a & b)),
                shared=int(bool(a & b)), disjoint=int(bool(a and b and not a & b)))


def summarize(out, groups):
    from robot import bend_report, early_routes, post_pair_report, return_body, width_pair_report
    from robot.mat_replay import write

    paths = tuple(early_routes.PATHS)
    histories = post_pair_report.load(out / "histories.npz")
    if histories.keys() != {k for k, g in groups.items() if g["spinhold"]["bend"]}:
        raise ValueError("missing or extra departure")
    frozen_sweep_report.join(out, groups, extras=paths)
    sets, cases, matches = defaultdict(list), {}, []
    for key, g in groups.items():
        condition, layout, seed = key
        name = "shift" if layout.endswith("-shift") else "original"
        sets[condition, name].append(g)
        cases[key] = dict(condition=condition, layout=layout, seed=seed, **opportunities(g, paths))
        if name == "shift":
            old = condition, trial.prior.layout(seed, False), seed
            same = (old in histories and key in histories and
                    post_pair_report.same_inputs(histories[old], histories[key]))
            matches.append(dict(seed=seed, **shared(cases[old], cases[key], same)))
    if 2 * len(matches) != len(groups):
        raise ValueError("missing room pair")
    summary, pairs = bend_report.summarize(sets, (*trial.prior.CONTROLS, *paths))
    for row in summary:
        batch = [g[row["arm"]] for g in sets[row["condition"], row["layout"]]]
        for field in ("any_load", "any_clean"):
            row[field] = sum(r[field] for r in batch)
        for field in ("hit", "clean"):
            for label, limit in (("asked40", 40), ("done40", 40 - return_body.SETTLE)):
                row[f"{field}_{label}"] = sum(int(r[field]) for r in batch if float(r["seconds"]) <= limit)
        for side in ("near", "far", "between", "other", "partial"):
            row[f"clean_{side}"] = sum(int(r["clean"]) for r in batch if r["audit"]["crossing"] == side)
    contrasts = [(a, "spinhold") for a in (*trial.prior.CONTROLS, *paths) if a != "spinhold"]
    intervals = width_pair_report.intervals(sets, seed=359, contrasts=contrasts, metrics=frozen_sweep_report.METRICS)
    for name, rows in (("summary", summary), ("pairs", pairs), ("intervals", list(intervals)),
                       ("options", list(cases.values())), ("shared", matches)):
        write(out / f"{name}.tsv", rows)
    for shape in ("pinch", "shift"):
        batch = [r for r in cases.values() if r["layout"].endswith(shape)]
        print(shape, len(batch), {k: sum(r[k] for r in batch) for k in
                                ("departed", "done40", "possible40", "possible", "rescued", "wide_only", "wide_outside")})
    keys = ("both", "same", "shared", "disjoint")
    print("matched draws", len(matches), {k: sum(r[k] for r in matches) for k in keys})


def report(directory, out, verify, workers):
    leg_trial.controller(directory)
    from robot import early_audit

    groups = index(out)
    if verify:
        early_audit.audit(directory, out, groups, workers)
    summarize(out, groups)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297")
    parser.add_argument("out", type=Path)
    parser.add_argument("--audit", action="store_true", help="check all motions and rebuild the compact histories")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    report(args.directory, args.out, args.audit, args.workers)
