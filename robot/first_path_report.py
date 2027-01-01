"""Exp443. Contrast the first route and the ranking, without giving a survey to the controller."""
import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from zipfile import Path as ZipPath, ZipFile

import numpy as np

from robot import blank_turn_report, first_path as study, flank_report, leg_trial, path_maps_report as maps
from robot import post_ambiguity_report as prior, swept_pairs, view_route_trial as trial

RESULTS = "0229f756cd5b676b72dcc8059d096d31d3054cccb8f6c8b241b27ec045d94f40"
BASES = (*prior.ARMS, "many", "points")
METHODS = tuple(study.label(rule, shift) for shift in study.SHIFTS for rule in study.RULES)
METRICS = ("touch", "hit", "clean", "any_load", "any_clean", "contact_s", "gate", "flank", "wall", "near", "timeout")


def read_poses(paths):
    from robot import guard_report

    rows = {}
    for path in paths:
        for r in guard_report.read(path):
            key = r["room"], r["layout"], int(r["seed"])
            if key in rows:
                raise ValueError(f"overlapping pose tables: {key}")
            rows[key] = r
    return rows


def validate(starts, histories, poses, lock):
    from robot import path_maps

    fixed, scores = maps.decisions(lock)
    if not poses.keys() == fixed.keys() == starts.keys():
        raise ValueError("different survey population")
    methods = [p + m for p in maps.PREFIXES for m in path_maps.METHODS]
    matched = {}
    for key, g in starts.items():
        room, layout, seed = key
        ref = g["retry"]
        prefix = histories[room].get((ref["schedule"], layout, seed))
        q = study.match(poses[key], ref, prefix)
        maps.join(g, fixed[key], scores.get(key), methods, path_maps.ROUTES)
        if q is not None:
            matched[key] = q, prefix
    if len(matched) != 882 or matched.keys() != scores.keys():
        raise ValueError("changed departures")
    return matched


def compare(starts, matched):
    from robot import path_maps

    groups, diagnostics, geometry, routes = defaultdict(list), [], {}, []
    for key, g in starts.items():
        room, layout, seed = key
        stream = layout.split("-")[1]
        ref = g["retry"]
        if key in matched:
            q, prefix = matched[key]
            sites, aim, reach = study.frame(key, prefix, q)
            gaps, lengths = study.clearance(sites, reach)
            geometry[key] = sites, aim, reach, gaps
            menu = g["menus"][ref["schedule"]]
            paths = [menu[r] for r in path_maps.ROUTES]
            clean, posts, walls = swept_pairs.flags(paths)
            g["straight"] = menu["straight"]
            for shift, gap in zip(study.SHIFTS, gaps, strict=True):
                indices = study.winners(gap, lengths)
                for rule, i in zip(study.RULES, indices, strict=True):
                    g[study.label(rule, shift)] = paths[i]
                rank = swept_pairs.fraction(np.round(gap, 10), clean, posts)
                diagnostics.append(dict(room=room, layout=layout, stream=stream, seed=seed, shift=shift,
                                        passes=(gap > 0).sum(), clean=clean.sum(), posts=posts.sum(), walls=walls.sum(),
                                        rank=rank, **{rule: int(clean[i]) for rule, i in zip(study.RULES, indices)}))
        else:
            g.update(dict.fromkeys(("straight", *METHODS), ref))
        for scope in ((stream, room), (stream, "all"), ("all", "all")):
            groups[scope].append(g)
        routes.append(dict(room=room, layout=layout, seed=seed, schedule=ref["schedule"], inputs=ref["inputs"],
                           **{a: g[a]["arm"] if ref["departure"] else ""
                              for a in ("retry", "many", "points", "straight", *METHODS)}))
    return groups, diagnostics, geometry, routes


def rates(diagnostics):
    batches = defaultdict(list)
    for r in diagnostics:
        batches[r["stream"], r["room"], r["shift"]].append(r)
    n = len(trial.SEEDS)
    weights = np.random.default_rng(443).multinomial(n, np.full(n, 1 / n), 10000).astype(float)
    for (stream, room, shift), rows in batches.items():
        values = np.zeros((n, 6))
        blocked = [r for r in rows if not r["passes"]]
        for r in rows:
            i = trial.SEEDS.index(r["seed"])
            if r["rank"] is not None:
                values[i, :2] += 1, r["rank"]
            if r["clean"]:
                values[i, 2:] += 1, r["gap"], r["pass"], r["back"]
        totals = values.sum(axis=0)
        draws = weights @ values
        for name, j in zip(("rank", *study.RULES), (1, 3, 4, 5), strict=True):
            k = 0 if j == 1 else 2
            if not draws[:, k].all():
                raise ValueError("empty resampled denominator")
            lo, hi = np.percentile(draws[:, j] / draws[:, k], [2.5, 97.5])
            yield dict(stream=stream, room=room, shift=shift, departures=len(rows), no_pass=len(blocked),
                       clean_when_blocked=sum(bool(r["clean"]) for r in blocked), metric=name, n=int(totals[k]),
                       total=totals[j], rate=totals[j] / totals[k], low=lo, high=hi)


def contrasts():
    for base in (*BASES, "straight", "pass", "back"):
        yield "gap", base
    for arm in ("pass", "back"):
        for base in ("retry", "straight"):
            yield arm, base
    yield "back", "pass"
    for shift in study.SHIFTS[1:]:
        for rule in study.RULES:
            for base in ("retry", rule):
                yield study.label(rule, shift), base


def report(data, paths, out):
    from robot import midpost_report, path_maps, width_pair_report
    from robot.mat_replay import write

    poses = read_poses(paths)
    starts, histories = prior.load(data / "exp429.zip", data / "exp429-offers.zip")
    matched = validate(starts, histories, poses, data / "exp442-fixed.zip")
    groups, rows, geometry, routes = compare(starts, matched)
    reference = data / "exp442.zip"
    if sha256(reference.read_bytes()).hexdigest() != RESULTS:
        raise ValueError("expected the published exp442 results")
    with ZipFile(reference) as z:
        ignore = {p + m for p in maps.PREFIXES for m in path_maps.METHODS} - set(BASES)
        midpost_report.check_prior(ZipPath(z, "exp442/main/summary.tsv"), groups, blank_turn_report.METRICS,
                                   BASES, ignore=ignore)
    out.mkdir(parents=True, exist_ok=True)
    sites, aims, reaches, gaps = zip(*geometry.values(), strict=True)
    np.savez_compressed(out / "survey.npz", keys=list(geometry), sites=sites, aims=aims, reaches=reaches,
                        routes=path_maps.ROUTES, shifts=study.SHIFTS, gaps=gaps)
    arms, comparisons = (*BASES, "straight", *METHODS), list(contrasts())
    write(out / "poses.tsv", [poses[key] for key in starts])
    write(out / "routes.tsv", routes)
    write(out / "menus.tsv", rows)
    write(out / "rates.tsv", list(rates(rows)))
    write(out / "summary.tsv", list(flank_report.totals(groups, METRICS, arms=arms)))
    write(out / "changes.tsv", list(maps.changes(groups, comparisons)))
    intervals = width_pair_report.intervals(groups, seed=443, contrasts=comparisons, metrics=METRICS)
    write(out / "intervals.tsv", list(intervals))
    print(len(poses), "matched Retry walks,", len(matched), "departures,", np.size(gaps), "signed gaps")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("data", type=Path, help="directory with exp429 and exp442 zip files")
    parser.add_argument("out", type=Path)
    parser.add_argument("poses", nargs="+", type=Path)
    args = parser.parse_args()
    leg_trial.controller(args.directory)
    report(args.data, args.poses, args.out)
