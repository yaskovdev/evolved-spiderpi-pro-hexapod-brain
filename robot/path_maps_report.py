"""Exp442. Join the published decisions to entire walks, including unsuccessful searches."""
import argparse
from collections import defaultdict
from hashlib import sha256
from io import BytesIO
from itertools import product
from pathlib import Path
from zipfile import Path as ZipPath, ZipFile

import numpy as np

from robot import blank_turn_report as prior, flank_report, leg_trial, post_ambiguity_report as study
from robot import swept_pairs, view_route_trial as trial

LOCK = "f8d6f74140ff63fb98b6805e6ba65822c4ba90753dc044a5eccec0b349ad33ac"
PREFIXES = ("", "half_")


def decisions(path):
    from robot import guard_report, path_maps

    if sha256(path.read_bytes()).hexdigest() != LOCK:
        raise ValueError("expected the published exp442 decision archive")
    with ZipFile(path) as z:
        fixed = {(r["room"], r["layout"], int(r["seed"])): r
                 for r in guard_report.read(ZipPath(z, "exp442/fixed.tsv"))}
        with np.load(BytesIO(z.read("exp442/scores.npz"))) as a:
            np.testing.assert_array_equal(a["routes"], path_maps.ROUTES)
            np.testing.assert_array_equal(a["methods"], path_maps.METHODS)
            np.testing.assert_array_equal(a["banks"], ("full", "half"))
            scores = {(r, l, int(s)): (v, e) for (r, l, s), v, e in zip(
                a["keys"], a["scores"], a["effective"], strict=True)}
    return fixed, scores


def join(g, choice, scored, methods, routes):
    ref = g["retry"]
    if any(ref[k] != choice[k] for k in ("schedule", "inputs", "departure")):
        raise ValueError("not the frozen search or departure")
    menu = g["menus"][ref["schedule"]]
    active = bool(ref["departure"])
    if active != (scored is not None) or any(bool(choice[m]) != active for m in methods):
        raise ValueError("unmatched refusal")
    paths = [menu[p] for p in routes] if active else []
    clean, post, wall = swept_pairs.flags(paths)
    row = dict(departure=int(active), clean=clean.sum(), post=post.sum(), wall=wall.sum(),
               pairs=clean.sum() * post.sum())
    values = swept_pairs.fraction(scored[0], clean, post) if active else None
    for i, method in enumerate(methods):
        r = menu[choice[method]] if active else ref
        if any(r[k] != ref[k] for k in ("inputs", "departure", "schedule", "room", "layout", "seed")):
            raise ValueError("route from a different start")
        g[method] = r
        row[method] = None if values is None else values.flat[i]
    return row


def collect(starts, fixed, scores, methods, routes):
    groups, menus, choices = defaultdict(list), defaultdict(list), []
    if fixed.keys() != starts.keys():
        raise ValueError("different start populations")
    for key, g in starts.items():
        room, layout, seed = key
        side, stream = layout.split("-")
        stats = join(g, fixed[key], scores.get(key), methods, routes)
        menus[stream, room].append(dict(stream=stream, room=room, seed=seed, side=side, **stats))
        for scope in ((stream, room), (stream, "all"), ("all", "all")):
            groups[scope].append(g)
        for arm in (*study.ARMS, *methods):
            r = g[arm]
            choices.append(dict(room=room, layout=layout, seed=seed, arm=arm, schedule=r.get("schedule", ""),
                                route=r["arm"], digest=r["digest"], stop=r["stop"], part=r["part"],
                                obstacle=r["obstacle"], first_s=r["first_s"], **{k: r[k] for k in prior.METRICS}))
    return groups, menus, choices


def together(starts, arms):
    from robot import family_report

    pairs, fours = defaultdict(list), defaultdict(list)
    for stream, seed in product(trial.gate.STREAMS, trial.SEEDS):
        cases = []
        for room in trial.ROOMS:
            left, right = (starts[room, side + "-" + stream, seed] for side in trial.FLANKS)
            cases.extend((left, right))
            paired = {a: flank_report.together(left[a], right[a]) for a in arms}
            for scope in ((stream, room), (stream, "all"), ("all", "all")):
                pairs[scope].append(paired)
        four = {a: family_report.across_rooms([g[a] for g in cases], set()) for a in arms}
        for scope in ((stream, "all"), ("all", "all")):
            fours[scope].append(four)
    return pairs, fours


def ranking(menus, methods, contrasts):
    n = len(trial.SEEDS)
    weights = np.random.default_rng(442).multinomial(n, np.full(n, 1 / n), 10000).astype(float)
    for (stream, room), batch in menus.items():
        counts = np.zeros(n)
        values = np.zeros((n, len(methods)))
        for row in batch:
            if row["pairs"]:
                i = trial.SEEDS.index(row["seed"])
                values[i] += [row[a] for a in methods]
                counts[i] += 1
        denominator = weights @ counts
        if not denominator.all():
            raise ValueError("no informative departures in a resample")
        stats = dict(zip(methods, values.T, strict=True))
        for a, b in contrasts:
            if b in methods:
                stats[a + "-" + b] = stats[a] - stats[b]
        for metric, total in stats.items():
            low, high = np.percentile((weights @ total) / denominator, [2.5, 97.5])
            yield dict(stream=stream, room=room, starts=len(batch), departures=sum(r["departure"] for r in batch),
                       informative=int(counts.sum()), draws=np.count_nonzero(counts),
                       pairs=sum(r["pairs"] for r in batch), metric=metric, mean=total.sum() / counts.sum(),
                       low=low, high=high)


def changes(groups, contrasts):
    for (stream, room), batch in groups.items():
        for a, b in contrasts:
            yield dict(stream=stream, room=room, arm=a, base=b, n=len(batch),
                       different=sum(g[a]["digest"] != g[b]["digest"] for g in batch),
                       **prior.transitions(batch, a, b))


def report(archive, survey, lock, out):
    from robot import path_maps, width_pair_report
    from robot.mat_replay import write

    fixed, scores = decisions(lock)
    starts, _ = study.load(archive, survey)
    methods = tuple(p + m for p in PREFIXES for m in path_maps.METHODS)
    arms = (*study.ARMS, *methods)
    contrasts = [("many", b) for b in arms if b != "many"]
    contrasts += [("half_many", "half_" + b) for b in path_maps.METHODS if b != "many"]
    groups, menus, choices = collect(starts, fixed, scores, methods, path_maps.ROUTES)
    pairs, fours = together(starts, arms)
    out.mkdir(parents=True, exist_ok=True)
    write(out / "choices.tsv", choices)
    write(out / "menus.tsv", [r for batch in menus.values() for r in batch])
    write(out / "ranking.tsv", list(ranking(menus, methods, contrasts)))
    write(out / "changes.tsv", list(changes(groups, contrasts)))
    for name, sets, metrics in (("summary", groups, prior.METRICS), ("pairs", pairs, flank_report.PAIRED),
                                ("fours", fours, ("four_clean", "four_hit", "four_load", "any_touch"))):
        write(out / f"{name}.tsv", list(flank_report.totals(sets, metrics, arms=arms)))
        intervals = width_pair_report.intervals(sets, seed=442, contrasts=contrasts, metrics=metrics)
        write(out / f"{name}-intervals.tsv", list(intervals))
    print(len(starts), "starts,", len(scores), "departures,", len(choices), "matched choices and controls")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("survey", type=Path)
    parser.add_argument("lock", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    leg_trial.controller(args.directory)
    report(args.archive, args.survey, args.lock, args.out)
