"""Exp339. Reuse a walk only if the regulator leaves every executed gait command alone."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from robot import apartment_trial, leg_trial, post_pair_trial, region_trial, width_pair_trial as prior

RULES = ("sent", "fixed", "long", "stock_sent")
FIELDS = ("initial", "q", "signal", "decision", "action", "touch", "belly")


def batches():
    yield from prior.batches(False)
    for condition in ("burst", "blind"):
        yield condition, "patch", apartment_trial.FIRST, 12 * apartment_trial.REPEATS


def controls(patch, test):
    from robot import guard_report, region_report, width_pair_data, width_pair_report

    groups = width_pair_data.index(test, False)
    width_pair_report.check_starts(patch, groups)
    for c, layout, first, count in batches():
        if layout == "patch":
            for i in range(count):
                groups[c, layout, first + i] = {}
    for r in guard_report.read(patch / "returns.tsv"):
        if r["layout"] == "patch" and r["arm"] in prior.CONTROLS:
            g = groups[region_report.key(r)]
            if r["arm"] in g:
                raise ValueError("duplicate Patch control")
            g[r["arm"]] = r
    for key, g in groups.items():
        if not set(prior.CONTROLS) <= g.keys() or len({r["walk"] for r in g.values()}) != 1:
            raise ValueError(f"incomplete or unmatched controls: {key}")
        if int(g["still"]["touch"]) or float(g["still"]["loaded"]):
            raise ValueError("nonzero standing outcome")
        # Exp336 did not store a second walk where Residual and Region coincide.
        g["base"] = g.get("residual", g["region"])
    return groups


def fraction(rule, demand, echo):
    from robot import sonar_approach

    projected = (0., float(demand[1] > 0.), 0.) if rule == "fixed" else demand
    return sonar_approach.fraction(projected, echo, 3 if rule == "long" else 2)


def regulate(rule, demand, echo):
    return demand * fraction(rule, demand, echo)


def trace(z, arm, regulated=False):
    keys = (*FIELDS, "demand") if regulated else FIELDS
    return {k: z[f"{arm}_{k}"] for k in keys}


def first_cut(rule, ref):
    from robot import echo_clock

    for i, demand in enumerate(ref["action"][::echo_clock.EVERY, :3]):
        if fraction(rule, demand, ref["signal"][i, 3]) < 1.:
            return i
    return None


def match(ref, track, first):
    from robot import echo_clock

    tick = first * echo_clock.EVERY
    if leg_trial.match(ref, track) != tick or tick >= len(track["action"]):
        raise ValueError("did not branch on the first command cut")
    np.testing.assert_array_equal(track["initial"], ref["initial"])
    np.testing.assert_array_equal(track["demand"][:first + 1], ref["action"][:tick + 1:echo_clock.EVERY, :3])
    for k in ("touch", "belly"):
        np.testing.assert_array_equal(track[k][:20 * tick], ref[k][:20 * tick])


def approach(directory, start, key, rule):
    make = leg_trial.controller(directory)
    from robot import apartment, paired_report, return_walk

    condition, layout, seed = key
    seconds, first = region_trial.SECONDS, None
    if layout == "patch":
        folder = directory / start["walk"]
        first = apartment.first_view(folder)
        _, disc, scale = paired_report.track(folder)
        room = apartment.Apartment(start, disc, scale, seed, layout, condition)
        seconds -= 1
        arm = "region"
    else:
        room = prior.scene(seed, condition, layout)
        arm = "residual"
    if rule == "stock_sent":
        arm = "stock"
    scan = post_pair_trial.policy(arm, return_walk.SPEEDS)
    row, track = return_walk.run(make, room, start["walk"], arm, seconds, first=first, scan=scan,
                                 regulate=partial(regulate, rule))
    row.update(condition=condition, arm=rule)
    return row, track


def run(job):
    directory, original, out, start, key, sources = job
    leg_trial.controller(directory)
    condition, layout, seed = key
    name = f"{condition}-{layout}-{seed}.npz"
    events, changed, tracks = [], [], {}
    with np.load(original / name) as z:
        refs = {a: trace(z, a) for a in set(sources.values())}
    for rule, source in sources.items():
        ref = refs[source]
        first = first_cut(rule, ref)
        events.append(dict(condition=condition, layout=layout, seed=seed, arm=rule, source=source, sample=first))
        if first is None:
            continue
        row, track = approach(directory, start, key, rule)
        match(ref, track, first)
        changed.append(row)
        tracks.update({f"{rule}_{k}": v for k, v in track.items()})
    if tracks:
        np.savez_compressed(out / name, **tracks)
    return events, changed


def main(directory, patch, test, out, workers):
    leg_trial.controller(directory)
    from robot.mat_replay import write

    groups = controls(patch, test)
    starts = {r["walk"]: r for r in leg_trial.starts(directory)}
    out.mkdir(parents=True, exist_ok=True)
    events, changed = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for condition, layout, first, count in batches():
            jobs = []
            for seed in range(first, first + count):
                key = condition, layout, seed
                g = groups.pop(key)
                sources = {r: g["stock" if r == "stock_sent" else "base"]["arm"] for r in RULES}
                start = starts[g["region"]["walk"]] if layout == "patch" else dict(walk=str(seed))
                jobs.append((directory, patch if layout == "patch" else test, out, start, key, sources))
            for log, rows in pool.map(run, jobs):
                events.extend(log)
                changed.extend(rows)
            write(out / "events.tsv", events)
            if changed:
                write(out / "changed.tsv", changed)
            print(condition, layout, len(events), "comparisons,", len(changed), "new walks total", flush=True)
    if groups:
        raise ValueError("unused controls")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("patch", type=Path, help="exp315")
    parser.add_argument("test", type=Path, help="exp336/test")
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    main(args.directory, args.patch, args.test, args.out, args.workers)
