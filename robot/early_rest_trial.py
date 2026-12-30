"""Exp334. Execute earlier rests from the same start, not by freezing a walking pose."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from robot import apartment_trial, leg_trial, post_pair_trial, region_trial

LEVELS = {"first": .50, "quarter": .25}
CONTROLS = ("still", "stock", "slow", "region")
ARMS = (*CONTROLS, "choice", *LEVELS)


def batches():
    yield "ordinary", "patch", apartment_trial.FIRST, 12 * apartment_trial.REPEATS
    yield from post_pair_trial.batches()


class Rest:
    def __init__(self, threshold=None, at=None):
        self.threshold, self.at = threshold, at
        self.estimates = []

    def __call__(self, tick, options):
        now = float(options["now"][0])
        self.estimates.append(dict(tick=tick, gap=options["gap"][0], now=now, after=options["next_step"][0],
                                   choice=int(options["choice"][0])))
        return now >= self.threshold if self.threshold is not None else tick == self.at


def branches(estimates):
    pending = set(LEVELS.values())
    for r in estimates:
        if r["choice"]:
            break
        if r["now"] >= min(LEVELS.values()):
            # At a first crossing, run the online rule. Other stops are for hindsight only.
            crossed = {level for level in pending if r["now"] >= level}
            pending -= crossed
            yield r["tick"], Rest(min(crossed)) if crossed else Rest(at=r["tick"])


def approach(directory, start, seed, condition, layout, rule):
    make = leg_trial.controller(directory)
    from robot import apartment, paired_report, return_walk, settle_trial, slide_body
    from spider import landing

    first = None
    seconds = region_trial.SECONDS
    if layout == "patch":
        folder = directory / start["walk"]
        first = apartment.first_view(folder)
        _, disc, scale = paired_report.track(folder)
        room = apartment.Apartment(start, disc, scale, seed, layout, condition)
        seconds -= 1
        policy = "region"
    else:
        room = post_pair_trial.scene(start, seed, condition, layout)
        policy = "residual"
    scan = post_pair_trial.policy(policy, return_walk.SPEEDS)
    body = slide_body.Body(room, seconds)
    row, trace = return_walk.run(make, room, start["walk"], policy, seconds, first=first, scan=scan,
                                 body=body, extra_rest=rule)
    n = len(trace["action"])
    q = trace["q"][n]
    delta = trace["initial"] + q[25:27] - q[:2]
    before = landing.overlap(settle_trial.rotate(delta, -settle_trial.heading(q)))
    row.update(condition=condition, tick=n, before_cm=100 * before,
               lower_shift_cm=100 * np.linalg.norm(trace["q"][-1, 25:27] - q[25:27]))
    return row, trace


def prefix(ref, trace, tick):
    from robot import echo_clock

    if len(trace["action"]) != tick or len(ref["action"]) < tick:
        raise ValueError("changed the approach duration")
    np.testing.assert_array_equal(trace["initial"], ref["initial"])
    np.testing.assert_array_equal(trace["action"], ref["action"][:tick])
    np.testing.assert_array_equal(trace["signal"], ref["signal"][:tick // echo_clock.EVERY + 1])
    np.testing.assert_array_equal(trace["q"][:tick + 1], ref["q"][:tick + 1])
    for key in ("belly", "touch"):
        np.testing.assert_array_equal(trace[key][:tick * 20], ref[key][:tick * 20], err_msg=key)
    decisions = ref["decision"][ref["decision"][:, 0] <= tick].copy()
    if not len(decisions) or decisions[-1, 0] != tick or decisions[-1, -1]:
        raise ValueError("not an extra rest")
    decisions[-1, -1] = 1.
    np.testing.assert_array_equal(trace["decision"], decisions)


def run(job):
    directory, prior, out, start, seed, condition, layout = job
    name = f"{condition}-{layout}-{seed}.npz"
    base = Rest()
    row, ref = approach(directory, start, seed, condition, layout, base)
    with np.load(prior / name) as z:
        for k, v in ref.items():
            np.testing.assert_array_equal(v, z[f"{row['arm']}_{k}"], err_msg=f"{name}: {k}")
    row["arm"] = "choice"
    rows = [row]
    tracks = {"choice": ref}
    for tick, rule in branches(base.estimates):
        alt, trace = approach(directory, start, seed, condition, layout, rule)
        prefix(ref, trace, tick)
        if alt["stop"] != "rest":
            raise ValueError("missing request")
        for k in ("tick", "gap", "now", "after", "choice"):
            np.testing.assert_array_equal([r[k] for r in rule.estimates],
                                          [r[k] for r in base.estimates if r["tick"] <= tick], err_msg=k)
        alt["arm"] = f"at{tick}"
        rows.append(alt)
        tracks[alt["arm"]] = trace
    np.savez_compressed(out / name, **{f"{a}_{k}": v for a, trace in tracks.items() for k, v in trace.items()})
    return rows, [dict(condition=condition, layout=layout, seed=seed, **r) for r in base.estimates]


def main(directory, patch, pairs, out, workers):
    leg_trial.controller(directory)
    from robot.mat_replay import write

    starts = leg_trial.starts(directory)
    out.mkdir(parents=True, exist_ok=True)
    rows, estimates = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for condition, layout, first, count in batches():
            prior = patch if layout == "patch" else pairs
            jobs = [(directory, prior, out, starts[i % len(starts)], first + i, condition, layout)
                    for i in range(count)]
            for scores, log in pool.map(run, jobs):
                rows.extend(scores)
                estimates.extend(log)
            print(condition, layout, len(rows), "endings", flush=True)
    write(out / "branches.tsv", rows)
    write(out / "estimates.tsv", estimates)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("patch", type=Path, help="exp315 histories")
    parser.add_argument("pairs", type=Path, help="exp332 histories")
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    main(args.directory, args.patch, args.pairs, args.out, args.workers)
