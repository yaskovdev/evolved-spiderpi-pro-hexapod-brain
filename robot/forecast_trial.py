"""Exp320. Fit on exp319 and compare decisions at held-out furniture on the same six legs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from robot import apartment_trial, bend_trial, correction_trial, leg_trial

CONTROLS = (*correction_trial.CONTROLS, "half")


def batches():
    from robot import return_body

    for condition in ("ordinary", "silent"):
        for layout in return_body.TRANSFER:
            yield condition, layout, return_body.TEST_FIRST, 96
    yield "ordinary", "clear", return_body.REVERSED, 48
    for condition in apartment_trial.CONDITIONS:
        yield condition, "patch", apartment_trial.FIRST, 48


def train(prior, out):
    from robot import route_forecast as f

    out.mkdir(parents=True, exist_ok=True)
    if prior.is_dir():
        data = f.training(prior)
    else:
        with np.load(prior) as z:
            data = dict(z)
    weights = {m: f.fit(data[m], data["events"]) for m in f.METHODS}
    np.savez_compressed(out / "training.npz", **data)
    np.savez(out / "weights.npz", **weights)
    print(len(data["keys"]), "paired training cases", {k: len(v) - 1 for k, v in weights.items()}, flush=True)


def route(arm, speeds, weights):
    from robot import return_scan, route_forecast as f

    if arm == "region":
        return return_scan.Scan(arm, speeds)
    if arm == "half":
        return return_scan.Bend(arm, speeds)
    if arm not in CONTROLS:
        return f.Selector(speeds, arm, weights.get(arm))


def run(job):
    directory, out, start, seed, condition, layout = job
    make, first, seconds, room = correction_trial.setup(directory, start, seed, condition, layout)
    from robot import return_walk, route_forecast as f

    with np.load(out / "weights.npz") as z:
        weights = dict(z)
    rows, tracks, fractions, forecasts = {}, {}, {"half": .5}, []
    for arm in (*CONTROLS, "simple", *f.METHODS):
        scan = route(arm, return_walk.SPEEDS, weights)
        row, track = return_walk.run(make, room(), start["walk"], arm, seconds, first=first, scan=scan)
        row["goal"] = scan.goal if row["bend"] is not None else None
        row["selected"] = None
        if arm not in CONTROLS:
            chosen = "half" if scan.reduced else "region"
            row["selected"] = chosen
            fractions[arm] = .5 if scan.reduced else 1.
            for key, value in tracks[chosen].items():
                np.testing.assert_array_equal(track[key], value, err_msg=f"{arm}: {key}")
            if arm in f.METHODS and rows["region"]["bend"]:
                ref, t = rows["region"], tracks["region"]
                expected = f.features_at_departure(t["action"], t["signal"], t["decision"], ref["bend"], ref["goal"])
                np.testing.assert_array_equal(scan.features, expected[arm])
                for option, scores in zip(f.FIXED, scan.prediction, strict=True):
                    forecasts.append(dict(seed=seed, condition=condition, layout=layout, arm=arm, option=option,
                                          touch=scores[0], hit=scores[1], clean=scores[2]))
        rows[arm], tracks[arm] = row, track
    bend_trial.match(rows, tracks, fractions)
    np.savez_compressed(out / f"{condition}-{layout}-{seed}.npz",
                        **{f"{arm}_{k}": v for arm, track in tracks.items() for k, v in track.items()})
    return list(rows.values()), forecasts


def main(directory, out, workers):
    leg_trial.controller(directory)
    from robot.mat_replay import write

    starts = leg_trial.starts(directory)
    rows, forecasts = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for condition, layout, first, count in batches():
            jobs = [(directory, out, starts[i % len(starts)], first + i, condition, layout) for i in range(count)]
            for batch, predicted in pool.map(run, jobs):
                rows.extend(batch)
                forecasts.extend(predicted)
            write(out / "returns.tsv", rows)
            if forecasts:
                write(out / "predictions.tsv", forecasts)
            print(condition, layout, len(rows), "walks", len(forecasts), "forecasts", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--fit", type=Path, help="fit only, using exp319 histories or exported training.npz")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.fit:
        leg_trial.controller(args.directory)
        train(args.fit, args.out)
    else:
        main(args.directory, args.out, args.workers)
