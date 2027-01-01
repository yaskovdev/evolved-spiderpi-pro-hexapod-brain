"""Exp456. Recreate Copy, then execute each distinct additional rest through its actual delivery."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from robot import blank_turn_trial, command_feedback, feedback_trial as trial, tentative_rest as rest


def prefix(base, alt, index):
    from robot import region_report

    q, r = base["queue"], alt["queue"]
    if len(r) != index + 1 or q[index, 5] or not r[index, 5]:
        raise ValueError("not the requested new rest")
    np.testing.assert_array_equal(q[:index], r[:index])
    np.testing.assert_array_equal(q[index, :2], r[index, :2])
    n = len(alt["action"])
    if n != min(int(r[index, 1]), len(base["action"])):
        raise ValueError("motion changed before delivery")
    for key in ("initial", "signal", "yaw", "feedback", "detection", "error", "action"):
        np.testing.assert_array_equal(alt[key], base[key][:len(alt[key])], err_msg=key)
    np.testing.assert_array_equal(alt["decision"][:, :-1], base["decision"][:len(r), :-1])
    np.testing.assert_array_equal(alt["q"][:n + 1], base["q"][:n + 1])
    for key in ("touch", "belly"):
        end = n * region_report.STEPS
        np.testing.assert_array_equal(alt[key][:end], base[key][:end])


def execute(directory, tmp, seed, delay, args, *, arm=None, tick=None):
    options = {} if arm is None else dict(arms=(arm,), extra_rest=lambda k, _: k == tick)
    return trial.execute(directory, tmp, seed, delay, "copy", *args, **options)


def score(row, trace):
    return dict(row, digest=blank_turn_trial.digest(trace), physical=trial.physical(trace))


def run(job):
    directory, seed, reference = job
    trial.calibrated(directory)
    rows, estimates = [], []
    args = trial.setup(directory, seed)
    with TemporaryDirectory() as folder:
        tmp = Path(folder)
        for delay in command_feedback.DELAYS:
            results, tracks = execute(directory, tmp, seed, delay, args)
            branches = {}
            for key, track in tracks.items():
                watch, arm = key
                base = score(results[key], track)
                old = reference[delay, watch, arm]
                if any(old[k] != v for k, v in base.items()):
                    raise ValueError(f"changed Copy walk: {seed} {delay} {key}")
                label = dict(seed=seed, delays=delay, layout=watch, arm=arm)
                chances = rest.replay(track["decision"], track["signal"], track["queue"])
                estimates.extend(dict(**label, **r) for r in chances)
                chosen = rest.calls(chances)
                for rule, call in {"copy": None, **chosen}.items():
                    tick, record = None, base
                    if call:
                        i = call["index"]
                        tick = int(track["queue"][i, 0])
                        if (arm, tick) not in branches:
                            branches[arm, tick] = execute(directory, tmp, seed, delay, args, arm=arm, tick=tick)
                        alt, changed = branches[arm, tick]
                        prefix(track, changed[key], i)
                        record = score(alt[key], changed[key])
                    rows.append(dict(record, cell=trial.cell(seed), delays=delay, rule=rule, call=tick))
    return rows, estimates


def main(directory, prior, out, seeds, workers):
    trial.calibrated(directory)
    from robot import guard_report
    from robot.mat_replay import write

    refs = {seed: {} for seed in seeds}
    for r in guard_report.read(prior / "motions.tsv"):
        seed = int(r["seed"])
        if seed in refs and r["estimate"] == "copy":
            key = r["delays"], r["layout"], r["arm"]
            if key in refs[seed]:
                raise ValueError("duplicate reference")
            refs[seed][key] = r
    if any(len(group) != 24 for group in refs.values()):
        raise ValueError("incomplete reference")
    out.mkdir(parents=True, exist_ok=False)
    rows, estimates = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = ((directory, seed, group) for seed, group in refs.items())
        for i, (table, history) in enumerate(pool.map(run, jobs), 1):
            rows.extend(table)
            estimates.extend(history)
            if i % 8 == 0 or i == len(seeds):
                print(i, "of", len(seeds), "starts,", len(rows), "endings checked", flush=True)
    write(out / "motions.tsv", rows)
    if estimates:
        write(out / "opportunities.tsv", estimates)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("prior", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    seeds = trial.COPY_PILOT if args.pilot else trial.COPY_SEEDS
    main(args.directory, args.prior, args.out, seeds, args.workers)
