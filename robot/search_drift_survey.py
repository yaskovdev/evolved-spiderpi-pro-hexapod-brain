"""Exp446. Record the realised translations at the polls after an unmodified Retry replay."""
import numpy as np

from robot import leg_trial, view_route_replay, view_route_trial as trial


def record(directory, room, key):
    from robot import echo_clock, post_pair_report

    result, _, trace = view_route_replay.replay(directory, room, key, "retry", None)
    prefix = post_pair_report.history(trace)
    tick = len(prefix[-1])
    poses = trace["q"][:tick + 1:echo_clock.EVERY, :7]
    if len(poses) != len(prefix[0]) or len(poses) * echo_clock.EVERY != tick + echo_clock.EVERY:
        raise ValueError("different poll and pose clocks")
    return dict(result, inputs=trial.fingerprint(prefix), positions=poses[:, :2].tolist(),
                initial=poses[0].tolist(), final=poses[-1].tolist())


def survey(directory, out, seeds, workers):
    leg_trial.controller(directory)
    from robot import view_route_fixed

    starts = view_route_fixed.collect(directory.parent / "exp429/main")
    jobs = [(directory, room, key) for room, key in trial.starts(seeds)
            if starts[room, key[1], key[2]]["retry"]["departure"]]
    rows, keys = [], []
    for (_, room, key), row in trial.batches(out, jobs, record, workers, "polls"):
        tag = room, key[1], key[2]
        ref = starts[tag]["retry"]
        if ((row["room"], row["layout"], row["seed"]) != tag or row["path"] != ref["arm"]
                or any(row[k] != ref[k] for k in ("digest", "inputs", "schedule"))):
            raise ValueError(f"unmatched search or walk: {tag}")
        keys.append(tag)
        rows.append(row)
    np.savez_compressed(out / "polls.npz", keys=keys, inputs=[r["inputs"] for r in rows],
                        digests=[r["digest"] for r in rows], initial=[r["initial"] for r in rows],
                        final=[r["final"] for r in rows], xy=np.concatenate([r["positions"] for r in rows]),
                        ends=np.cumsum([len(r["positions"]) for r in rows]))


if __name__ == "__main__":
    survey(*trial.arguments(__doc__, pilot=trial.SEEDS[:2]))
