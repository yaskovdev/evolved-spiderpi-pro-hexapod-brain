"""Exp443. Save the departure pose only after an unmodified Retry walk through lowering."""
from robot import leg_trial, view_route_replay, view_route_trial as trial

POSE = ("x", "y", "z", "qw", "qx", "qy", "qz")


def record(directory, room, key):
    result, _, trace = view_route_replay.replay(directory, room, key, "retry", None)
    from robot import post_pair_report

    tick = stamp = ""
    pose = [""] * len(POSE)
    if result["path"]:
        prefix = post_pair_report.history(trace)
        stamp = trial.fingerprint(prefix)
        tick = len(prefix[-1])
        pose = trace["q"][tick, :7].tolist()
    return dict(result, departure=tick, inputs=stamp, **dict(zip(POSE, pose, strict=True)))


def survey(directory, out, seeds, workers):
    leg_trial.controller(directory)
    from robot.mat_replay import write

    jobs = [(directory, room, key) for room, key in trial.starts(seeds)]
    rows = []
    for (_, room, key), row in trial.batches(out, jobs, record, workers, "retry"):
        if (row["room"], row["layout"], row["seed"], row["policy"]) != (room, key[1], key[2], "retry"):
            raise ValueError("unexpected Retry motion")
        rows.append(row)
    write(out / "poses.tsv", rows)


if __name__ == "__main__":
    survey(*trial.arguments(__doc__, pilot=trial.SEEDS[:2]))
