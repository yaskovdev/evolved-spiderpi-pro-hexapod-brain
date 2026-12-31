"""Exp425. Run the two-second control without looking up any decisions or outcomes."""
import argparse
from pathlib import Path

import numpy as np

from robot import blank_turn_trial, early_branch_trial as trial, leg_trial, post_visibility, shared_trial
from robot import transport_trial

DELAY = 2


def walk(directory, room, key, predict):
    from robot import early_branch, echo_clock, post_pair_report, rank_routes, return_body, return_walk

    seconds = trial.gate.SECONDS
    ages = transport_trial.ages(directory)
    delays, _ = transport_trial.clocks(ages, key[2], "mid", seconds=seconds)
    scan = early_branch.Gain(return_walk.SPEEDS, DELAY, predict, seconds)
    _, trace = trial.motions(directory, room, key, delays)(search_move=scan)
    departure = gain = switched = None
    end = len(trace["action"])
    if scan.leave is not None:
        departure = (scan.leave + 1) * return_body.HZ
        prefix = post_pair_report.history(trace)
        if len(prefix[-1]) != departure:
            raise ValueError("wrong selection clock")
        np.testing.assert_array_equal(scan.inputs, rank_routes.replay(prefix).inputs)
        gain = scan.choice
        due = departure + DELAY * return_body.HZ
        end = min(end, due)
        if scan.changed is not None:
            switched = (scan.changed + 1) * return_body.HZ
            if switched != due or switched >= seconds * return_body.HZ:
                raise ValueError("wrong switch clock")
    row = dict(room=room, condition=key[0], layout=key[1], seed=key[2], step=int(bool(scan.lateral)),
               departure=departure, gain=gain, switched=switched, digest=blank_turn_trial.digest(trace))
    # Save only the delivered prefix. No raw echo, masks, geometry, forces or next command.
    views = trace["decision"]
    history = (trace["signal"][:end // echo_clock.EVERY + 1, :4].copy(), views[views[:, 0] <= end, :13],
               trace["action"][:end, :3].copy())
    return row, history


def run(directory, out):
    from robot import gain_choices, outcome_bank, post_pair_report, practice_fit
    from robot.mat_replay import write

    root = directory.parent
    practice = practice_fit.predictors(root / "exp420")["practice"]
    ratio = outcome_bank.load(root, root / "exp421")

    def predict(x):
        return gain_choices.compare(practice(x), ratio(x))["gain"]

    rows = []
    for room in post_visibility.ROOMS:
        histories = {}
        for key in shared_trial.keys():
            if key[0] == "view-mid-both":
                row, histories[key] = walk(directory, room, key, predict)
                rows.append(row)
                if len(rows) % 64 == 0:
                    print(len(rows), "online controls", flush=True)
        post_pair_report.save(out / f"{room}-online.npz", histories)
    write(out / "online.tsv", rows)


def check(out):
    from robot import blank_turn_report, early_branch_report as report, echo_clock, guard_report, post_pair_report
    from robot import region_report

    starts = report.index(guard_report.read(out / "starts.tsv"))
    picks = report.index(r for r in guard_report.read(out / "picks.tsv") if int(r["delay"]) == DELAY)
    saved = blank_turn_report.indexed(out / "returns.tsv")
    online = report.index(guard_report.read(out / "online.tsv"))
    histories = {room: post_pair_report.load(out / f"{room}-online.npz") for room in post_visibility.ROOMS}
    if not (len(online) == 1024 and starts.keys() == picks.keys() == online.keys()):
        raise ValueError("unmatched online starts")
    for key, row in online.items():
        start, pick = starts[key], picks[key]
        arm = pick["actual"]
        result = saved[row["room"], *region_report.key(row), arm]
        if (row["departure"] != start["departure"] or row["switched"] != result["fork_tick"]
                or row["gain"] != pick["gain"] or row["step"] != pick["step"] or row["digest"] != result["digest"]):
            raise ValueError(f"online decision or motion mismatch: {key}")
    checked = 0
    for event in guard_report.read(out / "events.tsv"):
        reports, views, commands = histories[event["room"]][region_report.key(event)]
        tick = int(event["tick"])
        if tick > len(commands):
            continue
        if event["sensor"] == "sonar":
            delivered = reports[tick // echo_clock.EVERY, 3]
        else:
            view, = views[views[:, 0] == tick]
            delivered = view[4 + int(event["channel"])]
        if delivered != float(event["delivered"]):
            raise ValueError("range differs from online reading")
        checked += 1
    print(len(online), "online motions matched,", checked, "influenced prefix values verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--check", action="store_true", help="join online records to the completed trial")
    args = parser.parse_args()
    leg_trial.controller(args.directory)
    if args.check:
        check(args.out)
    else:
        run(args.directory, args.out)
