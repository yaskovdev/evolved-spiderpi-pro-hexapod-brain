"""Exp427. Recover the first veto and the end of the retry window from delivered readings."""
import argparse
import math
from pathlib import Path

import numpy as np

from robot import blank_turn_trial, early_branch_report, flank_trial, leg_trial, post_visibility, shared_trial


def decide(history):
    from robot import blank_turn, blank_turn_audit, echo_clock, return_body
    from spider import world2d

    reports, views, commands = history
    hz = return_body.HZ
    if (reports.shape != (len(commands) // echo_clock.EVERY + 1, 4) or views.shape[1] != 13
            or commands.shape[1] != 3 or len(views) * hz > len(commands)):
        raise ValueError("incomplete or unpaired search readings")
    first = initial = last = release = chosen = old_side = angle = None
    reason = "no_blank_turn"
    for i, view in enumerate(views):
        tick = (i + 1) * hz
        if view[0] != tick:
            raise ValueError("unexpected delivery time")
        if view[1] or tick >= flank_trial.SECONDS * hz or tick == len(commands):
            if first:
                reason = "sighting" if view[1] else "ended" if tick < flank_trial.SECONDS * hz else "deadline"
            break
        end = tick // echo_clock.EVERY
        if first is None and abs(reports[end, 2] - reports[hz // echo_clock.EVERY, 2]) < math.tau:
            continue
        samples = reports[:end + 1]
        walls = views[:i + 1, 4:11]
        previous = commands[tick - 1]
        _, _, sides = blank_turn_audit.options((tick, samples, walls, previous))
        last = tick
        if first is None:
            first = tick
            first_samples, first_camera = samples, blank_turn.views(samples, walls)
            initial = sides.get("reveal")
            if initial:
                reason = "original"
                break
            reason = "ended"
            continue
        angle = math.degrees(samples[-1, 2] - first_samples[-1, 2])
        if sides:
            release, chosen, reason = tick, sides["reveal"], "released"
            # Change the reference pose, not the recorded beams. A missing echo supplies no clearance.
            frozen = np.vstack((first_samples, [*samples[-1, :3], world2d.SONAR_MAX]))
            earlier, _ = blank_turn.allowed(frozen, first_camera, previous)
            old_side = int(chosen in earlier)
            break
        quarter = abs(samples[-1, 2] - first_samples[-1, 2]) >= math.pi / 2
        if quarter or tick - first == 5 * hz:
            reason = "quarter" if quarter else "five"
            break
    return dict(first_tick=first, initial=initial, veto=int(first is not None and initial is None),
                checks=(last - first) // hz if first else 0, last_tick=last, angle=angle, reason=reason,
                retry_tick=release, side=chosen, old_side=old_side)


def replay(make, history, row):
    from robot import branch_audit, echo_clock, recheck_search, return_walk

    reports, views, commands = history
    hz = return_walk.HZ
    seen = np.flatnonzero(views[:, 1])
    end = row["retry_tick"] or (int(views[seen[0], 0]) if len(seen) else len(commands))
    prefix = reports[:end // echo_clock.EVERY + 1], views[:end // hz], commands[:end]
    first = row["first_tick"]
    checks = [] if not first else [(t // hz - 1, reports[t // echo_clock.EVERY, 2])
                                   for t in range(first, row["last_tick"] + 1, hz)]
    for search in ("retry", "hold") if row["retry_tick"] else ("retry",):
        scan = recheck_search.Scan(return_walk.SPEEDS, search)
        branch_audit.replay_scan(make, prefix, scan)
        expected = 0 if search == "hold" else row["initial"] or row["side"]
        if scan.checks != checks or scan.side != expected:
            raise ValueError("different online checks or direction")


def records(directory, *, online=False):
    make = leg_trial.controller(directory)
    from robot import guard_report, post_pair_report, region_report

    root = directory.parent
    controls = early_branch_report.index(r for r in guard_report.read(root / "exp412/choices.tsv")
                                         if r["condition"] == "view-mid-both")
    keys = [k for k in shared_trial.keys() if k[0] == "view-mid-both"]
    for room in post_visibility.ROOMS:
        histories = post_pair_report.load(root / f"exp425/{room}-online.npz")
        for key in keys:
            condition, layout, seed = key
            history = histories.pop(key)
            row = decide(history)
            if online:
                replay(make, history, row)
            c = controls.pop((room, layout, seed))
            if (region_report.key(c) != key or (row["first_tick"] or 0) != int(c["tick"] or 0)
                    or (row["initial"] or 0) != int(c["reveal"] or 0)):
                raise ValueError(f"changed first check: {room}, {key}")
            yield dict(room=room, condition=condition, layout=layout, seed=seed, **row)
        if histories:
            raise ValueError("extra history")
    if controls:
        raise ValueError("missing start")


def locked(directory, out, *, verify=True, online=False):
    from robot import guard_report
    from robot.mat_replay import write

    rows = list(records(directory, online=online))
    path = out / "checks.tsv"
    if verify:
        for row, saved in zip(rows, guard_report.read(path), strict=True):
            if blank_turn_trial.strings(row) != saved:
                raise ValueError("changed trigger, direction or diagnostic")
    else:
        out.mkdir(parents=True, exist_ok=False)
        write(path, rows)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--online", action="store_true", help="rebuild all commands up to the new check")
    args = parser.parse_args()
    leg_trial.controller(args.directory)
    choices = locked(args.directory, args.out, verify=args.verify, online=args.online)
    print(len(choices), "original checks,", sum(r["veto"] for r in choices), "vetoes,",
          sum(bool(r["retry_tick"]) for r in choices), "new opportunities")
