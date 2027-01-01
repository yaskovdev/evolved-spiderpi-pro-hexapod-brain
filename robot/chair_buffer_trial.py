"""Exp462. Repeat Joint with older, simultaneous or dated sonar packets up to the same cutoff."""
import argparse
from functools import partial
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from robot import blank_turn_trial, chair_trial as old, chair_turn_trial as turn

DELAYS = ("ordinary",)


def polls(trace, depart):
    from robot import echo_clock, return_scan

    end, extra = divmod(int(depart), echo_clock.EVERY)
    start = end - return_scan.BLOCK
    if extra or start < 0 or int(depart) % echo_clock.HZ or end >= len(trace["signal"]):
        raise ValueError("invalid sweep interval")
    return trace["signal"][start:end, :4]


def delivered(trace, depart, arm):
    """Rebuild each packet from the poll clock, not the observer's state."""
    from robot import echo_clock, return_scan
    from spider import world2d

    rate = return_scan.RATE
    end = int(depart) // echo_clock.EVERY
    selected = polls(trace, depart).copy()
    times = np.arange(end - len(selected) + rate, end + 1, rate)
    for i, t in enumerate(times):
        block = selected[i * rate:(i + 1) * rate]
        if arm == "batch":
            block[:, :3] = trace["signal"][t, :3]
        elif arm in ("stamp", "nearest"):
            r = block[:, 3]
            valid = (r > 0.) & (r < world2d.SONAR_MAX)
            keep = rate - 1 if arm == "stamp" else np.argmin(np.where(valid, r, np.inf)) if valid.any() else -1
            block[np.arange(rate) != keep] = np.nan, np.nan, np.nan, world2d.SONAR_MAX
        elif arm != "buffer":
            raise ValueError(arm)
    return selected


def motion(directory, folder, seed, layout, stream, delay, arm, seconds, furniture, tape):
    from robot import chair_buffer, chair_turn_audit, return_walk

    if arm == "joint":
        return turn.motion(directory, folder, seed, layout, stream, delay, arm, seconds, furniture, tape)
    scan = chair_buffer.Scan(arm, return_walk.SPEEDS)
    observe = chair_buffer.sender(arm, scan.packets.append)
    info = {}

    def audit(row, client):
        chair_turn_audit.route(row, client, arm="joint", info=info, echoes=scan.sweep)

    rows, tracks = old.simulate(directory, folder, seed, layout, stream, delay, "copy", ("joint",), seconds,
                                furniture, tape, scans={(layout, "joint"): scan}, check_route=audit, observe=observe)
    trace = tracks["joint"]
    if info["depart"]:
        np.testing.assert_array_equal(scan.sweep, delivered(trace, info["depart"], arm))
    elif scan.sweep is not None:
        raise ValueError("used a packet without a decision")
    return dict(rows["joint"], arm=arm, **blank_turn_trial.strings(info), reused=""), trace


def fork(before, after, first):
    if any(before[k] != after[k] for k in ("trigger_tick", "mark_tick", "depart")):
        raise ValueError("different search or departure")
    if first and (not before["depart"] or int(first) < int(before["depart"])
                  or (before["bend"], before["goal"]) == (after["bend"], after["goal"])):
        raise ValueError("changed order without a different route")


def run(job, *, source):
    directory, seed = job
    old.base.calibrated(directory)
    from robot import chair_buffer, chair_entry_trial, chair_room, guard_report

    saved = guard_report.read(source / f"part-{seed}.tsv")
    original = old.check(saved, seed)
    tape = old.clocks(directory, seed)
    results = [dict(r, **dict.fromkeys(turn.DETAILS, ""), history="", packets="") for r in saved
               if r["estimate"] == "copy" and r["arm"] != "joint" and r["delays"] in DELAYS]
    with TemporaryDirectory() as tmp:
        for layout in chair_room.LAYOUTS:
            furniture = chair_room.Furniture(seed, layout)
            hashes = old.inputs(furniture, seed, layout, tape)
            for stream, delay in product(old.STREAMS, DELAYS):
                expected = original[layout, stream, delay, "copy", "joint"]
                if hashes != (expected["short"]["layout_hash"], expected["short"]["noise_hash"]):
                    raise ValueError("different room or input tape")
                execute = partial(motion, directory, Path(tmp), seed, layout, stream, delay,
                                  furniture=furniture, tape=tape)
                group = {arm: turn.walk(execute, arm) for arm in ("joint", *chair_buffer.EXTRA)}
                for row in turn.records(group, expected, check_fork=fork):
                    ref, trace = group["joint"][row["budget"]]
                    other = group[row["arm"]][row["budget"]][1]
                    history = chair_entry_trial.history(trace, ref["depart"])
                    if chair_entry_trial.history(other, row["depart"]) != history:
                        raise ValueError("changed client prefix")
                    row.update(history="", packets="")
                    if row["depart"]:
                        raw = polls(trace, ref["depart"])
                        np.testing.assert_array_equal(raw, polls(other, row["depart"]))
                        if row["arm"] == "joint":
                            row.update(history=history, packets=json.dumps(raw.tolist(), allow_nan=False,
                                                                          separators=(",", ":")))
                    results.append(row)
    return results


def check(rows, seed):
    from robot import chair_buffer, return_scan
    from spider import world2d

    variants = {"copy": (*old.grid.ARMS, *chair_buffer.EXTRA)}
    groups = old.check(rows, seed, variants, delays=DELAYS)
    for (layout, stream, delay, _, arm), pair in groups.items():
        if arm not in ("joint", *chair_buffer.EXTRA):
            continue
        for budget, row in pair.items():
            joint = groups[layout, stream, delay, "copy", "joint"][budget]
            fork(joint, row, row["first_request"])
            saved = bool(row["depart"]) and arm == "joint"
            if bool(row["history"]) != saved or bool(row["packets"]) != saved:
                raise ValueError("unexpected packet archive")
            if not row["depart"]:
                if row["digest"] != joint["digest"]:
                    raise ValueError("changed walk without a route")
                continue
            raw = np.asarray(json.loads(joint["packets"]))
            if raw.shape != (return_scan.BLOCK, 4) or not np.isfinite(raw).all():
                raise ValueError("missing polls")
            ranges = raw[:, 3].reshape(-1, return_scan.RATE)
            valid = (ranges > 0.) & (ranges < world2d.SONAR_MAX)
            if saved:
                history = np.asarray(json.loads(joint["history"]), float)
                np.testing.assert_array_equal(history[-len(ranges):, 16], ranges[:, -1])
            count = valid.sum()
            if arm in ("joint", "stamp"):
                count = valid[:, -1].sum()
            elif arm == "nearest":
                count = valid.any(axis=1).sum()
            if int(row["used"]) != count or float(row["second"]) != .5 * float(row["bend"]):
                raise ValueError("wrong delivery or second offset")
    return groups


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("source", type=Path, help="per-seed exp459 tables on the scoring PC")
    parser.add_argument("out", type=Path)
    args, seeds = old.selection(parser)
    old.main(args.directory, args.out, seeds, args.workers, execute=partial(run, source=args.source), validate=check)
