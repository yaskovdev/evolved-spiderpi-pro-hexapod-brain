"""Exp461. Execute the five approaches from Joint's own scan. No geometry input to the chooser."""
import argparse
from functools import partial
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from robot import blank_turn_trial, chair_trial as old, chair_turn_trial as turn

DELAYS = ("ordinary",)


def geometry(arm, joint):
    if arm == "straight":
        return 0., .75
    if arm in ("side", "diagonal"):
        offset = .36 * np.sign(joint)
    else:
        offset = {"diagleft": .36, "diagright": -.36, "sideleft": .36, "sideright": -.36}[arm]
    return offset, 1. if arm in ("side", "sideleft", "sideright") else .75


def motion(directory, folder, seed, layout, stream, delay, arm, seconds, furniture, tape):
    from robot import chair_entry, chair_turn_audit, return_walk

    if arm == "joint":
        return turn.motion(directory, folder, seed, layout, stream, delay, arm, seconds, furniture, tape)
    info = {}
    scan = chair_entry.Scan(arm, return_walk.SPEEDS)
    audit = partial(chair_turn_audit.route, arm=arm, info=info, entry=geometry)
    rows, tracks = old.simulate(directory, folder, seed, layout, stream, delay, "copy", ("joint",), seconds,
                                furniture, tape, scans={(layout, "joint"): scan}, check_route=audit)
    return dict(rows["joint"], arm=arm, **blank_turn_trial.strings(info), reused=""), tracks["joint"]


def history(trace, depart):
    """One row per decision. The poll is old, the pose current, and the last order already sent."""
    if not depart:
        return ""
    from robot import echo_clock

    d = trace["decision"]
    d = d[d[:, 0] <= int(depart), :13]
    ticks = d[:, 0].astype(int)
    if not len(d) or ticks[-1] != int(depart) or not np.array_equal(ticks, trace["queue"][:len(d), 0]):
        raise ValueError("missing decision at departure")
    polls = ticks // echo_clock.EVERY
    prior = np.vstack((np.zeros(3), trace["queue"][:len(d) - 1, 2:5]))
    s = trace["signal"]
    values = np.column_stack((d, s[polls, :3], s[polls - 1, 3], prior))
    if not np.array_equal(np.isposinf(d[:, 11]), np.isposinf(d[:, 12])):
        raise ValueError("partial target")
    target_missing = np.zeros_like(values, dtype=bool)
    target_missing[:, 11:13] = np.isposinf(d[:, 11:13])
    return json.dumps(np.where(target_missing, None, values).tolist(), allow_nan=False, separators=(",", ":"))


def fork(before, after, first):
    if any(before[k] != after[k] for k in ("trigger_tick", "mark_tick", "goal", "sonar", "depart", "used")):
        raise ValueError("changed search or endpoint")
    if first and (not before["depart"] or int(first) < int(before["depart"])):
        raise ValueError("entry changed before departure")


def paths(execute):
    from robot import chair_entry as entry

    joint = turn.walk(execute, "joint")
    group = {"joint": joint}
    for arm in entry.OPTIONS:
        if joint["finish"][0]["depart"]:
            group[arm] = turn.walk(execute, arm)
        else:
            group[arm] = {k: (dict(r, arm=arm, reused="joint"), t) for k, (r, t) in joint.items()}
    for budget in old.BUDGETS:
        ref, trace = joint[budget]
        observed = history(trace, ref["depart"])
        for arm in entry.OPTIONS:
            row, t = group[arm][budget]
            if history(t, row["depart"]) != observed:
                raise ValueError("different information at departure")
        for shape in entry.SHAPES:
            chosen = entry.select(shape, float(ref["bend"] or 0.))
            row, t = group[chosen][budget]
            group.setdefault(shape, {})[budget] = dict(row, arm=shape, reused=chosen), t
    return group


def run(job, *, source):
    directory, seed = job
    old.base.calibrated(directory)
    from robot import chair_room, guard_report

    saved = guard_report.read(source / f"part-{seed}.tsv")
    original = old.check(saved, seed)
    tape = old.clocks(directory, seed)
    results = [dict(r, **dict.fromkeys(turn.DETAILS, ""), history="") for r in saved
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
                group = paths(execute)
                for r in turn.records(group, expected, check_fork=fork):
                    trace = group[r["arm"]][r["budget"]][1]
                    r["history"] = history(trace, r["depart"]) if r["arm"] == "joint" else ""
                    results.append(r)
    return results


def check(rows, seed):
    from robot import chair_entry as entry

    extra = (*entry.OPTIONS, *entry.SHAPES)
    variants = {"copy": (*old.grid.ARMS, *extra)}
    groups = old.check(rows, seed, variants, delays=DELAYS)
    for (layout, stream, delay, _, arm), pair in groups.items():
        if arm not in extra:
            continue
        for budget, r in pair.items():
            joint = groups[layout, stream, delay, "copy", "joint"][budget]
            fork(joint, r, r["first_request"])
            offset, _ = geometry(arm, float(joint["bend"] or 0.))
            if (bool(joint["history"]) != bool(r["depart"]) or r["history"]
                    or r["bend"] != (str(float(offset)) if r["depart"] else "") or r["second"] != r["bend"]):
                raise ValueError("wrong approach or history")
            if arm in entry.SHAPES:
                ref = groups[layout, stream, delay, "copy", r["reused"]][budget]
                chosen = entry.select(arm, float(joint["bend"] or 0.))
                if r["reused"] != chosen or any(v != ref[k] for k, v in r.items() if k not in ("arm", "reused")):
                    raise ValueError("sign did not select the executed walk")
            elif not joint["depart"] and r["digest"] != joint["digest"]:
                raise ValueError("motion changed without a departure")
    return groups


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("source", type=Path, help="per-seed exp459 tables on the scoring PC")
    parser.add_argument("out", type=Path)
    args, seeds = old.selection(parser)
    old.main(args.directory, args.out, seeds, args.workers, execute=partial(run, source=args.source), validate=check)
