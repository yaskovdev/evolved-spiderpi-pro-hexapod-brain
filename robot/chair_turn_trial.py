"""Exp460. Replay the exp459 Joint walk and change only the two waypoint offsets."""
import argparse
from functools import partial
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from robot import blank_turn_trial, chair_trial as old, command_feedback, phase_trial

EXTRA = ("wide", "level", "both")
VARIANTS = {"copy": (*old.grid.ARMS, *EXTRA)}
DETAILS = ("sonar", "depart", "second", "reused")


def motion(directory, folder, seed, layout, stream, delay, arm, seconds, furniture, tape):
    from robot import chair_turn, chair_turn_audit, return_walk

    info = {}
    scan = chair_turn.Scan(arm, return_walk.SPEEDS)
    rows, tracks = old.simulate(directory, folder, seed, layout, stream, delay, "copy", ("joint",), seconds,
                                furniture, tape, scans={(layout, "joint"): scan},
                                check_route=partial(chair_turn_audit.route, arm=arm, info=info))
    return dict(rows["joint"], arm=arm, **blank_turn_trial.strings(info), reused=""), tracks["joint"]


def walk(execute, arm):
    short = execute(arm, old.deadline.SHORT)
    if phase_trial.source(short[0]) != "long":
        return {"short": short, "finish": short}
    full = execute(arm, old.deadline.FINISH)
    old.deadline.extension(short[0], full[0], short[1], full[1])
    return {"short": short, "finish": full}


def paths(execute):
    joint = walk(execute, "joint")
    result = {"joint": joint}
    wider = abs(float(joint["finish"][0]["sonar"] or 0.)) >= .24
    for arm in EXTRA:
        parent = "wide" if arm == "both" else "joint"
        if not wider and arm in ("wide", "both"):
            same = "joint" if arm == "wide" else "level"
        elif arm != "wide" and not result[parent]["finish"][0]["handoff"]:
            same = parent
        else:
            result[arm] = walk(execute, arm)
            continue
        pair = {}
        for budget, (row, trace) in result[same].items():
            exit_offset = row["bend"] if arm in ("level", "both") else row["second"]
            pair[budget] = dict(row, arm=arm, second=exit_offset, reused=same), trace
        result[arm] = pair
    return result


def fork(before, after, first):
    if any(before[k] != after[k] for k in ("trigger_tick", "mark_tick", "goal", "sonar", "depart", "used")):
        raise ValueError("changed the search or departure")
    same = before["bend"] == after["bend"]
    if same and before["handoff"] != after["handoff"]:
        raise ValueError("changed when the first waypoint was reached")
    earliest = before["handoff"] if same else before["depart"]
    if first and (not earliest or int(first) < int(earliest)):
        raise ValueError("request changed before the relevant waypoint")


def records(group, expected, *, check_fork=fork):
    from robot import chair_turn_audit

    for arm, pair in group.items():
        short_digest = ""
        for budget, (row, trace) in pair.items():
            reference = group["joint"][budget][1]
            record = old.describe(row, trace, reference, prefix=chair_turn_audit.prefix)
            check_fork(group["joint"][budget][0], row, record["first_request"])
            if arm == "both":
                for other in ("wide", "level"):
                    before, track = group[other][budget]
                    fork(before, row, chair_turn_audit.prefix(track, trace)["first_request"])
            if budget == "finish" and phase_trial.source(pair["short"][0]) != "long":
                continue
            record.update(budget=budget, original=short_digest)
            if budget == "short":
                short_digest = record["digest"]
            ref = expected[budget]
            if arm == "joint":
                changed = [k for k, v in blank_turn_trial.strings(record).items() if k not in DETAILS and ref[k] != v]
                if changed:
                    raise ValueError(f"changed exp459 Joint {ref['seed']} {ref['layout']} {budget}: {changed}")
            yield dict(ref, **record)


def run(job, *, source):
    directory, seed = job
    old.base.calibrated(directory)
    from robot import chair_room, guard_report

    saved = guard_report.read(source / f"part-{seed}.tsv")
    original = old.check(saved, seed)
    tape = old.clocks(directory, seed)
    results = [dict(r, **dict.fromkeys(DETAILS, "")) for r in saved if r["estimate"] == "copy" and r["arm"] != "joint"]
    with TemporaryDirectory() as tmp:
        for layout in chair_room.LAYOUTS:
            furniture = chair_room.Furniture(seed, layout)
            hashes = old.inputs(furniture, seed, layout, tape)
            for stream, delay in product(old.STREAMS, command_feedback.DELAYS):
                expected = original[layout, stream, delay, "copy", "joint"]
                if hashes != (expected["short"]["layout_hash"], expected["short"]["noise_hash"]):
                    raise ValueError("different room or input tape")
                execute = partial(motion, directory, Path(tmp), seed, layout, stream, delay,
                                  furniture=furniture, tape=tape)
                results.extend(records(paths(execute), expected))
    return results


def check(rows, seed):
    groups = old.check(rows, seed, VARIANTS)
    for (layout, stream, delay, _, arm), pair in groups.items():
        if arm not in EXTRA:
            continue
        for budget, row in pair.items():
            def reference(a):
                return groups[layout, stream, delay, "copy", a][budget]

            joint = reference("joint")
            fork(joint, row, row["first_request"])
            wide = abs(float(joint["sonar"] or 0.)) >= .24 and arm != "level"
            first = joint["sonar"] if wide else joint["bend"]
            second = "" if not first else float(first) * (.5 if arm == "wide" else 1.)
            if (row["bend"] != first or row["second"] != str(second)
                    or bool(row["first_move"]) != (row["physical"] != joint["physical"])):
                raise ValueError("wrong offsets or physical change")
            same = row["reused"]
            if same:
                before = reference(same)
                if (same == arm or row["digest"] != before["digest"] or row["bend"] != before["bend"]
                        or before["handoff"] and row["second"] != before["second"]):
                    raise ValueError("reused a different motion")
    return groups


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("source", type=Path, help="exp459 per-seed tables on the same scoring machine")
    parser.add_argument("out", type=Path)
    args, seeds = old.selection(parser)
    old.main(args.directory, args.out, seeds, args.workers, execute=partial(run, source=args.source), validate=check)
