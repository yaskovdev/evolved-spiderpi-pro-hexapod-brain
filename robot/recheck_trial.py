"""Exp427. Replay all six policies from the start whenever the new search can change a command."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from robot import blank_turn_trial as prior, early_branch_report, early_branch_trial, flank_trial
from robot import leg_trial, mirror_trial, recheck_prefix, transport_trial


@lru_cache(maxsize=1)
def models(root):
    from robot import outcome_bank, practice_fit

    practice = practice_fit.predictors(root / "exp420")["practice"]
    ratio = outcome_bank.load(root, root / "exp421")
    return lambda x: (practice(x), ratio(x))


def jobs(directory, out):
    checks = early_branch_report.index(recheck_prefix.locked(directory, out))
    for job in early_branch_trial.jobs(directory):
        row = checks.pop(early_branch_report.identity(job[3]))
        if row["retry_tick"]:
            if job[3]["reveal"] or not row["veto"]:
                raise ValueError("a step had already passed at the first heading")
            yield job, row
    if checks:
        raise ValueError("unmatched checks")


def check_search(scan, trigger, trace):
    from robot import echo_clock, return_body

    search = scan.recovery
    side = {"reveal": None, "hold": 0, "retry": trigger["side"]}[search]
    first = trigger["first_tick"]
    last = first if search == "reveal" else trigger["retry_tick"]
    hz = return_body.HZ
    expected = [(t // hz - 1, trace["signal"][t // echo_clock.EVERY, 2]) for t in range(first, last + 1, hz)]
    if scan.checks != expected or scan.side != side or (scan.tried + 1) * hz != last:
        raise ValueError("different decision, heading or command clock")
    return side


def check_route(base, trace, row, path):
    from robot import early_audit, post_pair_report, staged_audit

    if not path or path == "spinhold":
        staged_audit.route(row, trace)
        if prior.digest(base) != prior.digest(trace):
            raise ValueError("same search and route but different motion")
        return None
    history = post_pair_report.history(base)
    if not post_pair_report.same_inputs(history, post_pair_report.history(trace)):
        raise ValueError("different inputs before route choice")
    tick = staged_audit.divergence(base, trace)
    if tick is not None and tick < len(history[2]):
        raise ValueError("route changed before departure")
    early_audit.fixed_route(dict(row, arm=path), trace)
    return tick


def check_choice(row, trace, scan, predict):
    from robot import gain_choices, post_pair_report, rank_routes

    if (row["bend"] is not None) != (scan.choice is not None):
        raise ValueError("missing or spurious route")
    if scan.choice is not None:
        inputs = rank_routes.replay(post_pair_report.history(trace)).inputs
        np.testing.assert_array_equal(inputs, scan.inputs)
        expected = gain_choices.compare(*predict(inputs))["gain"] if predict else "spinhold"
        if expected != scan.choice:
            raise ValueError("online selector disagrees with replay")


def walk(work):
    (directory, room, key, _, old, old_audit), trigger = work
    leg_trial.controller(directory)
    from robot import recheck_search, return_walk, staged_audit

    delays, _ = transport_trial.clocks(transport_trial.ages(directory), key[2], "mid", seconds=flank_trial.SECONDS)
    motion = early_branch_trial.motions(directory, room, key, delays)
    predict = models(directory.parent)
    rows, tracks, paths, sides, route_ticks = {}, {}, {}, {}, {}
    start = trigger["retry_tick"]
    for search in recheck_search.SEARCHES:
        for gain in (False, True):
            arm = search + ("-gain" if gain else "")
            scan = recheck_search.Scan(return_walk.SPEEDS, search, predict if gain else None)
            row, trace = motion(search_move=scan)
            sides[arm] = check_search(scan, trigger, trace)
            check_choice(row, trace, scan, predict if gain else None)
            rows[arm] = prior.strings(dict(row, arm=arm))
            tracks[arm], paths[arm] = trace, scan.choice
            if arm == "reveal":
                if (dict(room=room, **prior.strings(row)) != old or prior.digest(trace) != old_audit["digest"]):
                    raise ValueError(f"changed exp412 control: {room} {key}")

    def compare(rows, tracks, arm, tick):
        search = arm.removesuffix("-gain")
        route_ticks[arm] = check_route(tracks[search], tracks[arm], rows[arm], paths[arm])
        if search == "reveal":
            return None
        changed = staged_audit.divergence(tracks["reveal"], tracks[arm])
        if changed != tick:
            raise ValueError("recovery did not begin on the locked tick")
        return changed

    if staged_audit.divergence(tracks["hold"], tracks["retry"]) != start:
        raise ValueError("step and pause were not paired")
    return judge(directory, room, key, rows, tracks, delays, start, sides, compare, paths, route_ticks)


def judge(directory, room, key, rows, tracks, delays, start, sides, compare, paths, route_ticks):
    from robot import blank_turn_audit

    with TemporaryDirectory() as tmp:
        out = Path(tmp)
        fields = ("q", "action", "decision", "touch", "belly", "initial")
        np.savez(out / mirror_trial.filename(key), **{f"{a}_{k}": t[k] for a, t in tracks.items() for k in fields})
        audits = list(blank_turn_audit.audit(directory, out, room, rows, tracks, delays, start,
                                             sides, compare=compare))
    results = []
    for audit in audits:
        arm = audit["arm"]
        trace, row = tracks[arm], rows[arm]
        touched = np.flatnonzero(trace["touch"])
        if len(touched) and touched[0] != round(500 * float(row["first_s"])):
            raise ValueError("wrong first contact time")
        if bool(audit["override"]) != (sides[arm] is not None):
            raise ValueError("lost or invented search command")
        results.append(dict(room=room, **row, path=paths[arm], route_tick=route_ticks[arm],
                            digest=prior.digest(trace), **{k: audit[k] for k in
                            ("change_tick", "override", "lateral_cm", "during", "walking_ms", "lowering_ms")}))
    return results, tracks


def run(job):
    return walk(job)[0]


def main(directory, out, workers):
    leg_trial.controller(directory)
    from robot import flank_audit
    from robot.mat_replay import write

    work = list(jobs(directory, out))
    flank_audit.donors(directory, directory.parent / "exp412", False)
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, results in enumerate(pool.map(run, work), 1):
            rows.extend(results)
            if i % 8 == 0 or i == len(work):
                print(i, "releases,", len(rows), "walks checked", flush=True)
    write(out / "returns.tsv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    main(args.directory, args.out, args.workers)
