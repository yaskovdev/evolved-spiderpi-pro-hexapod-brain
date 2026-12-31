"""Exp413. Walk the old fixed routes only where Reveal both moved and chose a route."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from robot import blank_turn_report, blank_turn_trial as prior, flank_trial as gate, frozen_sweep_trial
from robot import leg_trial, mirror_trial, post_visibility, shared_trial, transport_trial


def jobs(directory):
    from robot import guard_report, region_report

    root = directory.parent / "exp412"
    rows, audits = (blank_turn_report.indexed(root / f"{f}.tsv") for f in ("returns", "audit"))
    choices = guard_report.read(root / "choices.tsv")
    keys = [(room, key) for room in post_visibility.ROOMS for key in shared_trial.keys()]
    for (room, key), c in zip(keys, choices, strict=True):
        if room != c["room"] or key != region_report.key(c):
            raise ValueError("changed start order")
        tag = (room, *key, "reveal")
        if bool(c["reveal"]) != (tag in rows) or (tag in rows) != (tag in audits):
            raise ValueError("unmatched intervention")
        if c["reveal"]:
            yield directory, room, key, c, rows[tag], audits[tag]


def compare(rows, tracks, arm, _tick):
    from robot import early_audit, post_pair_report, staged_audit

    row, trace = rows[arm], tracks[arm]
    if arm == "reveal":
        staged_audit.route(row, trace)
        return None
    ref = rows["reveal"]
    if any(ref[k] != row[k] for k in ("mark_tick", "trigger_tick", "scan_s", "used", "goal", "gap", "intrusion_cm")):
        raise ValueError("different search, scan or destination")
    history = post_pair_report.history(tracks["reveal"])
    if not post_pair_report.same_inputs(history, post_pair_report.history(trace)):
        raise ValueError("changed delivered prefix")
    changed = staged_audit.divergence(tracks["reveal"], trace)
    if changed is not None and changed < len(history[2]):
        raise ValueError("route changed before departure")
    early_audit.fixed_route(row, trace)
    return changed


def walk(job, paths=None):
    directory, room, key, c, old, check = job
    make = leg_trial.controller(directory)
    from robot import after_shift, blank_turn_audit, early_routes, post_pair_report, return_body, return_walk

    tick, side = int(c["tick"]), int(c["reveal"])
    scene = partial(gate.scene, directory=directory, sample=post_visibility.ROOMS[room])
    delays, _ = transport_trial.clocks(transport_trial.ages(directory), key[2], "mid", seconds=gate.SECONDS)
    rows, tracks, choices = {}, {}, {}
    shift = history = None
    if paths is None:
        paths = (*after_shift.SIDED, *early_routes.PATHS)
    for method in ("reveal", *paths):
        if method in rows:
            continue
        scan = after_shift.Scan(return_walk.SPEEDS, method)
        row, trace = frozen_sweep_trial.motion(make, key, delays, "spinhold", None, make_scene=scene,
                                              seconds=gate.SECONDS, search_move=scan)
        if ((scan.tried + 1) * return_body.HZ != tick or scan.side != side or not scan.lateral
                or (row["bend"] is not None) != (scan.choice is not None)):
            raise ValueError(f"changed search or missing decision: {room} {key}")
        label = scan.choice or "reveal"
        if method in after_shift.SIDED:
            choices[method] = label
        record = prior.strings(dict(row, arm=label))
        if method == "reveal":
            if dict(room=room, **record) != old or prior.digest(trace) != check["digest"]:
                raise ValueError(f"could not reproduce Reveal: {room} {key}")
            shift = scan.shift_m
            if shift is not None:
                history = post_pair_report.history(trace)
        elif scan.shift_m != shift:
            raise ValueError("different odometry at departure")
        if label in rows:
            if record != rows[label] or prior.digest(trace) != prior.digest(tracks[label]):
                raise ValueError("identical routes produced different walks")
        else:
            rows[label], tracks[label] = record, trace
        if history is None:
            break
    with TemporaryDirectory() as tmp:
        out = Path(tmp)
        fields = ("q", "action", "decision", "touch", "belly", "initial")
        np.savez(out / mirror_trial.filename(key), **{f"{a}_{k}": t[k] for a, t in tracks.items() for k in fields})
        audit = list(blank_turn_audit.audit(directory, out, room, rows, tracks, delays, tick,
                                           dict.fromkeys(rows, side), compare=compare))
    for r in audit:
        r["digest"] = prior.digest(tracks[r["arm"]])
        if r["arm"] == "reveal" and any(check[k] != v for k, v in prior.strings(r).items() if k != "change_tick"):
            raise ValueError("different reference audit")
    decision = dict(room=room, condition=key[0], layout=key[1], seed=key[2], tick=tick, side=side,
                    departure=len(history[2]) if history is not None else None, transverse_m=shift,
                    stay=choices.get("stay"), cross=choices.get("cross"))
    return decision, rows, audit, history, tracks


def run(job):
    decision, rows, audit, history, _ = walk(job)
    room = decision["room"]
    return (decision, [dict(room=room, **r) for r in rows.values()],
            [dict(room=room, **r) for r in audit], history)


def main(directory, out, workers):
    leg_trial.controller(directory)
    from robot import flank_audit, post_pair_report
    from robot.mat_replay import write

    work = list(jobs(directory))
    out.mkdir(exist_ok=False, parents=True)
    flank_audit.donors(directory, directory.parent / "exp412", False)
    histories = {room: {} for room in post_visibility.ROOMS}
    choices, returns, audit = [], [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (job, result) in enumerate(zip(work, pool.map(run, work), strict=True), 1):
            decision, rows, checks, history = result
            choices.append(decision)
            returns.extend(rows)
            audit.extend(checks)
            if history is not None:
                histories[job[1]][job[2]] = history
            if i % 32 == 0 or i == len(work):
                write(out / "choices.tsv", choices)
                write(out / "returns.tsv", returns)
                write(out / "audit.tsv", audit)
                for room, cases in histories.items():
                    if cases:
                        post_pair_report.save(out / f"{room}.npz", cases)
                print(i, "steps,", len(returns), "walks checked", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297 alongside exp347 and exp412")
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    main(args.directory, args.out, args.workers)
