"""Exp420. Check the original search again, then collect menus only after an actual step."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np

from robot import blank_turn_trial, clutter_trial, early_trial, frozen_sweep_trial, leg_trial
from robot import mirror_trial, practice_trial, transport_trial


def compare(rows, tracks, arm, tick):
    from robot import after_shift_trial, blank_turn_audit, staged_audit

    if arm == "spinhold":
        return blank_turn_audit.compare_search(rows, tracks, arm, tick)
    change = after_shift_trial.compare(rows, tracks, arm, tick)
    if arm == "reveal" and staged_audit.divergence(tracks["spinhold"], tracks[arm]) != tick:
        raise ValueError("walk did not first change at the blank turn")
    return change


def run(job):
    directory, key, old, original = job
    make = leg_trial.controller(directory)
    from robot import after_shift, blank_turn_audit, early_routes, post_pair_report, return_body, return_walk

    condition, layout, seed = key
    seconds = early_trial.SECONDS
    delays, _ = transport_trial.clocks(transport_trial.ages(directory), seed, "mid", seconds=seconds)
    scene = partial(clutter_trial.scene, sample=practice_trial.draw)
    walk = partial(frozen_sweep_trial.motion, make, key, delays, "spinhold", None, make_scene=scene, seconds=seconds)
    row, trace = walk()
    if blank_turn_trial.strings(row) != old or bool(old["bend"]) != (original is not None):
        raise ValueError(f"changed initial search: {key}")
    if original is not None and not post_pair_report.same_inputs(original, post_pair_report.history(trace)):
        raise ValueError("changed initial departure history")

    prefix = blank_turn_audit.fork(trace)
    tick = prefix[0] if prefix is not None else None
    gaps, counts, sides = blank_turn_audit.options(prefix)
    side = sides.get("reveal")
    rows, tracks = dict(spinhold=old), dict(spinhold=trace)
    history = shift = None
    if side is not None:
        for arm in ("reveal", *early_routes.PATHS):
            scan = after_shift.Scan(return_walk.SPEEDS, arm)
            row, tracks[arm] = walk(search_move=scan)
            if ((scan.tried + 1) * return_body.HZ != tick or scan.gaps != gaps or scan.scores != counts
                    or scan.side != side or not scan.lateral or not row["moved_before"]):
                raise ValueError(f"wrong search intervention: {key} {arm}")
            rows[arm] = blank_turn_trial.strings(dict(row, arm=arm))
            if row["bend"] is None:
                if arm != "reveal" or scan.choice is not None:
                    raise ValueError("missing post-step decision")
                break
            if scan.choice != arm:
                raise ValueError("wrong fixed path")
            if arm == "reveal":
                history = post_pair_report.history(tracks[arm])
                shift = scan.shift_m
            elif shift != scan.shift_m:
                raise ValueError("changed measured displacement")

    def sectors(native):
        if clutter_trial.noisy(layout):
            return np.minimum(native, clutter_trial.interference(seed)[:len(native)])
        return native

    with TemporaryDirectory() as tmp:
        out = Path(tmp)
        fields = ("q", "action", "decision", "touch", "belly", "initial")
        np.savez(out / mirror_trial.filename(key), **{f"{a}_{k}": t[k] for a, t in tracks.items() for k in fields})
        moves = {a: side for a in rows if a != "spinhold"}
        audit = list(blank_turn_audit.audit_traces(out, rows, tracks, delays, tick, moves, compare=compare,
                                                 draw=practice_trial.draw, seconds=seconds, sectors=sectors))
    for r in audit:
        r["digest"] = blank_turn_trial.digest(tracks[r["arm"]])
    choice = dict(condition=condition, layout=layout, seed=seed, tick=tick, side=side,
                  left=gaps.get(1), right=gaps.get(-1), transverse_m=shift,
                  departure=None if history is None else len(history[2]))
    return choice, list(rows.values()), audit, history


def batch_jobs(directory, source, batch, wait):
    from robot import guard_report, post_pair_report, region_report

    deadline = time.monotonic() + wait
    while not source.exists() and time.monotonic() < deadline:
        time.sleep(5)
    old = [r for r in guard_report.read(source / "returns.tsv") if r["arm"] == "spinhold"]
    histories = post_pair_report.load(source / "histories.npz")
    if [region_report.key(r) for r in old] != batch or histories.keys() != {
            region_report.key(r) for r in old if r["bend"]}:
        raise ValueError("incomplete central training data")
    return [(directory, k, r, histories.get(k)) for k, r in zip(batch, old, strict=True)]


def main(directory, out, workers, wait):
    leg_trial.controller(directory)
    from robot import guard_report, post_pair_report, region_report
    from robot.mat_replay import write

    keys = practice_trial.schedule(directory.parent, out)
    dest = out / "step"
    dest.mkdir(exist_ok=True)
    choices, rows, checks, prefixes = [], [], [], {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i in range(0, len(keys), clutter_trial.CHUNK):
            part = dest / f"part-{i:04d}"
            batch = keys[i:i + clutter_trial.CHUNK]
            if not part.exists():
                jobs = batch_jobs(directory, out / "shade" / part.name, batch, wait)
                results = list(pool.map(run, jobs))
                with TemporaryDirectory(dir=dest) as tmp:
                    path = Path(tmp) / "checked"
                    path.mkdir()
                    write(path / "choices.tsv", [r[0] for r in results])
                    write(path / "returns.tsv", [row for r in results for row in r[1]])
                    write(path / "audit.tsv", [row for r in results for row in r[2]])
                    scans = {region_report.key(r): h for r, _, _, h in results if h is not None}
                    if scans:
                        post_pair_report.save(path / "histories.npz", scans)
                    path.rename(part)
            decisions = guard_report.read(part / "choices.tsv")
            if [region_report.key(r) for r in decisions] != batch:
                raise ValueError("wrong training batch")
            choices.extend(decisions)
            rows.extend(guard_report.read(part / "returns.tsv"))
            checks.extend(guard_report.read(part / "audit.tsv"))
            if (part / "histories.npz").exists():
                prefixes.update(post_pair_report.load(part / "histories.npz"))
            print(len(choices), "searches,", len(prefixes), "post-step departures,", len(rows), "walks", flush=True)
    if prefixes.keys() != {region_report.key(r) for r in choices if r["departure"]}:
        raise ValueError("incomplete post-step menu collection")
    write(dest / "choices.tsv", choices)
    write(dest / "returns.tsv", rows)
    write(dest / "audit.tsv", checks)
    post_pair_report.save(dest / "histories.npz", prefixes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297 alongside exp404")
    parser.add_argument("out", type=Path, help="exp420 with original Shade motions")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--wait", type=int, default=0, help="seconds to allow per outstanding Shade batch")
    args = parser.parse_args()
    main(args.directory, args.out, args.workers, args.wait)
