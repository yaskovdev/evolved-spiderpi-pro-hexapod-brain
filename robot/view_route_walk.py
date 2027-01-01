"""Exp429. Cross each permitted search action with every offset on its own observed approach."""
from collections import defaultdict
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from robot import blank_turn_report, blank_turn_trial as prior, flank_trial as gate, frozen_sweep_trial
from robot import leg_trial, mirror_trial, recheck_trial, search_menu_prefix, sector_blocks, transport_trial
from robot import view_route_trial as trial


def survey(out, seeds, *, rooms=trial.ROOMS):
    from robot import guard_report, region_report, view_route

    controls = blank_turn_report.indexed(out / "controls.tsv")
    offers = defaultdict(list)
    if (out / "offers.tsv").exists():
        for r in guard_report.read(out / "offers.tsv"):
            tag = r["room"], region_report.key(r)
            for k in ("delay", "tick", "reveal"):
                r[k] = int(r[k]) if r[k] else None
            for k in ("yaw", "left", "right", "turn"):
                r[k] = float(r[k]) if r[k] else None
            offers[tag].append(r)
    for room, key in trial.starts(seeds, rooms=rooms):
        base = {a: controls.pop((room, *key, a)) for a in blank_turn_report.BASES}
        checks = offers.pop((room, key), [])
        yield room, key, base, checks, view_route.schedules(checks)
    if controls or offers:
        raise ValueError("extra control or search check")


def motion(directory, room, key, *, sample=trial.draw):
    make = leg_trial.controller(directory)
    delays, _ = transport_trial.clocks(transport_trial.ages(directory), key[2], "mid", seconds=gate.SECONDS)
    run = partial(frozen_sweep_trial.motion, make, key, delays, "spinhold", None, seconds=gate.SECONDS,
                  make_scene=trial.scene(directory, room, sample=sample))
    return run, delays


def check_search(track, scan, schedule, checks):
    from robot import search_menu

    delay, side = search_menu.SCHEDULES[schedule]
    search_menu_prefix.compare(scan, checks if delay is None else checks[:delay + 1])
    if scan.side != side:
        raise ValueError("unavailable search action")
    if delay is not None:
        check = checks[delay]
        tick = check["tick"]
        if (trial.fingerprint(trial.delivered(track, tick)) != check["prefix"]
                or not check["turn"] or track["action"][tick, 0]):
            raise ValueError("different input or intervention clock")
        return tick
    return None


def judge(directory, room, key, rows, tracks, delays, tick, side):
    def compare(rows, tracks, arm, _tick):
        ref = rows["spinhold"]
        if any(ref[k] != rows[arm][k] for k in ("mark_tick", "trigger_tick", "scan_s", "used", "goal",
                                                "gap", "intrusion_cm")):
            raise ValueError("different search, scan or endpoint")
        return recheck_trial.check_route(tracks["spinhold"], tracks[arm], rows[arm], arm)

    yield from audit(directory, room, key, rows, tracks, delays, tick, dict.fromkeys(rows, side), compare)


def audit(directory, room, key, rows, tracks, delays, tick, sides, compare, *, sample=trial.draw):
    from robot import blank_turn_audit, sector_audit

    stream = key[1].split("-")[1]
    frames = sector_blocks.sequences(directory, key[2], gate.SECONDS)
    with TemporaryDirectory() as tmp:
        out = Path(tmp)
        fields = ("q", "action", "decision", "touch", "belly", "initial")
        np.savez(out / mirror_trial.filename(key), **{f"{a}_{k}": t[k] for a, t in tracks.items() for k in fields})
        yield from blank_turn_audit.audit_traces(
            out, rows, tracks, delays, tick, sides, compare=compare,
            draw=partial(sample, room), seconds=gate.SECONDS,
            sectors=lambda x: sector_audit.expected(x, stream, frames))


def walk(directory, room, key, schedule, checks, original, *, paths=None):
    run, delays = motion(directory, room, key)
    from robot import gain_choices, post_pair_report, rank_routes, return_walk, search_menu, view_route

    predict = recheck_trial.models(directory.parent)
    rows, tracks = {}, {}
    gain = history = None
    _, side = search_menu.SCHEDULES[schedule]
    if paths is None:
        paths = rank_routes.MENU[1:]
    for route in ("spinhold", *paths):
        if side == 0 and route not in ("spinhold", gain):
            continue
        scan = view_route.Scan(return_walk.SPEEDS, schedule, route)
        row, track = run(search_move=scan)
        tick = check_search(track, scan, schedule, checks)
        if scan.choice != (route if row["bend"] is not None else None):
            raise ValueError("unexpected route choice")
        rows[route], tracks[route] = prior.strings(dict(row, arm=route)), track
        if route == "spinhold":
            if schedule == "turn" and prior.digest(track) != original:
                raise ValueError("SpinHold control changed")
            if row["bend"] is None:
                break
            history = post_pair_report.history(track)
            replay = rank_routes.replay(history)
            np.testing.assert_array_equal(replay.inputs, scan.inputs)
            gain = gain_choices.compare(*predict(replay.inputs))["gain"]
    results = []
    stamp = trial.fingerprint(history) if history is not None else None
    for audit in judge(directory, room, key, rows, tracks, delays, tick, side):
        arm = audit["arm"]
        trace, row = tracks[arm], rows[arm]
        touched = np.flatnonzero(trace["touch"])
        if len(touched) and touched[0] != round(500 * float(row["first_s"])):
            raise ValueError("wrong first contact")
        if bool(audit["override"]) != (side is not None):
            raise ValueError("missing search command")
        if audit["departure"] != (len(history[-1]) if history is not None else None):
            raise ValueError("departure outside the scored prefix")
        results.append(dict(row, room=room, schedule=schedule, gain=gain, inputs=stamp, tick=tick,
                            digest=prior.digest(trace), **{k: audit[k] for k in
                            ("departure", "change_tick", "override", "during", "walking_ms", "lowering_ms")}))
    return results, tracks, history


def run(directory, room, key, schedule, checks, original, *, folder):
    rows, _, history = walk(directory, room, key, schedule, checks, original)
    if history is not None:
        np.savez_compressed(folder / f"{room}-{key[1]}-{key[2]}-{schedule}.npz", *history)
    return rows


def main(directory, out, seeds, workers):
    leg_trial.controller(directory)
    from robot import flank_audit, post_pair_report
    from robot.mat_replay import write

    flank_audit.donors(directory, out, False, seeds=seeds)
    jobs = [(directory, room, key, schedule, checks, base["spinhold"]["digest"])
            for room, key, base, checks, schedules in survey(out, seeds) for schedule in schedules]
    parts = out / "motions"
    rows, histories = [], {room: {} for room in trial.ROOMS}
    for job, batch in trial.batches(out, jobs, partial(run, folder=parts), workers, parts.name):
        _, room, key, schedule, _, original = job
        ref = batch[0]
        if (ref["room"], ref["layout"], int(ref["seed"]), ref["schedule"]) != (room, key[1], key[2], schedule):
            raise ValueError("mismatched checkpoint")
        if schedule == "turn" and ref["digest"] != original:
            raise ValueError("stale Turn")
        if ref["inputs"]:
            with np.load(parts / f"{room}-{key[1]}-{key[2]}-{schedule}.npz") as z:
                history = tuple(z[f"arr_{i}"] for i in range(3))
            if trial.fingerprint(history) != ref["inputs"]:
                raise ValueError("stale departure")
            histories[room][schedule, key[1], key[2]] = history
        rows.extend(batch)
    for room, records in histories.items():
        if records:
            post_pair_report.save(out / f"{room}.npz", records)
    write(out / "returns.tsv", rows)
    print(len(jobs), "searches,", len(rows), "audited motions", flush=True)


if __name__ == "__main__":
    main(*trial.arguments(__doc__))
