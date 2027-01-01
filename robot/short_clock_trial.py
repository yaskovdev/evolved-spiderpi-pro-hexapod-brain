"""Exp435. Replay the short client on the survey and change only its departure choice."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
from itertools import islice, product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from robot import blank_turn_trial, client_trial as client, leg_trial, placement_trial as grid
from robot import recheck_trial, route_fallback_lock, sector_blocks, transport_trial, watch_trial

SETTINGS = ("last-native", "old-block")
LOCK = "c0714f5495393e0a9efe5679950cb39703531390400ac4599f067f5eb37ea574"


@lru_cache(maxsize=1)
def floor(path):
    if sha256(path.read_bytes()).hexdigest() != LOCK:
        raise ValueError("not the published exp434 lock")
    return route_fallback_lock.policies(path)["floor"]


def check_path(row, trace, scan, arm, rule, predict):
    from robot import delivery_audit, early_routes, post_pair_report, rank_routes, short_clock, turn_back_report

    if not row["bend"]:
        if scan.selection is not None:
            raise ValueError("choice without a completed scan")
        delivery_audit.route(row, trace)
        return
    history = post_pair_report.history(trace)
    restored = rank_routes.replay(history)
    np.testing.assert_array_equal(restored.inputs, scan.inputs)
    choice = short_clock.decide(arm, restored.inputs, rule, predict)
    if (choice != scan.selection or scan.choice != choice.path or restored.goal != int(row["goal"])
            or restored.used != int(row["used"]) or restored.used > len(scan.walls)):
        raise ValueError("different decision on the delivered reports")
    first, second = early_routes.PATHS.get(choice.path, (restored.original, restored.original / 2))
    tick = turn_back_report.handoff(trace, first, restored.goal) if first else None
    if (first != float(row["bend"]) or first * scan.second_fraction != second
            or row["handoff"] != (str(tick) if tick is not None else "")):
        raise ValueError("wrong offsets or first waypoint")


def execute(directory, folder, seed, setting, inputs, ages, tape, rule, arm=None):
    from robot import paired_question, return_walk, short_clock

    scans, check = None, None
    if arm:
        predict = recheck_trial.models(directory.parent)
        scans = {(w, "spinhold"): short_clock.Scan(return_walk.SPEEDS, arm, rule, predict) for w in client.WATCHES}

        def check(row, trace):
            check_path(row, trace, scans[row["layout"], "spinhold"], arm, rule, predict)

    cell = setting.split("-")
    batch = client.simulate(directory, folder, seed, cell, tape, arms=("spinhold",) if arm else grid.ARMS, scans=scans)
    rows = {w: {} for w in client.WATCHES}
    for r in batch:
        rows[r["layout"]][r["arm"]] = blank_turn_trial.strings(r)
    checks, tracks = client.audit(folder, seed, cell, rows, inputs, ages, tape, check_route=check)
    result = []
    for audit in checks:
        w, a = audit["layout"], audit["arm"]
        track = tracks[w][a]
        row = rows[w][a]
        decision = dict(source="", request="", path="", features="", menu="")
        if arm and row["bend"]:
            scan = scans[w, a]
            features = paired_question.features(scan.inputs, False, False)
            decision.update(scan.selection._asdict(), features=",".join(map(float.hex, features)),
                            menu=blank_turn_trial.digest({"inputs": scan.inputs}))
        result.append(dict(setting=setting, **row, **decision, **{k: v for k, v in audit.items() if k not in row},
                           digest=blank_turn_trial.digest(track),
                           executed=blank_turn_trial.digest({"commands": track["action"][:, :3]})))
        if arm:
            result[-1]["arm"] = arm
    return result, tracks


def run(job):
    directory, lock, seed = job
    leg_trial.controller(directory)
    from robot import echo_clock, placement_audit, return_scan, short_clock, staged_audit

    inputs = grid.inputs(directory, seed)
    pose = placement_audit.start_pose(seed, inputs)
    ages, _ = transport_trial.clocks(transport_trial.ages(directory), seed, "mid", seconds=watch_trial.SECONDS + 1)
    tape, _ = client.blocks(sector_blocks.library(directory), pose["walk"], seed)
    arms = list(short_clock.PLANNERS)
    if seed in grid.PILOT:
        arms.extend(short_clock.SWITCHES)
    rule = floor(lock)
    results = []
    with TemporaryDirectory() as tmp:
        for setting in SETTINGS:
            args = directory, Path(tmp), seed, setting, inputs, ages, tape, rule
            base, references = execute(*args)
            results.extend(base)
            for arm in arms:
                walked, tracks = execute(*args, arm)
                for row in walked:
                    watch = row["layout"]
                    ref = references[watch]["spinhold"]
                    track = tracks[watch]["spinhold"]
                    change = staged_audit.divergence(ref, track)
                    common = len(ref["queue"])
                    if row["bend"]:
                        leave = int(row["mark_tick"]) + len(return_scan.LOOKS) * echo_clock.HZ
                        common = leave // echo_clock.HZ - 1
                        if track["queue"][common, 0] != leave:
                            raise ValueError("wrong departure clock")
                    np.testing.assert_array_equal(ref["queue"][:common], track["queue"][:common])
                    if change is not None:
                        if not row["bend"] or row["path"] == "spinhold":
                            raise ValueError("motion changed without a new route")
                        if change < leave or change < track["queue"][common, 1]:
                            raise ValueError("motion changed before departure")
                results.extend(walked)
    return results


def verify(directory, rows, seeds):
    from robot import guard_report, short_clock

    keys = ("seed", "setting", "layout", "arm")
    actual = {tuple(r[k] for k in keys): r for r in rows if r["arm"] in grid.ARMS}
    if len(actual) != len(seeds) * len(SETTINGS) * len(client.WATCHES) * len(grid.ARMS):
        raise ValueError("missing control")
    prior = directory.parent / ("exp401-pilot" if seeds == grid.PILOT else "exp401")
    for table in ("returns", "audit"):
        found = set()
        for r in guard_report.read(prior / f"{table}.tsv"):
            if r["setting"] not in SETTINGS:
                continue
            key = tuple(r[k] for k in keys)
            if key in found or any(actual[key][k] != v for k, v in r.items()):
                raise ValueError(f"different exp401 {table}: {key}")
            found.add(key)
        if found != actual.keys():
            raise ValueError("incomplete exp401 references")
    print(len(actual), "matched controls including exp401 motion digests")
    arms = (*grid.ARMS, *short_clock.PLANNERS)
    if seeds == grid.PILOT:
        arms += tuple(short_clock.SWITCHES)
    expected = set(product(map(str, seeds), SETTINGS, client.WATCHES, arms))
    for row in rows:
        expected.remove(tuple(row[k] for k in keys))
    if expected:
        raise ValueError("missing approach")


def assign(group, rule):
    from robot import early_trial, echo_clock, paired_question, return_scan, short_clock

    ref = group["gain64"]
    x = np.array([float.fromhex(v) for v in ref["features"].split(",")]) if ref["features"] else None
    if x is not None:
        time = int(ref["mark_tick"]) / echo_clock.HZ + len(return_scan.LOOKS)
        if (len(x) != len(paired_question.QUESTIONS) or not np.isfinite(x).all() or x[:2].any()
                or x[2] != early_trial.SECONDS - time or not ref["menu"]):
            raise ValueError("wrong departure observations")
    for arm in (*short_clock.PLANNERS, *short_clock.SWITCHES):
        if arm not in group:
            continue
        row = group[arm]
        if (any(row[k] != ref[k] for k in ("mark_tick", "trigger_tick", "goal", "features", "menu"))
                or (x is not None) != bool(row["bend"])):
            raise ValueError("different search or sweep")
        if x is None:
            if any(row[k] for k in ("request", "source", "path")) or row["digest"] != group["spinhold"]["digest"]:
                raise ValueError("choice without a route")
        elif (not row["request"] or not row["path"] or row["source"] != short_clock.source(arm, x, rule)
              or row["request"] not in ("gain", row["path"])):
            raise ValueError("inconsistent route selection")
    for arm in short_clock.SWITCHES:
        source = short_clock.source(arm, x, rule)
        assigned = dict(group[source], arm=arm)
        if arm in group and group[arm] != assigned:
            raise ValueError("online switch differs from the assigned motion")
        group[arm] = assigned


def groups(rows, rule):
    cases = defaultdict(dict)
    for row in rows:
        block = cases[row["setting"], row["layout"], int(row["seed"])]
        if row["arm"] in block:
            raise ValueError("duplicate approach")
        block[row["arm"]] = row
    for group in cases.values():
        assign(group, rule)
    return cases


def main(directory, out, lock, workers, pilot):
    leg_trial.controller(directory)
    from robot import guard_report
    from robot.mat_replay import write

    rule = floor(lock)
    seeds = grid.PILOT if pilot else grid.SEEDS
    if not pilot:
        online = guard_report.read(out.parent / "pilot" / "motions.tsv")
        verify(directory, online, grid.PILOT)
        groups(online, rule)
    out.mkdir(parents=True, exist_ok=True)
    records = []
    parts = {out / f"part-{i:04d}.tsv": seeds[i:i + client.CHUNK] for i in range(0, len(seeds), client.CHUNK)}
    missing = {path for path in parts if not path.exists()}
    jobs = ((directory, lock, s) for path, chunk in parts.items() if path in missing for s in chunk)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = pool.map(run, jobs)
        for i, (part, chunk) in enumerate(parts.items(), 1):
            if part in missing:
                rows = [blank_turn_trial.strings(r) for batch in islice(results, len(chunk)) for r in batch]
                groups(rows, rule)
                write(part.with_suffix(".tmp"), rows)
                part.with_suffix(".tmp").replace(part)
            records.extend(guard_report.read(part))
            print(min(i * client.CHUNK, len(seeds)), "placements,", len(records), "audited motions", flush=True)
    verify(directory, records, seeds)
    groups(records, rule)
    write(out / "motions.tsv", records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297 beside exp347, exp401, exp401-pilot, exp420 and exp421")
    parser.add_argument("out", type=Path, help="pilot (with --pilot) then main beside it")
    parser.add_argument("--lock", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    main(args.directory, args.out, args.lock, args.workers, args.pilot)
