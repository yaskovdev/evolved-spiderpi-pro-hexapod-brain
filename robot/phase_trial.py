"""Exp436. Give the client extra time after confirmation, or even without a target."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import islice, product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from robot import blank_turn_trial, client_trial as client, leg_trial, mirror_trial, placement_trial as grid
from robot import sector_blocks, transport_trial

SHORT, LONG = 24, 40
SETTINGS = ("last-native", "old-block")
BUDGETS = ("short", "finish", "long")


def execute(directory, folder, seed, setting, inputs, tape, seconds):
    ages, _ = transport_trial.clocks(transport_trial.ages(directory), seed, "mid", seconds=seconds)
    cell = setting.split("-")
    rows = {w: {} for w in client.WATCHES}
    for r in client.simulate(directory, folder, seed, cell, tape, limit=seconds):
        rows[r["layout"]][r["arm"]] = blank_turn_trial.strings(r)
    checks, tracks = client.audit(folder, seed, cell, rows, inputs, ages, tape, limit=seconds)
    for check in checks:
        watch, arm = check["layout"], check["arm"]
        row = rows[watch][arm]
        row.update(blank_turn_trial.strings(check), digest=blank_turn_trial.digest(tracks[watch][arm]))
    return rows, tracks


def prefixes(short, long, a, b):
    from robot import echo_clock, watch_audit

    n = len(a["action"])
    if (n != min(SHORT * echo_clock.HZ, len(b["action"])) or a.keys() != b.keys()
            or short["stop"] not in ("still", "timeout") and short["stop"] != long["stop"]):
        raise ValueError("changed motion or stop before the extension")
    complete = short["stop"] not in ("still", "timeout")
    watch_audit.compare(b, a, complete)
    if complete and short["digest"] != long["digest"]:
        raise ValueError("changed early stop or lowering")


def source(short):
    if short["stop"] == "timeout" and short["mark_tick"]:
        return "long"
    return "short"


def online(directory, tmp, seed, setting, tape, results):
    folder = tmp / "finish"
    batch = client.simulate(directory, folder, seed, setting.split("-"), tape, limit=LONG, search_limit=SHORT)
    for r in batch:
        watch, arm = r["layout"], r["arm"]
        take = source(results["short"][0][watch][arm])
        expected = results[take][0][watch][arm]
        if any(expected[k] != v for k, v in blank_turn_trial.strings(r).items()):
            raise ValueError("online extension differs from whole-motion assignment")
    for w in client.WATCHES:
        path = mirror_trial.filename((grid.CONDITION, w, seed))
        with (np.load(folder / path) as actual, np.load(tmp / "short" / path) as a,
              np.load(tmp / "long" / path) as b):
            if set(actual.files) != set(a.files) or set(a.files) != set(b.files):
                raise ValueError("incomplete online replay")
            for k in actual.files:
                row = results["short"][0][w][k.split("_")[0]]
                expected = b if source(row) == "long" else a
                np.testing.assert_array_equal(actual[k], expected[k], err_msg=k)


def replay(directory, tmp, seed, setting, check_online):
    leg_trial.controller(directory)
    from robot import echo_clock, placement_audit

    inputs = grid.inputs(directory, seed)
    pose = placement_audit.start_pose(seed, inputs)
    tape, _ = client.blocks(sector_blocks.library(directory), pose["walk"], seed, seconds=LONG)
    results = {name: execute(directory, tmp / name, seed, setting, inputs, tape, seconds)
               for name, seconds in (("short", SHORT), ("long", LONG))}
    (short, a), (long, b) = results["short"], results["long"]
    for w, arm in product(client.WATCHES, grid.ARMS):
        row = short[w][arm]
        prefixes(row, long[w][arm], a[w][arm], b[w][arm])
        # The six pilot starts have neither a confirmation nor a pending rest at the cut.
        if row["mark_tick"] == str(SHORT * echo_clock.HZ) or row["pending"] == "1":
            check_online = True
    if check_online:
        online(directory, tmp, seed, setting, tape, results)
    return results


def run(job):
    directory, seed = job
    records = []
    for setting in SETTINGS:
        with TemporaryDirectory() as tmp:
            results = replay(directory, Path(tmp), seed, setting, seed in grid.PILOT)
            for budget, (rows, _) in results.items():
                for w, arm in product(client.WATCHES, grid.ARMS):
                    records.append(dict(setting=setting, budget=budget, **rows[w][arm]))
    return records


def collect(directory, records, seeds):
    from robot import echo_clock, guard_report, leg_report

    def key(r):
        return int(r["seed"]), r["setting"], r["layout"], r["arm"]

    cases = {k: {} for k in product(seeds, SETTINGS, client.WATCHES, grid.ARMS)}
    for row in records:
        k = key(row)
        group = cases[k]
        if row["budget"] not in ("short", "long") or row["budget"] in group:
            raise ValueError("extra or duplicate motion")
        seed, _, _, arm = k
        load = int(row["walking_ms"]) + int(row["lowering_ms"]) > 0
        limit = SHORT if row["budget"] == "short" else LONG
        stop, ticks = row["stop"], int(row["ticks"])
        mark = int(row["mark_tick"] or 0)
        if (row["condition"] != grid.CONDITION or int(row["cell"]) != grid.cell(seed)
                or row["walk"] != grid.CELLS[grid.cell(seed)][0] or len(row["digest"]) != 64
                or stop not in (*leg_report.STOPS, "edge") or (stop == "still") != (arm == "still")
                or ticks > limit * echo_clock.HZ or stop in ("timeout", "still") and ticks != limit * echo_clock.HZ
                or not 0 <= mark <= ticks or bool(mark) != bool(int(row["confirmed"]))
                or arm == "still" and (int(row["touch"]) or load) or int(row["hit"]) > load
                or int(row["hit"]) != (stop == "rest" and float(row["loaded"]) >= .5)
                or int(row["clean"]) != (int(row["hit"]) and not int(row["touch"]))):
            raise ValueError(f"inconsistent motion: {k}")
        group[row["budget"]] = row
    prior = directory.parent / ("exp401-pilot" if seeds == grid.PILOT else "exp401")
    for table in ("returns", "audit"):
        missing = set(cases)
        for ref in guard_report.read(prior / f"{table}.tsv"):
            if ref["setting"] in SETTINGS:
                k = key(ref)
                missing.remove(k)
                if any(cases[k]["short"][field] != value for field, value in ref.items()):
                    raise ValueError(f"different exp401 {table}: {k}")
        if missing:
            raise ValueError("incomplete exp401 reference")
    for k, group in cases.items():
        a, b = group["short"], group["long"]
        mark = int(b["mark_tick"] or 0)
        if (any(a[f] != b[f] for f in ("distance", "heading", "hidden", "ghost", "offset"))
                or a["mark_tick"] != (b["mark_tick"] if mark <= SHORT * echo_clock.HZ else "")
                or a["stop"] not in ("timeout", "still") and a["digest"] != b["digest"]):
            raise ValueError(f"changed prefix or stop: {k}")
        group["finish"] = group[source(a)]
    print(len(cases), "exp401 controls and motion archives matched", flush=True)
    return cases


def main(directory, out, workers, pilot):
    leg_trial.controller(directory)
    from robot import guard_report
    from robot.mat_replay import write

    seeds = grid.PILOT if pilot else grid.SEEDS
    if not pilot:
        collect(directory, guard_report.read(out.parent / "pilot" / "motions.tsv"), grid.PILOT)
    out.mkdir(parents=True, exist_ok=True)
    parts = {out / f"part-{i:04d}.tsv": seeds[i:i + client.CHUNK] for i in range(0, len(seeds), client.CHUNK)}
    missing = {path for path in parts if not path.exists()}
    jobs = ((directory, s) for path, chunk in parts.items() if path in missing for s in chunk)
    records = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        batches = pool.map(run, jobs)
        for path, chunk in parts.items():
            if path in missing:
                rows = [r for batch in islice(batches, len(chunk)) for r in batch]
                write(path.with_suffix(".tmp"), rows)
                path.with_suffix(".tmp").replace(path)
            records.extend(guard_report.read(path))
            print(len(records) // 2, "prefixes checked", flush=True)
    collect(directory, records, seeds)
    write(out / "motions.tsv", records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297 next to exp347, exp401 and exp401-pilot")
    parser.add_argument("out", type=Path, help="pilot (with --pilot) and then main beside it")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    main(args.directory, args.out, args.workers, args.pilot)
