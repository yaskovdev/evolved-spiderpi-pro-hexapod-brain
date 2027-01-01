"""Exp401. One late echo to the planner, never to the local stop, crossed with extra camera reports."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from robot import leg_trial, mirror_trial, placement_trial as grid, sector_blocks, transport_trial, watch_trial

WATCHES = ("pilot", "patch")
CELLS = tuple(product(("last", "old"), ("native", "block")))
CHUNK = 16


def blocks(bank, walk, seed, seconds=watch_trial.SECONDS + 1):
    others = {k: v for k, v in bank.items() if k[1:] != walk[1:]}
    if set(bank) - others.keys() != {"a" + walk[1:], "b" + walk[1:]}:
        raise ValueError("missing donor exclusion")
    samples, sources = [], []
    for name, start, _ in sector_blocks.blocks(seed, others, seconds):
        samples.extend(others[name][start:start + sector_blocks.WIDTH])
        sources.append(dict(seed=seed, reference=walk, block=len(sources), walk=name, first=start + 1))
    tape = np.array(samples)
    if tape.shape != (seconds, 7):
        raise ValueError("incomplete sector stream")
    return tape, sources


def simulate(directory, folder, seed, cell, tape, watches=WATCHES, *, arms=grid.ARMS, scans=None,
             limit=watch_trial.SECONDS + 1, search_limit=None):
    clock, stream = cell

    def scene(*args):
        room = grid.scene(*args)
        room.old_echo = clock == "old"
        if stream == "block":
            sector_blocks.inject(room, "block", {"block": tape})
        return room

    folder.mkdir(exist_ok=True)
    return watch_trial.run((directory, folder, seed), cells=[("current", w) for w in watches],
                           room_type=scene, sample=grid.inputs, arms=arms, scans=scans,
                           limit=limit, search_limit=search_limit)


def prefix(a, b, left, right):
    from robot import echo_clock, region_report

    n = min(len(a["decision"]), len(b["decision"]))
    first = None
    if n:
        polls = np.arange(1, n + 1) * (echo_clock.HZ // echo_clock.EVERY)
        one = a["signal"][polls - int(left[0] == "old"), 3]
        two = b["signal"][polls - int(right[0] == "old"), 3]
        sector = (a["decision"][:n, 4:11] != b["decision"][:n, 4:11]).any(axis=1)
        changed = np.flatnonzero(sector | (one != two))
        if changed.size:
            first = int(changed[0])
    tick = (first + 1) * echo_clock.HZ if first is not None else None
    limits = dict(action=tick, yaw=tick, q=tick + 1 if tick else None, decision=first, queue=first,
                  signal=tick // echo_clock.EVERY + 1 if tick else None,
                  detection=first + 1 if tick else None, error=first + 1 if tick else None,
                  touch=tick * region_report.STEPS if tick else None,
                  belly=tick * region_report.STEPS if tick else None)
    for field, end in limits.items():
        np.testing.assert_array_equal(a[field][:end], b[field][:end], err_msg=field)
    if tick:
        np.testing.assert_array_equal(a["decision"][first, :4], b["decision"][first, :4])
    return tick


def audit(folder, seed, cell, rows, inputs, ages, tape, *, check_route=None, limit=watch_trial.SECONDS + 1):
    from robot import watch_audit, window_audit

    start, disc, scale, _, _ = inputs
    clock, stream = cell
    checks, tracks = [], {}
    for w in WATCHES:
        key = grid.CONDITION, w, seed
        traces, records = watch_audit.replay(folder, key, "current", rows[w], inputs, ages, None,
                                             room_type=grid.scene, tape=tape if stream == "block" else None,
                                             old_echo=clock == "old", check_route=check_route, limit=limit)
        digest = sha256((folder / mirror_trial.filename(key)).read_bytes()).hexdigest()
        tracks[w] = traces
        for r in records:
            if r["walk"] != start["walk"]:
                raise ValueError("changed disc")
            arm = r["arm"]
            checks.append(dict(**r, cell=grid.cell(seed), history_sha256=digest if arm == "still" else ""))
    for arm, full in tracks["patch"].items():
        n = len(full["action"])
        stop = rows["patch"][arm]["stop"]
        crossed, _ = watch_audit.boundary(full["q"][:n + 1], stop, disc, scale, full["initial"], "pilot", n + 1)
        window_audit.compare(full, tracks["pilot"][arm], stop, rows["pilot"][arm]["stop"], crossed, 0)
    return checks, tracks


def run(job):
    directory, seed = job
    leg_trial.controller(directory)
    from robot import placement_audit

    inputs = grid.inputs(directory, seed)
    pose = placement_audit.start_pose(seed, inputs)
    ages, _ = transport_trial.clocks(transport_trial.ages(directory), seed, "mid", seconds=watch_trial.SECONDS + 1)
    tape, donors = blocks(sector_blocks.library(directory), pose["walk"], seed)
    tracks = {}
    results = dict(returns=[], audit=[], donors=donors, prefixes=[])
    with TemporaryDirectory() as tmp:
        for cell in CELLS:
            name = "-".join(cell)
            folder = Path(tmp) / name
            motion = simulate(directory, folder, seed, cell, tape)
            rows = {w: {} for w in WATCHES}
            for r in motion:
                rows[r["layout"]][r["arm"]] = {k: "" if v is None else str(v) for k, v in r.items()}
            checked, tracks[cell] = audit(folder, seed, cell, rows, inputs, ages, tape)
            for field, data in (("returns", motion), ("audit", checked)):
                results[field].extend(dict(setting=name, **r) for r in data)
    for left, right in combinations(CELLS, 2):
        for w, arm in product(WATCHES, grid.ARMS):
            tick = prefix(tracks[left][w][arm], tracks[right][w][arm], left, right)
            results["prefixes"].append(dict(seed=seed, watch=w, arm=arm, left="-".join(left), right="-".join(right),
                                            first_tick=tick))
    return results


def verify(directory, out, pilot):
    from robot import guard_report

    prior = directory.parent / ("exp391-pilot" if pilot else "exp391")
    for table in ("returns", "audit"):
        old = [r for r in guard_report.read(prior / f"{table}.tsv") if r["layout"] in WATCHES]
        new = [r for r in guard_report.read(out / f"{table}.tsv") if r.pop("setting") == "last-native"]
        for ref, row in zip(old, new, strict=True):
            if table == "audit":
                del ref["part"]
            if row != ref:
                raise ValueError(f"changed exp391 record: {row['seed']} {row['layout']} {row['arm']} {table}")
        if len(old) != len(WATCHES) * len(grid.ARMS) * len(grid.PILOT if pilot else grid.SEEDS):
            raise ValueError("missing reference starts")
    print("Matched", len(old), "original walks including motion digests", flush=True)


def main(directory, out, workers, pilot):
    leg_trial.controller(directory)
    from robot import guard_report
    from robot.mat_replay import write

    seeds = grid.PILOT if pilot else grid.SEEDS
    out.mkdir(parents=True, exist_ok=True)
    folders = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i in range(0, len(seeds), CHUNK):
            part = out / f"part-{i:04d}"
            folders.append(part)
            if part.exists():
                continue
            batch = list(pool.map(run, [(directory, s) for s in seeds[i:i + CHUNK]]))
            with TemporaryDirectory(dir=out) as tmp:
                folder = Path(tmp) / "tables"
                folder.mkdir()
                for table in batch[0]:
                    write(folder / f"{table}.tsv", [r for group in batch for r in group[table]])
                folder.rename(part)
            print(i + len(batch), "starts checked", flush=True)
    for name in ("returns", "audit", "donors", "prefixes"):
        table = f"{name}.tsv"
        write(out / table, [r for part in folders for r in guard_report.read(part / table)])
    verify(directory, out, pilot)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297 next to exp347 and exp391")
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    main(args.directory, args.out, args.workers, args.pilot)
