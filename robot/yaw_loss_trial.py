"""Exp437 and exp440. Matched search schedules with a delayed one-poll client."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from hashlib import sha256
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from robot import blank_turn_trial, client_trial as client, leg_trial, mirror_trial, placement_trial as grid
from robot import sector_blocks, transport_trial, watch_trial


@dataclass(frozen=True)
class Study:
    number: int
    seconds: int

    @property
    def seeds(self):
        start = self.number * 10000
        return range(start, start + 2 * len(grid.CELLS))

    @property
    def pilot(self):
        first = self.seeds.start + 9000
        return first, first + 1

    @property
    def arms(self):
        from robot import yaw_loss

        delayed = yaw_loss.DELAYED if self.number == 440 else ()
        return (*grid.ARMS, *yaw_loss.EXTRA, *delayed)


STUDIES = {437: Study(437, 40), 440: Study(440, 56)}


def study(seed):
    return STUDIES[seed // 10000]


def cell(seed):
    spec = study(seed)
    if seed in spec.pilot:
        return spec.pilot.index(seed) * (len(grid.CELLS) - 1)
    return spec.seeds.index(seed) // 2


def inputs(directory, seed):
    return grid.inputs(directory, seed, index=cell(seed))


def walk(directory, folder, seed, mode, arm, start, ages, tape):
    from robot import echo_clock, return_walk, watch_audit, window_audit, yaw_loss, yaw_loss_audit

    cameras = {}

    def scene(*args):
        room = grid.scene(*args)
        room.old_echo = True
        sector_blocks.inject(room, "block", {"block": tape})
        room.capture = cameras[room.layout] = yaw_loss.Camera(room, mode)
        return room

    spec = study(seed)
    extra = arm not in grid.ARMS
    parent = "spinhold" if extra else arm
    scans = {(w, parent): yaw_loss.Scan(arm, return_walk.SPEEDS) if extra else None for w in client.WATCHES}
    batch = watch_trial.run((directory, folder, seed), cells=[("current", w) for w in client.WATCHES],
                            room_type=scene, sample=inputs, arms=[parent], scans=scans, limit=spec.seconds)
    result, tracks = {}, {}
    for r in batch:
        w = r["layout"]
        row = blank_turn_trial.strings(r)
        log = np.asarray(cameras[w].log).reshape(-1, 7)
        check = partial(yaw_loss_audit.motion, log=log, mode=mode, arm=arm, ages=ages)
        key = grid.CONDITION, w, seed
        traces, (record,) = watch_audit.replay(folder, key, "current", {parent: row}, start, ages, None,
                                               tape=tape, old_echo=True, limit=spec.seconds, check_motion=check)
        tr = tracks[w] = traces[parent]
        tr["exposure"] = log
        lost = log[:, 3].astype(bool) & log[:, 4].astype(bool)
        limit = spec.seconds * echo_clock.HZ
        before = tr["decision"][:, 0] <= int(row["mark_tick"] or limit)
        if int(r["seen"]) + lost.sum() != log[:, 4].sum():
            raise ValueError("inconsistent count of suppressed reports")
        row.update(blank_turn_trial.strings(record))
        archive = sha256((folder / mirror_trial.filename(key)).read_bytes()).hexdigest()
        result[w] = dict(row, arm=arm, mode=mode, cell=cell(seed), history_sha256=archive,
                         digest=blank_turn_trial.digest(tr), usable=int(log[:, 4].sum()), lost=int(lost.sum()),
                         lost_before=int(lost[before].sum()), first_lost=int(tr["decision"][lost][0, 0]) if lost.any()
                         else "", turns=0, holds=0)
        if spec.number == 440:
            onset = yaw_loss_audit.switch(tr, arm) if extra else None
            if arm in yaw_loss.DELAYED and scans[w, parent].switch != onset:
                raise ValueError("online and reconstructed switches differ")
            result[w]["switch_tick"] = int(tr["queue"][onset, 0]) if onset is not None else ""
        if row["trigger_tick"]:
            ticks = tr["queue"][:, 0]
            active = (ticks >= int(row["trigger_tick"])) & (ticks < int(row["mark_tick"] or limit + 1))
            moving = tr["queue"][active, 2] != 0.
            result[w].update(turns=int(moving.sum()), holds=int((~moving).sum()))
    _, disc, scale, _, _ = start
    full = tracks["patch"]
    n, stop = len(full["action"]), result["patch"]["stop"]
    crossed, _ = watch_audit.boundary(full["q"][:n + 1], stop, disc, scale, full["initial"], "pilot", n + 1)
    window_audit.compare(full, tracks["pilot"], stop, result["pilot"]["stop"], crossed, 0)
    return result, tracks


def setup(directory, seed):
    from robot import placement_audit

    start = inputs(directory, seed)
    pose = placement_audit.start_pose(seed, start, index=cell(seed))
    seconds = study(seed).seconds
    ages, _ = transport_trial.clocks(transport_trial.ages(directory), seed, "mid", seconds=seconds)
    tape, _ = client.blocks(sector_blocks.library(directory), pose["walk"], seed, seconds)
    return start, ages, tape


def run(job):
    directory, seed = job
    leg_trial.controller(directory)
    from robot import passage_audit, staged_audit, yaw_loss, yaw_loss_audit

    args = setup(directory, seed)
    records, base = [], {}
    with TemporaryDirectory() as tmp:
        for mode in yaw_loss.MODES:
            for arm in study(seed).arms:
                rows, tracks = walk(directory, Path(tmp), seed, mode, arm, *args)
                if mode == "base":
                    base[arm] = tracks
                if arm == "spinhold":
                    spin = tracks
                for w, r in rows.items():
                    change = passage_audit.prefix(base[arm][w], tracks[w])
                    if change["source"] not in ("", "disc") or (change["first_read"] or "") != r["first_lost"]:
                        raise ValueError("did not branch on the first suppressed report")
                    end = change["first_action"]
                    count = None if end is None else np.count_nonzero(tracks[w]["decision"][:, 0] <= end)
                    previous = base[arm][w]["exposure"]
                    np.testing.assert_array_equal(previous[:count, 4:], tracks[w]["exposure"][:count, 4:])
                    first = request = None
                    if arm not in grid.ARMS:
                        first = staged_audit.divergence(spin[w], tracks[w])
                        if "switch_tick" in r:
                            request = yaw_loss_audit.changed_request(spin[w], tracks[w], r["switch_tick"] or None,
                                                                     first)
                    if "switch_tick" in r:
                        r["vs_request"] = request
                    records.append(dict(r, first_changed=end, vs_spin=first))
    return records


def main(directory, out, seeds, workers):
    leg_trial.controller(directory)
    from robot import guard_report, yaw_loss
    from robot.mat_replay import write

    out.mkdir(exist_ok=True, parents=True)
    paths = {out / f"part-{s}.tsv": s for s in seeds}
    missing = {p: s for p, s in paths.items() if not p.exists()}
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = pool.map(run, ((directory, seed) for seed in missing.values()))
        for i, (path, seed) in enumerate(paths.items(), 1):
            if path in missing:
                write(path.with_suffix(".tmp"), next(jobs))
                path.with_suffix(".tmp").replace(path)
            batch = guard_report.read(path)
            expected = product(yaw_loss.MODES, study(seed).arms, client.WATCHES)
            for (mode, arm, w), r in zip(expected, batch, strict=True):
                if (int(r["seed"]), r["mode"], r["arm"], r["layout"]) != (seed, mode, arm, w):
                    raise ValueError("changed or duplicated run")
            rows.extend(batch)
            if i % 4 == 0 or i == len(seeds):
                print(i, "of", len(seeds), "starts,", len(rows), "motions checked", flush=True)
    write(out / "motions.tsv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--count", type=int, default=2 * len(grid.CELLS))
    parser.add_argument("--experiment", type=int, choices=STUDIES, default=437)
    args = parser.parse_args()
    spec = STUDIES[args.experiment]
    if args.first < 0 or args.count < 1 or args.first + args.count > len(spec.seeds):
        parser.error("invalid shard")
    main(args.directory, args.out, spec.pilot if args.pilot else spec.seeds[args.first:args.first + args.count],
         args.workers)
