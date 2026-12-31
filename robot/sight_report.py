"""Exp394. Replay exp391 Pilot observations, never adding a view to a controller."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from robot import leg_trial, mirror_trial, placement_audit, placement_trial as trial, sight_opportunities as sight
from robot import transport_trial


def replay(directory, source, seed, rows, audit):
    from robot import leg_report

    key = trial.CONDITION, "pilot", seed
    path = source / mirror_trial.filename(key)
    digest = sha256(path.read_bytes()).hexdigest()
    if digest != audit[*key, "still"]["history_sha256"]:
        raise ValueError(f"changed exp391 history {seed}")
    inputs = trial.inputs(directory, seed)
    pose = placement_audit.start_pose(seed, inputs)
    room = trial.scene(*inputs[:3], seed, "pilot", "ordinary")
    ages, _ = transport_trial.clocks(transport_trial.ages(directory), seed, "mid",
                                     seconds=trial.watch_trial.SECONDS + 1)
    contacts = []
    leg_report.audit(list(rows.values()), source, contacts=contacts)
    with np.load(path) as z:
        for load in contacts:
            arm = load["arm"]
            row, old = rows[arm], audit[*key, arm]
            track = {k: z[f"{arm}_{k}"] for k in ("q", "initial", "detection", "decision", "error")}
            np.testing.assert_array_equal(track["initial"], room.initial_disc)
            if (any(row[k] != old[k] for k in ("walk", "stop", "touch", "hit", "clean", "pending"))
                    or pose["walk"] != row["walk"] or pose["cell"] != int(old["cell"])
                    or len(track["decision"]) != int(old["decisions"])
                    or any(str(v) != old[k] for k, v in load.items())):
                raise ValueError(f"disagreement with exp391 audit {seed} {arm}")
            loaded = bool(load["walking_ms"] + load["lowering_ms"])
            if arm == "still" and (loaded or int(row["touch"]) or len(track["decision"])):
                raise ValueError("standing is not an empty baseline")
            stats, slots = sight.prefix(row, room, track, ages)
            start = dict(seed=seed, cell=pose["cell"], walk=row["walk"], arm=arm)
            record = dict(**start, stop=row["stop"], **stats,
                          **{k: int(row[k]) for k in ("confirmed", "touch", "hit", "clean")},
                          any_load=int(loaded), history_sha256=digest if arm == "still" else "")
            yield record, [dict(**start, **s) for s in slots]


def summary(records):
    for arm in trial.ARMS:
        for walk in ("all", *trial.DISCS):
            rows = [r for r in records if r["arm"] == arm and walk in ("all", r["walk"])]
            for group in ("all", "unconfirmed-timeout"):
                if group != "all":
                    rows = [r for r in rows if not r["confirmed"] and r["stop"] == "timeout"]
                if not rows:
                    continue
                counts = ("checked", "seconds", "confirmed", "touch", "hit", "clean", "any_load", *sight.STAGES,
                          "aim_pair", "copied_misses", *(k + "_pair" for k in sight.STAGES))
                reasons = (*sight.STAGES, "association")
                yield dict(arm=arm, walk=walk, group=group, n=len(rows),
                           **{k: sum(r[k] for r in rows) for k in counts},
                           **{"no_" + k: sum(r["reason"] == k for r in rows) for k in reasons},
                           **{f"usable_{i}": sum(r["usable"] == i for r in rows) for i in (0, 1)})


def main(directory, source, out, pilot):
    leg_trial.controller(directory)
    from robot import speed_loop_report
    from robot.mat_replay import write

    batches = placement_audit.groups(source, pilot)
    audit = speed_loop_report.indexed(source / "audit.tsv")
    records, seconds = [], []
    for seed, batch in batches.items():
        for record, slots in replay(directory, source, seed, batch["pilot"], audit):
            records.append(record)
            seconds.extend(slots)
    totals = list(summary(records))
    for r in totals:
        if r["arm"] == "spinhold" and r["group"] != "all":
            if not pilot and r["walk"] == "all" and r["n"] != 129:
                raise ValueError("not the registered subset")
            print(r)
    out.mkdir(parents=True, exist_ok=True)
    write(out / "motions.tsv", records)
    write(out / "slots.tsv", seconds)
    write(out / "summary.tsv", totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297 alongside exp347")
    parser.add_argument("source", type=Path, help="audited exp391")
    parser.add_argument("out", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    main(args.directory, args.source, args.out, args.pilot)
