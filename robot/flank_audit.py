"""Exp383. Rebuild the delayed sectors and check choices independently of the returns."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np

from robot import early_audit, flank_trial as trial, leg_trial, mirror_trial, sector_blocks, speed_loop_trial


def donors(directory, out, pilot, *, seeds=None):
    from robot import guard_report

    bank = sector_blocks.library(directory)
    plans = {}
    manifest = trial.manifest(directory, pilot, seeds=seeds)
    for row, ref in zip(guard_report.read(out / "blocks.tsv"), manifest, strict=True):
        if row != {k: str(v) for k, v in ref.items()}:
            raise ValueError("different block schedule")
        first = int(row["first"]) - 1
        plans.setdefault(int(row["seed"]), []).extend(bank[row["walk"]][first:first + sector_blocks.WIDTH])
    for seed, frames in plans.items():
        if len(frames) != trial.SECONDS:
            raise ValueError("incomplete sector clock")
        plans[seed] = np.array(frames)
        np.testing.assert_array_equal(plans[seed], sector_blocks.sequences(directory, seed, trial.SECONDS)["block"])
    return plans


def check(job, *, draw=trial.draw):
    directory, out, key, (group, frames) = job
    leg_trial.controller(directory)
    from robot import sector_audit

    _, layout, seed = key
    room, stream = layout.split("-")
    start, posts, mask, ghost = draw(seed, layout)
    common, gate, hidden, error = draw(seed, "open-native")
    if (common != start or posts[:2] != gate or ghost != error or not np.array_equal(hidden, mask[:2])
            or len(posts) != (2 if room == "open" else 4)):
        raise ValueError("changed gate or initial state")
    if room != "open":
        _, other, masked, _ = draw(seed, "left-native")
        np.testing.assert_array_equal(mask, masked)
        np.testing.assert_array_equal(posts[2:], np.array(other[2:]) * [1., 1. if room == "left" else -1.])
    model = trial.scene(key, directory=directory, sample=draw).physics()
    legs = np.flatnonzero(model.geom_group == 2)
    if any(model.geom(i).name != f"arena_leg{j}" for j, i in enumerate(legs)):
        raise ValueError("wrong post numbering")
    np.testing.assert_array_equal(model.geom_pos[legs, :2], posts)
    np.testing.assert_array_equal(model.geom_size[legs, :2], [[.025, .25]] * len(posts))
    return early_audit.check((directory, out, key, group), draw=draw, reference=None, crossing_test=None,
                             record_change=True, sectors=lambda x: sector_audit.expected(x, stream, {"block": frames}))


def choices(directory, out):
    from robot import post_pair_report, scenario_choices
    from robot.mat_replay import write

    histories = post_pair_report.load(out / "histories.npz")
    rows, _ = scenario_choices.choose(histories, *scenario_choices.library(directory.parent))
    keep = ("condition", "layout", "seed", "goal", "bend", *trial.METHODS)
    decisions = [{k: r[k] for k in keep} for r in rows]
    write(out / "choices.tsv", decisions)
    print(len(rows), "departures replayed from delivered observations", flush=True)


def verify_choices(out, groups):
    from robot import guard_report, region_report

    rows = guard_report.read(out / "choices.tsv")
    replay = {region_report.key(r): r for r in rows}
    if len(replay) != len(rows):
        raise ValueError("duplicate choice")
    for key, group in groups.items():
        ref = group["spinhold"]
        if ref["bend"]:
            row = replay.pop(key)
            if any(row[k] != ref[k] for k in ("goal", "bend", *trial.METHODS)):
                raise ValueError(f"different online choice: {key}")
        elif any(ref[m] for m in trial.METHODS):
            raise ValueError("changed route without a departure")
    if replay:
        raise ValueError("unexpected replayed choice")


def compare(job):
    directory, out, condition, seed, batch = job
    leg_trial.controller(directory)
    from robot import decoy_audit, sector_audit

    tracks, sectors, placements = {}, [], []
    for name, group in batch.items():
        with np.load(out / mirror_trial.filename((condition, name, seed))) as z:
            tracks[name] = {a: dict(speed_loop_trial.trace(z, a), detection=z[f"{a}_detection"]) for a in group}
    for arm in trial.ARMS:
        rows = {name: trial.selected(g, arm) for name, g in batch.items()}
        selected = {name: tracks[name][row["arm"]] for name, row in rows.items()}
        case = dict(condition=condition, seed=seed, arm=arm)
        for room in trial.ROOMS:
            a, b = (f"{room}-{s}" for s in trial.STREAMS)
            change = sector_audit.prefix(selected[a], selected[b], rows[a], rows[b])
            sectors.append(dict(**case, room=room, **change))
        for stream in trial.STREAMS:
            for a, b in combinations(trial.ROOMS, 2):
                event = decoy_audit.twins(selected[f"{a}-{stream}"], selected[f"{b}-{stream}"])
                placements.append(dict(**case, stream=stream, base=a, room=b, **event))
    return sectors, placements


def audit(directory, out, workers, pilot):
    from robot.mat_replay import write

    groups = trial.index(out, pilot)
    plans = donors(directory, out, pilot)
    cases = {key: (g, plans[key[2]]) for key, g in groups.items()}
    early_audit.audit(directory, out, cases, workers, verify=check)
    choices(directory, out)
    verify_choices(out, groups)
    paired = {}
    for (condition, layout, seed), g in groups.items():
        paired.setdefault((condition, seed), {})[layout] = g
    jobs = ((directory, out, c, s, batch) for (c, s), batch in paired.items())
    with ProcessPoolExecutor(max_workers=workers) as pool:
        sectors, placements = zip(*pool.map(compare, jobs), strict=True)
    write(out / "sectors.tsv", [r for batch in sectors for r in batch])
    write(out / "placements.tsv", [r for batch in placements for r in batch])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path, help="only the delivered histories are needed here")
    args = parser.parse_args()
    leg_trial.controller(args.directory)
    choices(args.directory, args.out)
