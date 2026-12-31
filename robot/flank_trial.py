"""Exp383. Run frozen routes in the loop while moving only the furniture on one flank."""
import argparse
from functools import lru_cache, partial
from itertools import product
from pathlib import Path

import numpy as np

from robot import early_report, early_trial, enclosure_trial, leg_trial, mirror_trial, rank_trial
from robot import sector_blocks, transport_trial

SEEDS, PILOT = range(3830000, 3830128), range(3839000, 3839002)
MODES = ("ordinary", "both")
ROOMS = ("open", "left", "right")
STREAMS = ("native", "block")
WIDE = ("wide+84", "wide-84")
METHODS = ("rank", "point", "pool")
ARMS = (*early_trial.prior.CONTROLS, *WIDE, *METHODS)
SECONDS = early_trial.SECONDS


def keys(pilot=False):
    for seed, mode, room, stream in product(PILOT if pilot else SEEDS, MODES, ROOMS, STREAMS):
        yield f"view-mid-{mode}", f"{room}-{stream}", seed


@lru_cache(maxsize=64)
def draw(seed, layout):
    room, stream = layout.split("-")
    if room not in ROOMS or stream not in STREAMS or seed not in SEEDS and seed not in PILOT:
        raise ValueError((seed, layout))
    return gate(seed, room)


def gate(seed, room):
    rng = np.random.default_rng([seed, 360])
    distance, heading, half = rng.uniform([1.05, -20., 1.8], [1.50, 20., 3.])
    if seed % 2:
        heading += rng.choice([80., -80., 150., -150.])
    start = dict(dx=distance, dy=0., heading=heading, walk=str(seed), half=half, canvas=enclosure_trial.CANVAS)
    posts = tuple(map(tuple, rank_trial.furniture(rng, distance, "gate", None)))
    mask = rng.random(4) < .5
    mask.flags.writeable = False
    ghost = rng.random() < .5
    if room != "open":
        y = rng.uniform(.84, .98) * (1 if room == "left" else -1)
        posts += ((.24 * distance, y), (.70 * distance, y))
    return start, posts, mask[:len(posts)], ghost


def scene(key, *, directory, sample=draw):
    condition, layout, seed = key
    if condition not in {f"view-mid-{m}" for m in MODES}:
        raise ValueError(condition)
    room = rank_trial.scene(key, sample=sample)
    sector_blocks.inject(room, layout.split("-")[1], sector_blocks.sequences(directory, seed, SECONDS))
    return room


def manifest(directory, pilot, *, seeds=None):
    bank = sector_blocks.library(directory)
    if seeds is None:
        seeds = PILOT if pilot else SEEDS
    for seed in seeds:
        for i, (name, first, _) in enumerate(sector_blocks.blocks(seed, bank, SECONDS)):
            yield dict(seed=seed, block=i + 1, walk=name, first=first + 1)


@lru_cache(maxsize=1)
def policies(root):
    from robot import scenario_choices

    bank, models = scenario_choices.library(root)
    return dict(rank=models["rank"], point=models["point"], pool=lambda x: bank.lookup(x)[0]["pool"])


def run(job, *, sample=draw, methods=METHODS, models=policies):
    directory, out, key = job
    make = leg_trial.controller(directory)
    from robot import early_routes, rank_routes, return_walk

    delays, _ = transport_trial.clocks(transport_trial.ages(directory), key[2], "mid", seconds=SECONDS)
    motion = partial(early_trial.prior.motion, make, key, delays, model=None, seconds=SECONDS,
                     make_scene=partial(scene, directory=directory, sample=sample))
    rows, traces, chosen = {}, {}, dict.fromkeys(methods)
    for arm in (*early_trial.prior.CONTROLS, *WIDE, *methods):
        parent, scan = arm, None
        if arm in (*WIDE, *methods):
            if rows["spinhold"]["bend"] is None:
                break
            parent = "spinhold"
            scan = (early_routes.Fixed(return_walk.SPEEDS, arm) if arm in WIDE else
                    rank_routes.Scan(return_walk.SPEEDS, models(directory.parent)[arm]))
        row, trace = motion(parent, scan=scan)
        if arm in methods:
            chosen[arm] = scan.choice
            arm = scan.choice
            if arm not in rank_routes.MENU:
                raise ValueError("no online choice despite a departure")
        row["arm"] = arm
        if arm in rows:
            # Save repeated routes once, only after the complete closed-loop walks match.
            if row != rows[arm] or trace.keys() != traces[arm].keys():
                raise ValueError(f"changed outcome for {key} {arm}")
            for k, v in trace.items():
                np.testing.assert_array_equal(v, traces[arm][k], err_msg=f"{key} {arm} {k}")
        else:
            rows[arm], traces[arm] = row, trace
    np.savez_compressed(out / mirror_trial.filename(key),
                        **{f"{a}_{k}": v for a, track in traces.items() for k, v in track.items()})
    return [dict(r, **(chosen if a == "spinhold" else dict.fromkeys(methods))) for a, r in rows.items()]


def routes(row, *, methods=METHODS):
    return dict.fromkeys((*WIDE, *(row[m] for m in methods if row[m] != "spinhold")))


def index(out, pilot):
    return early_report.index(out, schedule=partial(keys, pilot), draw=draw, routes=routes)


def selected(group, arm, *, methods=METHODS):
    ref = group["spinhold"]
    if arm not in (*WIDE, *methods):
        return group[arm]
    if not ref["bend"]:
        return ref
    return group[ref[arm] if arm in methods else arm]


def main(directory, out, workers, pilot, audit):
    leg_trial.controller(directory)
    if audit:
        from robot import flank_audit

        flank_audit.audit(directory, out, workers, pilot)
    else:
        from robot.mat_replay import write

        out.mkdir(parents=True, exist_ok=False)
        write(out / "blocks.tsv", list(manifest(directory, pilot)))
        early_trial.main(directory, out, workers, schedule=partial(keys, pilot), execute=run)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297 alongside exp347, exp360/train and exp360/models.npz")
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    main(args.directory, args.out, args.workers, args.pilot, args.audit)
