"""Exp340. Test the frozen continuations on new furniture and on the measured Patch."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, product
from pathlib import Path

import numpy as np

from robot import apartment_trial, correction_trial, leg_trial, post_pair_trial, region_trial, turn_back_trial
from robot import wall_trial, width_pair_trial

FIRST, COUNT = 3400000, 192
LAYOUTS = ("seat", "aisle")
RULES = {a: turn_back_trial.RULES[a] for a in ("taper", "back")}
BASES = (*width_pair_trial.CONTROLS, "residual")
ARMS = (*BASES, *RULES)


def batches():
    for condition in apartment_trial.CONDITIONS:
        yield condition, "patch", apartment_trial.FIRST, 12 * apartment_trial.REPEATS
    for floor, echo, layout in product(wall_trial.FLOORS, wall_trial.ECHOES, LAYOUTS):
        yield f"{floor}-{echo}", layout, FIRST, COUNT


def draw(seed, layout):
    if layout not in LAYOUTS or not FIRST <= seed < FIRST + COUNT:
        raise ValueError((seed, layout))
    rng = np.random.default_rng([seed, 340])
    distance, yaw = rng.uniform([1., -20.], [1.5, 20.])
    side = rng.choice([-1., 1.])
    u, offset, span, width, gap = rng.uniform([.40, .14, .28, .34, .68], [.50, .33, .40, .45, .89])
    other = offset + (width if layout == "seat" else -gap)
    posts = [(u * distance + dx, side * y) for y in (offset, other) for dx in (0., span)]
    start = dict(dx=distance, dy=0., heading=yaw, walk=str(seed))
    return start, posts, rng.random(4) < .5, rng.random() < .5


def scene(seed, condition, layout):
    return width_pair_trial.scene(seed, condition, layout, sample=draw)


def run(job):
    directory, out, start, seed, condition, layout = job
    make = leg_trial.controller(directory)
    from robot import menu_trial, return_walk, slide_body

    first, seconds = None, region_trial.SECONDS
    if layout == "patch":
        _, first, _, patch = correction_trial.setup(directory, start, seed, condition, layout)
        seconds -= 1
    rows, traces = {}, {}
    for arm in ARMS:
        if arm in RULES and rows["residual"]["handoff"] is None:
            continue
        room = patch() if layout == "patch" else scene(seed, condition, layout)
        scan = post_pair_trial.policy("residual" if arm in RULES else arm, return_walk.SPEEDS)
        if arm in RULES:
            scan.second_fraction = RULES[arm]
        body = slide_body.Body(room, seconds)
        row, track = return_walk.run(make, room, start["walk"], arm, seconds, first=first, scan=scan, body=body)
        body.record(row, track)
        handoff = None
        if row["bend"]:
            handoff = next((int(d[0]) for d, r in zip(track["decision"], scan.records, strict=True)
                            if r["leg"][0] > 0), None)
        row.update(condition=condition, heading=room.initial[0], distance=np.linalg.norm(room.initial_disc),
                   masked="" if layout == "patch" else "".join(map(str, room.missed_posts[0].astype(int))),
                   handoff=handoff)
        rows[arm], traces[arm] = row, track
        if arm in RULES:
            if any(row[k] != rows["residual"][k] for k in ("goal", "bend", "handoff")):
                raise ValueError("different first waypoint")
            turn_back_trial.match(traces["residual"], track, handoff)
    if rows["still"]["touch"] or traces["still"]["belly"].any():
        raise ValueError("nonzero standing control")
    for a, b in combinations(BASES[1:], 2):
        if a == "region":
            menu_trial.match(traces[a], traces[b])
        else:
            leg_trial.match(traces[a], traces[b])
    np.savez_compressed(out / f"{condition}-{layout}-{seed}.npz",
                        **{f"{a}_{k}": v for a, trace in traces.items() for k, v in trace.items()})
    return list(rows.values())


def main(directory, out, workers):
    leg_trial.controller(directory)
    from robot.mat_replay import write

    starts = leg_trial.starts(directory)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for condition, layout, first, count in batches():
            jobs = [(directory, out, starts[i % len(starts)] if layout == "patch" else dict(walk=str(first + i)),
                     first + i, condition, layout) for i in range(count)]
            for n, batch in enumerate(pool.map(run, jobs), 1):
                rows.extend(batch)
                if n % 48 == 0 or n == count:
                    write(out / "returns.tsv", rows)
                    print(condition, layout, n, "starts,", len(rows), "walks total", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    main(args.directory, args.out, args.workers)
