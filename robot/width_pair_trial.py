"""Exp336. Execute both widths from the same observation. Hold out every three-post layout."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, product
from pathlib import Path

import numpy as np

from robot import apartment_trial, leg_trial, post_pair_trial, region_trial, wall_trial

TRAIN, TEST = 3360000, 3364000
NTRAIN, NTEST = 3072, 192
LAYOUTS = ("rail", "gate")
CONTROLS = ("still", "stock", "slow", "region")


def batches(train):
    if train:
        yield "drag-ordinary", "train", TRAIN, NTRAIN
        return
    for floor, echo, layout in product(wall_trial.FLOORS, wall_trial.ECHOES, LAYOUTS):
        yield f"{floor}-{echo}", layout, TEST, NTEST
    yield "ordinary", "patch", apartment_trial.FIRST, 12 * apartment_trial.REPEATS


def draw(seed, layout):
    rng = np.random.default_rng([seed, 336])
    d, yaw = rng.uniform([.85, -20.], [1.45, 20.])
    side = rng.choice([-1., 1.])
    if layout == "train" and TRAIN <= seed < TRAIN + NTRAIN:
        u, a, v = rng.uniform([.42, .13, .44], [.60, .33, .77])
        b = rng.uniform(.40, .57) if rng.random() < .5 else -rng.uniform(.28, .59)
        posts = [(u * d, side * a), (v * d, side * b)]
    elif layout in LAYOUTS and TEST <= seed < TEST + NTEST:
        x, y = .48 * d, side * rng.uniform(.14, .31)
        b = side * rng.uniform(.36, .55)
        posts = [(x, y), (x + .26, y), (x + .08, b if layout == "rail" else -b)]
    else:
        raise ValueError((layout, seed))
    mask = rng.random(len(posts)) < .5
    start = dict(dx=d, dy=0., heading=yaw, walk=str(seed))
    return start, posts, mask, rng.random() < .5


def scene(seed, condition, layout, *, sample=draw):
    from robot import return_body, slide_trial

    floor, echo = condition.split("-")
    start, posts, mask, ghost = sample(seed, layout)
    room = return_body.Room(start, seed, layout, echo, posts=posts)
    room.ghost[:] = ghost
    room.hidden[:] = mask.all()
    room.missed_posts = mask[None]
    if floor != "drag":
        slide_trial.configure(room, floor)
    return room


def eligible(bend):
    return abs(float(bend or 0.)) >= .24


def alternative(layout, bend):
    if layout == "train":
        return "simple" if eligible(bend) else None
    if bend is not None and bend != "" and (eligible(bend) or not float(bend)):
        return "residual"
    return None


def run(job):
    directory, out, start, seed, condition, layout = job
    make = leg_trial.controller(directory)
    from robot import apartment, menu_trial, paired_report, return_walk, slide_body

    first, seconds = None, region_trial.SECONDS
    if layout == "patch":
        folder = directory / start["walk"]
        first = apartment.first_view(folder)
        _, disc, scale = paired_report.track(folder)
        seconds -= 1

    rows, tracks = {}, {}

    def execute(arm):
        if layout == "patch":
            room = apartment.Apartment(start, disc, scale, seed, layout, condition)
        else:
            room = scene(seed, condition, layout)
        scan = post_pair_trial.policy(arm, return_walk.SPEEDS)
        body = slide_body.Body(room, seconds)
        row, track = return_walk.run(make, room, start["walk"], arm, seconds, scan=scan, first=first, body=body)
        body.record(row, track)
        row.update(condition=condition, heading=room.initial[0], distance=np.linalg.norm(room.initial_disc),
                   masked="" if layout == "patch" else "".join(map(str, room.missed_posts[0].astype(int))))
        rows[arm], tracks[arm] = row, track

    for arm in ("still", "region") if layout == "train" else CONTROLS:
        execute(arm)
    if rows["still"]["touch"] or rows["still"]["loaded"]:
        raise ValueError("nonzero standing outcome")
    ref = rows["region"]
    other = alternative(layout, ref["bend"])
    if other:
        execute(other)
        alt = rows[other]
        if alt["goal"] != ref["goal"] or (ref["bend"] and alt["bend"] != ref["bend"] / 2):
            raise ValueError("changed endpoint or wrong bend")
        if alt["bend"] == ref["bend"]:
            for k, v in tracks[other].items():
                np.testing.assert_array_equal(v, tracks["region"][k], err_msg=k)
    for a, b in combinations(tuple(tracks)[1:], 2):
        if a == "region":
            menu_trial.match(tracks[a], tracks[b])
        else:
            leg_trial.match(tracks[a], tracks[b])
    np.savez_compressed(out / f"{condition}-{layout}-{seed}.npz",
                        **{f"{a}_{k}": v for a, trace in tracks.items() for k, v in trace.items()})
    return list(rows.values())


def main(directory, out, workers, train):
    leg_trial.controller(directory)
    from robot.mat_replay import write

    starts = leg_trial.starts(directory)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for condition, layout, first, count in batches(train):
            jobs = [(directory, out, starts[i % len(starts)] if layout == "patch" else dict(walk=str(first + i)),
                     first + i, condition, layout) for i in range(count)]
            for n, group in enumerate(pool.map(run, jobs), 1):
                rows.extend(group)
                if n % 192 == 0 or n == count:
                    write(out / "returns.tsv", rows)
                    print(condition, layout, n, "starts,", len(rows), "walks total", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--train", action="store_true")
    args = parser.parse_args()
    main(args.directory, args.out, args.workers, args.train)
