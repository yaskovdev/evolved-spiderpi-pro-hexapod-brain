"""Exp341. Cross the first search for a mark with the second bend around the furniture."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from robot import apartment_trial, correction_trial, four_post_trial, leg_trial, post_pair_trial
from robot import region_trial, search_trial, wall_trial, width_pair_trial

FIRST, COUNT = 3410000, 96
FACING = ("ahead", "away")
LAYOUTS = ("bench", "gap")
SEARCH = dict(seek="search", joint="search", wait="wait", spinhold="spin")
TURNS = {"taper": "residual", "joint": "seek"}
ARMS = (*four_post_trial.BASES, "taper", *SEARCH)


def batches():
    from robot.view_persistence import MODELS

    for camera in MODELS:
        yield f"{camera}-ordinary", "patch", apartment_trial.FIRST, 12 * apartment_trial.REPEATS
    for floor, echo, facing, layout, camera in product(wall_trial.FLOORS, wall_trial.ECHOES, FACING, LAYOUTS, MODELS):
        yield f"{camera}-{floor}-{echo}", f"{facing}-{layout}", FIRST, COUNT


def draw(seed, layout):
    facing, furniture = layout.split("-")
    if facing not in FACING or furniture not in LAYOUTS or not FIRST <= seed < FIRST + COUNT:
        raise ValueError((seed, layout))
    rng = np.random.default_rng([seed, 341])
    distance, yaw = rng.uniform([1.05, -20.], [1.50, 20.])
    if facing == "away":
        yaw += (80, -80, 150, -150)[seed % 4]
    side = rng.choice([-1., 1.])
    u, offset, span, width, gap, shift = rng.uniform([.42, .14, .26, .34, .68, -.06], [.49, .33, .36, .45, .89, .06])
    other = offset + (width if furniture == "bench" else -gap)
    posts = [(u * distance + x + dx, side * y) for x, y in ((0., offset), (shift, other)) for dx in (0., span)]
    start = dict(dx=distance, dy=0., heading=yaw, walk=str(seed))
    return start, posts, rng.random(4) < .5, rng.random() < .5


def scene(seed, condition, layout):
    return width_pair_trial.scene(seed, condition.split("-", 1)[1], layout, sample=draw)


def policy(arm, speeds):
    from robot import route_menu, target_search

    if arm in SEARCH:
        class Approach(target_search.BeforeMark, route_menu.Scan):
            pass

        scan = Approach(SEARCH[arm], "residual", speeds, hold=arm == "spinhold")
    else:
        scan = post_pair_trial.policy("residual" if arm == "taper" else arm, speeds)
    if arm in ("taper", "joint", "wait", "spinhold"):
        scan.second_fraction = four_post_trial.RULES["taper"]
    return scan


def run(job, *, measurement=None, make_scene=scene, transports=None, body_type=None):
    directory, out, start, seed, condition, layout = job
    make = leg_trial.controller(directory)
    from robot import return_walk, slide_body, view_persistence

    camera = condition.split("-", 1)[0]
    first, seconds = None, region_trial.SECONDS
    if layout == "patch":
        _, first, _, patch = correction_trial.setup(directory, start, seed, "ordinary", layout)
        seconds -= 1
    rows, traces = {}, {}
    transports = transports or {}
    for arm in (*ARMS, *transports):
        parent, transport = transports.get(arm, (arm, None))
        room = patch() if layout == "patch" else make_scene(seed, condition, layout)
        room.mat_camera = view_persistence.Detector(seed, camera)
        if measurement is not None:
            room.mat_report = measurement(room, first)
        scan = policy(parent, return_walk.SPEEDS)
        body = (body_type or slide_body.Body)(room, seconds)
        row, track = return_walk.run(make, room, start["walk"], parent, seconds, first=first, scan=scan, body=body,
                                     transport=transport)
        row["arm"] = arm
        if transport is not None:
            track["original"] = np.asarray(transport.log).reshape(-1, 4)
        body.record(row, track)
        trigger = scan.trigger if parent in SEARCH else None
        handoff = None
        if row["bend"]:
            handoff = next((int(d[0]) for d, r in zip(track["decision"], scan.records, strict=True)
                            if r["leg"][0] > 0), None)
        row.update(condition=condition, heading=room.initial[0], distance=np.linalg.norm(room.initial_disc),
                   masked="" if layout == "patch" else "".join(map(str, room.missed_posts[0].astype(int))),
                   handoff=handoff, **search_trial.events(track, trigger))
        track["detection"] = np.asarray(room.mat_camera.log).reshape(-1, 9)
        if measurement is not None:
            track["error"] = np.asarray(room.mat_report.log).reshape(-1, 2)
        if parent in SEARCH:
            track["views"] = np.asarray(scan.views).reshape(-1, 10)
            if row["moved_before"]:
                raise ValueError("translation before confirmation")
        rows[arm], traces[arm] = row, track
    if rows["still"]["touch"] or traces["still"]["belly"].any():
        raise ValueError("nonzero standing control")
    if len({rows[arm]["trigger_tick"] for arm in SEARCH}) != 1:
        raise ValueError("different search triggers")
    for arm, base in TURNS.items():
        if any(rows[arm][k] != rows[base][k] for k in ("mark_tick", "goal", "bend", "handoff")):
            raise ValueError("different first segment")
        tick = leg_trial.match(traces[base], traces[arm])
        if tick < max(len(traces[a]["action"]) for a in (arm, base)):
            if rows[base]["handoff"] is None or tick < rows[base]["handoff"]:
                raise ValueError("early turn")
    np.savez_compressed(out / f"{condition}-{layout}-{seed}.npz",
                        **{f"{a}_{k}": v for a, trace in traces.items() for k, v in trace.items()})
    return list(rows.values())


def main(directory, out, workers, *, schedule=batches, execute=run):
    leg_trial.controller(directory)
    from robot.mat_replay import write

    starts = leg_trial.starts(directory)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for condition, layout, first, count in schedule():
            jobs = [(directory, out, starts[i % len(starts)] if layout == "patch" else dict(walk=str(first + i)),
                     first + i, condition, layout) for i in range(count)]
            for batch in pool.map(execute, jobs):
                rows.extend(batch)
            write(out / "returns.tsv", rows)
            print(condition, layout, len(rows), "walks total", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    main(args.directory, args.out, args.workers)
