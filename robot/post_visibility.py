"""Exp411. Measure occlusion on the actual pre-confirmation views, without changing a walk."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
import math
from pathlib import Path

import numpy as np

from robot import flank_trial as gate, frozen_sweep_trial, leg_trial, midpost_trial, shared_trial, transport_trial

ROOMS = dict(gate=gate.draw, centre=midpost_trial.draw)
LIMITS = dict(quarter=.25, half=.5, threequarters=.75)


@lru_cache(maxsize=None)
def cells(n):
    from spider.landing import DISC

    axis = ((np.arange(n) + .5) * 2 / n - 1.) * DISC
    xy = np.stack(np.meshgrid(axis, axis), -1)
    return xy[np.square(xy).sum(axis=-1) <= DISC**2]


def clear(vectors, posts):
    """Segments in the horizontal plane. The posts extend above the level camera."""
    x, y = vectors.T
    length2 = x*x + y*y
    visible = np.ones(len(x), bool)
    for a, b in posts:
        t = np.clip((a*x + b*y) / length2, 0., 1.)
        visible &= (a - t*x)**2 + (b - t*y)**2 >= .025**2
    return visible


def fraction(vector, forward, posts, resolution):
    from robot.floor_replay import live_brain
    from robot.mat_echo import TOP

    vectors = vector + cells(resolution)
    pitch = math.radians(live_brain.CAMERA_PITCH)
    depth = math.cos(pitch) * (vectors @ forward) + (live_brain.CAMERA_HEIGHT - TOP) * math.sin(pitch)
    # Under perspective a floor cell covers an image area proportional to 1 / optical depth cubed.
    area = depth**-3
    return float(area[clear(vectors, posts)].sum() / area.sum())


def paired(mask):
    from spider.mat_slam import EXPIRE

    return int(np.any(np.diff(np.flatnonzero(mask)) <= EXPIRE))


def exposures(trace, delays, posts, mark):
    from robot import settle_trial
    from spider import forage2d

    for i, (d, reading) in enumerate(zip(trace["decision"], trace["detection"], strict=True)):
        tick = int(d[0])
        if mark and tick > mark:
            break
        exposure = tick - delays[i]
        q = trace["q"][exposure]
        yaw = math.radians(settle_trial.heading(q))
        forward = np.array([math.cos(yaw), math.sin(yaw)])
        lens = q[:2] + forage2d.CAMERA_X * forward
        obstacles = np.asarray(posts) - lens
        delta = trace["initial"] + q[25:27] - lens
        angle = math.remainder(math.atan2(delta[1], delta[0]) - yaw, math.tau)
        depth = math.hypot(*delta)
        aperture = forage2d.in_mat_sight(angle, depth)
        ray = aperture and clear(delta[None], obstacles)[0]
        if (int(ray) != reading[0] or abs(angle - reading[1]) > 1e-12 or abs(depth - reading[2]) > 1e-12):
            raise ValueError(f"centre projection mismatch at tick {tick}")
        area = fine = None
        if aperture:
            area, fine = (fraction(delta, forward, obstacles, n) for n in (32, 64))
        yield dict(second=i + 1, exposure=exposure, x=lens[0], y=lens[1], yaw=yaw, dx=delta[0], dy=delta[1],
                   aperture=int(aperture), ray=int(ray), area=area, fine=fine, raw=int(reading[-1]), usable=int(d[1]))


def count(frames):
    masks = {k: np.array([r[k] for r in frames], bool) for k in ("aperture", "ray", "raw", "usable")}
    for rule, threshold in (*LIMITS.items(), ("fine", .5)):
        field = "fine" if rule == "fine" else "area"
        masks[rule] = np.array([(r[field] or 0.) >= threshold for r in frames])
    results = {}
    for name, mask in masks.items():
        results[name] = int(mask.sum())
        results[name + "_pair"] = paired(mask)
        if name in LIMITS:
            results[name + "_extra"] = int((mask & ~masks["ray"]).sum())
            results[name + "_lost"] = int((~mask & masks["ray"]).sum())
    return results


def summarize(starts):
    groups = defaultdict(list)
    for row in starts:
        groups[row["room"], row["departure"]].append(row)
    for (room, departure), rows in sorted(groups.items()):
        ray = [r for r in rows if r["ray_pair"]]
        for rule in LIMITS:
            pair = rule + "_pair"
            extra, lost = rule + "_extra", rule + "_lost"
            yield dict(room=room, departure=departure, rule=rule, n=len(rows),
                       marked=sum(bool(r["mark"]) for r in rows),
                       aperture=sum(r["aperture_pair"] for r in rows), ray=len(ray),
                       raw=sum(r["raw_pair"] for r in rows), usable=sum(r["usable_pair"] for r in rows),
                       pairs=sum(r[pair] for r in rows),
                       gained=sum(r[pair] and not r["ray_pair"] for r in rows),
                       lost=sum(not r[pair] for r in ray),
                       ray_slots=sum(r["ray"] for r in rows),
                       extra_slots=sum(r[extra] for r in rows), lost_slots=sum(r[lost] for r in rows),
                       with_pair_extra=sum(r[extra] for r in ray), with_pair_lost=sum(r[lost] for r in ray),
                       with_pair_changed=sum(bool(r[extra] or r[lost]) for r in ray),
                       half_flips=sum(r["half_pair"] != r["fine_pair"] for r in rows))


def motion(directory, room, key):
    make = leg_trial.controller(directory)
    scene = partial(gate.scene, directory=directory, sample=ROOMS[room])
    delays, _ = transport_trial.clocks(transport_trial.ages(directory), key[2], "mid", seconds=gate.SECONDS)
    row, trace = frozen_sweep_trial.motion(make, key, delays, "spinhold", None, make_scene=scene, seconds=gate.SECONDS)
    return row, trace, delays


def run(job):
    directory, room, key, ref, audit = job
    row, trace, delays = motion(directory, room, key)
    from robot import persistence_report

    if {k: "" if v is None else str(v) for k, v in row.items()} != ref:
        raise ValueError(f"changed walk: {room}, {key}")
    readings = persistence_report.detections("view", key[2], trace["detection"], trace["decision"],
                                             errors=trace["error"])
    if any(n != int(audit[k]) for k, n in readings.items()):
        raise ValueError("different detector clock")
    start = dict(room=room, condition=key[0], layout=key[1], seed=key[2])
    posts = ROOMS[room](key[2], key[1])[1]
    views = [dict(**start, **f) for f in exposures(trace, delays, posts, row["mark_tick"])]
    counts = count(views)
    if row["mark_tick"] and not counts["usable_pair"]:
        raise ValueError("confirmation with no usable pair")
    return dict(**start, departure=int(row["bend"] is not None), mark=row["mark_tick"],
                seconds=len(views), **counts), views


def references(directory):
    from robot import early_report, flank_report, frozen_sweep_report, midpost_report

    jobs, sets = [], defaultdict(list)
    arms = frozen_sweep_trial.CONTROLS
    root = directory.parent
    for room, source in (("gate", root / "exp397"), ("centre", root / "exp409/centre")):
        groups = early_report.index(source, schedule=shared_trial.keys, draw=ROOMS[room])
        frozen_sweep_report.join(source, groups, extras=())
        for key, group in groups.items():
            cell = key[0].split("-")[-1] + "-" + key[1].split("-")[-1]
            sets[cell, room].append({a: flank_report.score(group[a]) for a in arms})
            spin = group["spinhold"]
            ref = {k: v for k, v in spin.items() if k not in ("audit", "any_load", "any_clean")}
            jobs.append((directory, room, key, ref, spin["audit"]))
    midpost_report.check_prior(root / "exp409/summary.tsv", sets, flank_report.METRICS, arms,
                               ignore=set(midpost_report.ARMS) - set(arms))
    return jobs, list(flank_report.totals(sets, flank_report.METRICS, arms=arms))


def main(directory, out, workers):
    leg_trial.controller(directory)
    from robot.mat_replay import write

    jobs, controls = references(directory)
    out.mkdir(parents=True, exist_ok=True)
    write(out / "controls.tsv", controls)
    starts, slots = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (row, frames) in enumerate(pool.map(run, jobs), 1):
            starts.append(row)
            slots.extend(frames)
            if i % 128 == 0:
                print(i, "walks checked,", len(slots), "search exposures", flush=True)
    write(out / "searches.tsv", starts)
    write(out / "slots.tsv", slots)
    write(out / "pair-summary.tsv", list(summarize(starts)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297 alongside exp347, exp397 and exp409")
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    main(args.directory, args.out, args.workers)
