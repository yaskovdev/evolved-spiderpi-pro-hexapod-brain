"""Exp307. Check paths against withheld sonar observations on recorded turns, not invented obstacle truth.

    python -m robot.echo_clock runs/exp307
"""
import argparse
import json
from pathlib import Path

import numpy as np

from robot.mat_replay import write
from spider import sonar_route, world2d

CAPTURES = Path(__file__).parent / "captures"
TURNS = [CAPTURES / "ranges-20261219/turn-room.npz", *sorted((CAPTURES / "stall-20261227").glob("turn-*.npz"))]
HZ, EVERY, SCALE = 25, 5, 1 - .0091  # walk_brain.yaw_rate and SONAR_EVERY on the Pi
HALF = 42.
ARMS = ("direct", "centre", "sparse", "dense")


def windows(yaw, direction):
    """First crossings in gait ticks, not indices of echoes that happened to be detected."""
    progress = np.maximum.accumulate(direction * yaw)
    start = 0
    for i in range(int(progress[-1] // (2 * HALF))):
        end = np.searchsorted(progress, (i + 1) * 2 * HALF)
        yield start, end, direction * (2 * i + 1) * HALF
        start = end


def samples(log):
    times = np.array([r[0] for r in log])
    commands = np.array([r[5] for r in log])
    if not (np.all(np.diff(times) > 0) and np.all(commands == commands[0]) and abs(commands[0, 0]) == 1.
            and not commands[0, 1:].any() and all(r[3] is not None for r in log)):
        raise ValueError("expected timed pure turns with a complete gyro log")
    # The sonar is read before this tick's gyro is integrated. Keep empty I2C reads on their own clock.
    yaw = np.r_[0., np.cumsum([r[3][5] for r in log]) / (HZ * SCALE)]
    ticks = np.arange(0, len(log), EVERY)
    raw = np.array([log[k][4] for k in ticks], float)
    if any(r[4] is not None and k % EVERY for k, r in enumerate(log)):
        raise ValueError("unexpected sampling grid")
    table = dict(tick=ticks, phase=(ticks // EVERY) % (HZ // EVERY), time=times[ticks], echo=raw,
                 usable=(raw > 0.) & (raw < world2d.SONAR_MAX), angle=yaw[ticks],
                 early=np.interp(times[ticks] - .2, times, yaw[:-1]),
                 plus=yaw[ticks] - ticks / (HZ * SCALE), minus=yaw[ticks] + ticks / (HZ * SCALE))
    return table, yaw, commands[0, 0]


def gap(bearings, half=HALF):
    edges = np.r_[-half, np.sort(np.clip(bearings, -half, half)), half]
    return np.diff(edges).max()


def points(bearings, echoes):
    obs = np.zeros((len(echoes), 4))
    obs[:, 2], obs[:, 3] = np.radians(bearings), echoes
    return sonar_route.arcs(obs, 0., 0., 0.)[:, :2]


def path(bend, distance=1.):
    return np.array([[0., 0.], [.25 * distance, bend], [.75 * distance, bend], [distance, 0.]])


def intrusion(sites, bend, distance=1.):
    """Count only the part of a possible incursion that staying put would avoid."""
    line = path(bend, distance)
    v = np.diff(line, axis=0)
    r = sites[:, None, :] - line[:-1]
    t = np.clip((r * v).sum(axis=2) / (v * v).sum(axis=1), 0., 1.)
    closest = np.linalg.norm(r - t[..., None] * v, axis=2).min(axis=1)
    initial = np.minimum(np.linalg.norm(sites, axis=1), world2d.RADIUS)
    return np.maximum(0., initial - closest).max(initial=0.)


def sector(key, data, axis):
    angle = data["angle"] - axis
    usable = data["usable"]

    def choose(mask, field="angle"):
        sites = points(data[field][mask] - axis, data["echo"][mask])
        return sonar_route.route(1., sites)

    full = choose(usable)
    info = dict(**key, axis=axis, samples=len(angle), usable=int(usable.sum()), gap=gap(angle[usable]),
                full=full, **{k: choose(usable, k) for k in ("plus", "minus", "early")})
    checks = []
    for phase in range(HZ // EVERY):
        test = usable & (data["phase"] == phase)
        dense = usable & ~test
        sparse = usable & (data["phase"] == (phase + 2) % (HZ // EVERY))
        centre = dense & (np.abs(np.radians(angle)) <= sonar_route.CENTRAL)
        sites = points(angle[test], data["echo"][test])
        bends = dict(direct=0., centre=choose(centre), sparse=choose(sparse), dense=choose(dense))
        checks.append(dict(**key, withheld=phase, n=len(sites) // len(sonar_route.BEARINGS),
                           gap=gap(angle[sparse]), full=full, **bends,
                           **{f"{k}_cm": 100 * intrusion(sites, b) if len(sites) else None
                              for k, b in bends.items()}))
    return info, checks


def measure(out):
    turns, ticks, sectors, checks = [], [], [], []
    for f in TURNS:
        with np.load(f) as z:
            log = json.loads(str(z["meta"]))["log"]
        table, yaw, direction = samples(log)
        table["sector"] = np.zeros(len(table["tick"]), int)
        blocks = list(windows(yaw, direction))
        for j, (start, end, axis) in enumerate(blocks, 1):
            select = (start <= table["tick"]) & (table["tick"] < end)
            table["sector"][select] = j
            info, part = sector(dict(turn=f.stem, sector=j), {k: v[select] for k, v in table.items()}, axis)
            sectors.append(dict(**info, seconds=(end - start) / HZ))
            checks.extend(part)
        ticks.extend(dict(turn=f.stem, **{k: v[i] for k, v in table.items()}) for i in range(len(table["tick"])))
        turns.append(dict(turn=f.stem, seconds=log[-1][0], degrees=yaw[-1], samples=len(table["tick"]),
                          usable=table["usable"].sum(), sectors=len(blocks)))
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("turns", turns), ("ticks", ticks), ("sectors", sectors), ("checks", checks)):
        write(out / f"{name}.tsv", rows)
    print(len(turns), "turns,", len(ticks), "samples,", len(sectors), "sectors from",
          sum(bool(r["sectors"]) for r in turns), "turns")
    for kind, rows in (("all", sectors), ("sparse", checks)):
        print(kind, "gap <=16", sum(r["gap"] <= 16 for r in rows), "/", len(rows))
    held = [r for r in checks if r["n"]]
    print(len(held), "usable checks", {k: sum(r[f"{k}_cm"] > 2 for r in held) for k in ARMS})
    for field in ("dense", "plus", "minus", "early"):
        rows = checks if field == "dense" else sectors
        print(field, "changed >12 cm", sum(abs(r[field] - r["full"]) > .12000001 for r in rows), "/", len(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    measure(parser.parse_args().out)
