"""Exp346. Rebuild delayed images from motion, then identify the first changed input and command."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from robot import leg_trial, passage_trial as trial, region_trial, staged_trial


@lru_cache(maxsize=trial.COUNT)
def clocks(seed, seconds=region_trial.SECONDS):
    from robot import return_scan
    from spider import forage2d

    rng = np.random.default_rng([seed, 1, 303])
    noise = []
    for _ in range(seconds):
        rng.random()
        rng.normal(size=2)
        noise.append(rng.normal(size=forage2d.WALL_RAYS))
    return np.array(noise), *return_scan.clock(seed, seconds)


class Sectors:
    """The same per-tick draws, transposed for evaluating a whole movie at once."""
    def __init__(self, noise):
        self.columns = iter(noise.T)

    def normal(self, size):
        return next(self.columns)[:size]


def readings(row, track, *, delays=None, omit=None, draw=trial.draw, seconds=region_trial.SECONDS, sectors=None):
    from robot import echo_clock, return_body
    from spider import world2d

    seed = int(row["seed"])
    _, clock, _ = row["condition"].split("-")
    decisions, signals = track["decision"], track["signal"]
    n, count = len(decisions), len(signals)
    if row["arm"] == "still":
        if n or count or track["belly"].any() or track["touch"].any() or track["action"].any():
            raise ValueError("nonzero standing history")
        return
    wall_noise, usable, noise = clocks(seed, seconds)
    np.testing.assert_array_equal(signals[:, 5], usable[:count])
    raw = signals[:, 4]
    valid = usable[:count] & (raw < world2d.SONAR_MAX)
    echo = np.where(valid, np.clip(raw + noise[:count], .02, world2d.SONAR_MAX), world2d.SONAR_MAX)
    np.testing.assert_array_equal(signals[:, 3], echo)
    steps = len(track["action"])
    if count != steps // echo_clock.EVERY + 1 - (row["stop"] == "fall" and steps % echo_clock.EVERY == 0):
        raise ValueError("wrong sonar clock")
    ticks = np.arange(1, n + 1) * return_body.HZ
    np.testing.assert_array_equal(decisions[:, 0], ticks)
    if n == 0:
        return
    if delays is not None:
        ticks -= delays[:n]
    elif clock == "lag":
        ticks[1:] -= round(.48 * return_body.HZ)
    walls = camera(row, track, ticks, wall_noise, draw, omit)
    if sectors is not None:
        walls = sectors(walls)
    np.testing.assert_allclose(decisions[:, 4:11], walls, atol=1e-12, rtol=0.)


def camera(row, track, ticks, wall_noise, draw, omit=None):
    from robot import settle_trial, view_persistence
    from spider import forage2d, landing

    n = len(ticks)
    seed, layout = int(row["seed"]), row["layout"]
    q = track["q"][ticks]
    start, posts, mask, ghost = draw(seed, layout)
    original = start["dx"] + .5
    half = start.get("half", original)
    initial = np.array([original - .5, 0.])
    np.testing.assert_array_equal(track["initial"], initial)
    mat = initial + q[:, 25:27]
    centres = np.concatenate((np.tile(posts, (n, 1, 1)), mat[:, None]), axis=1)
    body = SimpleNamespace(pos=q[:, :2].copy(), heading=np.radians([settle_trial.heading(p) for p in q]),
                           half=np.full(n, half), centres=centres,
                           radii=np.tile([.025] * len(posts) + [0.], (n, 1)))
    seen, angle, depth, _ = forage2d.camera(body, mat[:, None], np.zeros((n, 1, 2)), np.zeros((n, 1), bool),
                                             view_persistence.Visible)
    np.testing.assert_allclose(track["detection"][:, :3], np.column_stack((seen, angle, depth)), atol=1e-12, rtol=0.)
    if "sector_posts" in start:
        posts = start["sector_posts"]
        body.centres = np.concatenate((np.tile(posts, (n, 1, 1)), mat[:, None]), axis=1)
        body.radii = np.tile([.025] * len(posts) + [0.], (n, 1))
    if omit is not None:
        mask = mask.copy()
        mask[omit] = True
    body.radii[:, :-1] *= ~mask
    body.radii[:, -1] = landing.DISC * ghost
    field = forage2d.CameraErrors([seed], np.array([start.get("canvas", half)]))
    return forage2d.wall_ranges(body, Sectors(wall_noise), True, field, sector=9)


def prefix(a, b):
    from robot import echo_clock, region_report

    x, y = a["action"], b["action"]
    n = min(len(x), len(y))
    changed = np.flatnonzero((x[:n, :3] != y[:n, :3]).any(axis=1))
    end = int(changed[0]) if len(changed) else n
    action = end if len(changed) or len(x) != len(y) else None
    np.testing.assert_array_equal(a["initial"], b["initial"])
    frames = None if action is None else end + 1
    np.testing.assert_array_equal(a["q"][:frames], b["q"][:frames])
    samples = None if action is None else end * region_report.STEPS
    for k in ("touch", "belly"):
        np.testing.assert_array_equal(a[k][:samples], b[k][:samples])
    count = end // echo_clock.EVERY + 1
    np.testing.assert_array_equal(a["signal"][:count], b["signal"][:count])
    u, v = (t["decision"][t["decision"][:, 0] <= end] for t in (a, b))
    np.testing.assert_array_equal(u[:, 0], v[:, 0])
    np.testing.assert_array_equal(u[:1], v[:1])
    # A rest requested on the deadline and a forced lowering can have identical physical histories.
    if action is None and len(u) and u[-1, -1] != v[-1, -1]:
        action = int(u[-1, 0])
    diff = u[:, 1:11] != v[:, 1:11]
    changed = np.flatnonzero(diff.any(axis=1))
    i = int(changed[0]) if len(changed) else len(u)
    np.testing.assert_array_equal(u[:i], v[:i])
    if action is not None and i == len(u):
        raise ValueError("motion changed before a changed camera report")
    if i == len(u):
        return dict(first_read=None, first_action=None, source="")
    source = "walls"
    if diff[i, :3].any():
        source = "both" if diff[i, 3:].any() else "disc"
    return dict(first_read=int(u[i, 0]), first_action=action, source=source)


def check(job):
    directory, out, echo, layout, seed, groups = job
    leg_trial.controller(directory)
    from robot import centre_audit

    records, changes, tracks = [], [], {}
    for (camera, clock), rows in groups.items():
        name = f"{camera}-{clock}-{echo}-{layout}-{seed}.npz"
        with np.load(out / name) as z:
            data = {k: z[k] for k in z.files if not k.endswith("_height_mm")}
        current, audit = centre_audit.motions(rows, out, data, model="nearby")
        for arm, track in current.items():
            readings(rows[arm], track)
        tracks[camera, clock] = current
        records.extend(audit)
    for arm in staged_trial.ARMS:
        for clock in trial.DELAYS:
            centre_audit.prefix(*(tracks[c, clock][arm] for c in trial.CAMERAS))
        for camera in trial.CAMERAS:
            event = prefix(tracks[camera, "now"][arm], tracks[camera, "lag"][arm])
            changes.append(dict(camera=camera, echo=echo, layout=layout, seed=seed, arm=arm, **event))
    return records, changes


def audit(directory, out, workers):
    leg_trial.controller(directory)
    from robot import staged_report
    from robot.mat_replay import write

    groups = staged_report.index(out, schedule=trial.batches, draw=trial.draw)
    jobs = []
    for condition, layout, seed in groups:
        camera, clock, echo = condition.split("-")
        if (camera, clock) == ("independent", "now"):
            batch = {(c, t): groups[f"{c}-{t}-{echo}", layout, seed] for c in trial.CAMERAS for t in trial.DELAYS}
            jobs.append((directory, out, echo, layout, seed, batch))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        records, switches = zip(*pool.map(check, jobs))
    write(out / "audit.tsv", [r for batch in records for r in batch])
    write(out / "switches.tsv", [r for batch in switches for r in batch])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    audit(args.directory, args.out, args.workers)
