"""Exp351. Intersect the saved trajectories with analytic walls and cylinders, not MuJoCo rays."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.spatial.transform import Rotation

from robot import leg_trial, weak_trial as trial

REFERENCES = ("ordinary", "silent")


def baselines(mode):
    if mode == "ordinary":
        return ()
    extra = {"shadow": ("silent",), "both": ("angle", "late"), "mixed": ("both",)}
    return ("ordinary", *extra.get(mode, ()))


def geometry(q, half, posts):
    rot = Rotation.from_quat(q[:, [4, 5, 6, 3]])
    origin = q[:, :3] + rot.apply([.115, 0., .01])
    axis = rot.apply([1., 0., 0.])
    if np.any(abs(origin[:, :2]) >= half) or not np.all((origin[:, 2] > 0.) & (origin[:, 2] < .5)):
        raise ValueError("ray starts outside the enclosure")
    xy = origin[:, 0] + 1j * origin[:, 1]
    centre = axis[:, 0] + 1j * axis[:, 1]
    d = centre[:, None] * np.exp(1j * np.radians([-8., 0., 8.]))

    def side(position, direction):
        return np.divide(half - np.sign(direction) * position[:, None], abs(direction),
                         out=np.full(direction.shape, np.inf), where=direction != 0.)

    wall = np.minimum(side(xy.real, d.real), side(xy.imag, d.imag))
    up = axis[:, 2]
    limit = np.divide(np.where(up > 0., .5, 0.) - origin[:, 2], up,
                      out=np.full(len(q), np.inf), where=up != 0.)[:, None]
    wall = np.where(wall <= limit, wall, np.inf)

    z = xy[:, None, None] - np.array([complex(x, y) for x, y in posts])
    a = np.square(abs(d))[:, :, None]
    b = (d.conj()[:, :, None] * z).real
    c = abs(z) ** 2 - .025 ** 2
    root = np.sqrt(np.maximum(b ** 2 - a * c, 0.))
    t = (-b + np.where(c < 0., root, -root)) / a
    hits = np.where((root > 0.) & (t > 0.), t, np.inf)
    first = hits.argmin(axis=2, keepdims=True)
    distance = hits.min(axis=2)
    # -dot(ray, surface normal) at entry, including the horizontal projection of a tilted ray.
    cosine = np.take_along_axis(np.where(c < 0., -root, root), first, axis=2)[:, :, 0] / .025
    cap = (c < 0.).any(axis=2) & (distance > limit)
    distance = np.where(cap, limit, np.where(distance <= limit, distance, np.inf))
    return xy, centre, wall, distance, np.where(cap, -abs(up)[:, None], cosine)


def forecast(q, start, posts, mode):
    xy, h, wall, r, cosine = geometry(q, start.get("half", start["dx"] + .5), posts)
    if start.get("mute"):
        wall.fill(np.inf)
    blocked = (r < wall) & (mode != "silent")
    accepted = blocked & (mode != "shadow")
    if mode in ("angle", "both", "mixed"):
        accepted &= np.arccos(cosine.clip(-1., 1.)) < np.radians(22.5)
    if mode in ("late", "both", "mixed"):
        accepted &= r < .4
    rays = np.where(blocked, np.where(accepted, r, np.inf), wall)
    best = np.minimum(4., rays.min(axis=1))
    post = (accepted & (r == best[:, None])).any(axis=1)
    burst = np.full(len(q), 4.)
    if mode in ("burst", "mixed"):
        disc = start["dx"] + q[:, 25] + 1j * q[:, 26]
        nearby = np.flatnonzero((abs(disc - xy) <= .75) & (abs(np.angle((disc - xy) / h)) <= np.radians(16)))
        if len(nearby):
            pulse = burst[nearby[0]:nearby[0] + 5]
            pulse[:] = np.array([555, 520, 500, 453, 435])[:len(pulse)] / 1000.
    return np.minimum(best, burst), post & (best <= burst), burst < best


def sources(row, track, start, posts, mode):
    from robot import bend_report, echo_clock, region_report, return_scan
    from spider import world2d

    signal = track["signal"]
    ticks = np.arange(len(signal)) * echo_clock.EVERY
    post = burst = np.zeros(len(ticks), bool)
    if len(ticks):
        raw, post, burst = forecast(track["q"][ticks], start, posts, mode)
        np.testing.assert_allclose(raw, signal[:, 4], rtol=0., atol=1e-10)
    valid = signal[:, 3] < world2d.SONAR_MAX
    usable = post & valid
    departure = earlier = scan = None
    if row["bend"]:
        reports, views = bend_report.history(track["action"], signal, track["decision"])
        departure = int(views[-1, 0])
        earlier = usable[ticks < departure].sum()
        scan = usable[:len(reports)][-return_scan.BLOCK:].sum()
    contact = np.flatnonzero(track["touch"])
    before = usable[ticks * region_report.STEPS < contact[0]] if len(contact) else None
    return dict(samples=len(ticks), raw_post=post.sum(), post=usable.sum(),
                first_post=ticks[usable][0] if usable.any() else None, departure=departure,
                before_departure=earlier, in_scan=scan, before_touch=before.sum() if before is not None else None,
                raw_burst=burst.sum(), burst=(burst & valid).sum())


def compare(a, b, old, new):
    from robot import region_report, wall_report

    change = wall_report.prefix(a, b, echo=True)
    tick = change["first_action"]
    end = None if tick is None else tick * region_report.STEPS
    for name in ("touch", "belly"):
        np.testing.assert_array_equal(a[name][:end], b[name][:end])
    if tick is None:
        np.testing.assert_array_equal(a["q"], b["q"])
        if old["stop"] != new["stop"]:
            if change["first_read"] is None:
                raise ValueError("stop changed without a new sonar reading")
            change["first_action"] = len(a["action"])
    return change


def check(job):
    directory, prior, out, layout, seed, batch = job
    leg_trial.controller(directory)
    from robot import centre_audit, passage_audit

    start, posts, _, _ = trial.passage.draw(seed, layout)
    delays, _ = trial.transport.clocks(trial.transport.ages(directory), seed, "mid")
    records, switches, tracks = [], [], {}
    for mode, rows in batch.items():
        source = prior if mode in REFERENCES else out
        with np.load(source / f"view-mid-{mode}-{layout}-{seed}.npz") as z:
            data = {k: z[k] for k in z.files if not k.endswith("_height_mm") and not k.startswith("client_")}
        tracks[mode], audit = centre_audit.motions(rows, source, data, model="nearby")
        for r in audit:
            arm = r["arm"]
            track = tracks[mode][arm]
            passage_audit.readings(rows[arm], track, delays=delays)
            records.append(dict(**r, **sources(rows[arm], track, start, posts, mode)))
    for mode, rows in batch.items():
        for base in baselines(mode):
            for arm, row in rows.items():
                event = compare(tracks[base][arm], tracks[mode][arm], batch[base][arm], row)
                switches.append(dict(condition=row["condition"], layout=layout, seed=seed,
                                     arm=arm, base=base, **event))
    return records, switches


def audit(directory, prior, out, groups, workers):
    from robot import weak_post
    from robot.mat_replay import write

    jobs = []
    for condition, layout, seed in groups:
        if condition == "view-mid-ordinary":
            batch = {m: groups[f"view-mid-{m}", layout, seed] for m in (*REFERENCES, *weak_post.MODES)}
            jobs.append((directory, prior, out, layout, seed, batch))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        audits, switches = zip(*pool.map(check, jobs))
    write(out / "audit.tsv", [r for batch in audits for r in batch])
    write(out / "switches.tsv", [r for batch in switches for r in batch])
