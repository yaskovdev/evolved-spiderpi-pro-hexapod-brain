"""Exp361. Replay the actual sector generator, not an RGB rendering, at measured exposures."""
import argparse
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from robot import leg_trial

FIRST, DRAWS = 3610000, 512
MODELS = ("patch", "each", "shown")
NEAR = .70
PRIMARY = "0.1-inf"


def observed(root):
    from robot import apartment, echo_poses, guard_report, paired_report, settle_trial, start_views

    clock = guard_report.read(root / "exp317/clock.tsv")
    old = guard_report.read(root / "exp317/views.tsv")
    checks = {(r["walk"], int(r["decision"]), float(r["lag"]), float(r["height"])): r for r in old}
    if len(clock) != 121 or len(checks) != len(old) or len(old) != 6 * len(clock):
        raise ValueError("incomplete exposure archive")
    for i, start in enumerate(leg_trial.starts(root / "exp297")):
        name = start["walk"]
        folder = root / "exp297" / name
        body, log = paired_report.decisions(folder)
        reports = paired_report.events(folder / "ranges.jsonl")
        stamps = [r for r in clock if r["walk"] == name]
        if [int(r["decision"]) for r in stamps] != list(range(1, len(log) + 1)):
            raise ValueError("missing or out-of-order reports")
        for r, raw in zip(log, reports, strict=True):
            if (not r["frame_fresh"] or raw["frame"] != r["frame"]
                    or not np.array_equal(np.round(raw["walls"], 3), r["walls"])):
                raise ValueError("different delivered sectors")
        real = np.array([r["walls"] for r in reports])
        track, disc, scale = paired_report.track(folder)
        tr = track[track[:, 1] == 1][:, [0, 2, 3, 4]]
        tr[:, 0] -= body["began"] + np.median([r["wall"] - r["robot_clock"] for r in log])
        seed = FIRST + i * DRAWS
        room = apartment.Apartment(start, disc, scale, seed, "patch", "ordinary")
        origin = disc - room.initial_disc
        poses = {}
        for lag in start_views.LAGS:
            for height in echo_poses.HEIGHTS:
                q = poses[f"{lag:g}-{height:g}"] = np.full((len(log), 3), np.nan)
                for j, stamp in enumerate(stamps):
                    time = float(stamp["receipt"]) - lag
                    dt, fix = echo_poses.nearest(tr, time, 0.)
                    ref = checks.pop((name, j + 1, lag, height))
                    if (time != float(ref["capture"]) or dt != float(ref["dt"])
                            or (fix is not None) != bool(int(ref["timed"]))):
                        raise ValueError("different exposure or fix")
                    np.testing.assert_array_equal(real[j], [float(ref[f"real{k}"]) for k in range(7)])
                    if fix is not None:
                        q[j] = settle_trial.projected(fix, scale, height, .16)
                        q[j, :2] -= origin
                if not np.isfinite(q[0]).all() or paired_report.signed_cm(q[0], room.initial_disc) >= 0.:
                    raise ValueError("invalid standing comparison")
        yield name, room, real, poses
    if checks:
        raise ValueError("unmatched exposures")


def coverage(poses, bounds):
    from spider import forage2d

    def inside(xy):
        return ((xy >= bounds[0]) & (xy <= bounds[1])).all(axis=-1)

    yaw = np.radians(poses[:, 2])
    lens = poses[:, :2] + forage2d.CAMERA_X * np.column_stack((np.cos(yaw), np.sin(yaw)))
    bearings = yaw[:, None, None] + forage2d.sub_angles(9)
    ends = lens[:, None, None] + NEAR * np.stack((np.cos(bearings), np.sin(bearings)), axis=-1)
    return inside(lens)[:, None] & inside(ends).all(axis=-1)


def sizes(room):
    from robot import apartment

    f = room.furniture
    return [1] * len(f.legs) + [len(apartment.outline(box)) for box in f.boxes]


def visible(room, model, coins):
    from spider import landing

    widths = sizes(room)
    if coins.shape[1] != len(widths) + 1 or sum(widths) + 1 != room.radii.shape[1]:
        raise ValueError("one switch per physical object")
    radii = np.tile(room.radii, (len(coins), 1))
    if model == "patch":
        radii[coins[:, 0], :-1] = 0.
    elif model == "each":
        hidden = np.delete(coins, 1, axis=1)
        radii[:, :-1] *= ~np.repeat(hidden, widths, axis=1)
    elif model == "shown":
        return radii
    else:
        raise ValueError(model)
    radii[coins[:, 1], -1] = landing.DISC
    return radii


def frame_noise(seed, frames):
    rng = np.random.default_rng([seed, 1, 303])
    noise = np.empty((frames, 7))
    for row in noise:
        rng.random()
        rng.normal(size=2)
        row[:] = rng.normal(size=len(row))
    return noise


def reference(room, poses, model, radii, predictions):
    """Walk the first draw through the ordinary unbatched sensor code, including the mat RNG."""
    other = deepcopy(room)
    if model != "patch":
        other.hidden[:] = False
        other.missed_posts = radii[None, :-1] == 0.
        other.ghost[:] = bool(radii[-1])
    for j, (x, y, yaw) in enumerate(poses):
        valid = np.isfinite(x)
        if valid:
            other.body.pos[0] = x, y
            other.body.heading[0] = np.radians(yaw)
        walls, *_ = other.sight(j)
        if valid:
            np.testing.assert_allclose(walls[0], predictions[j], rtol=0., atol=1e-12)


def generate(room, poses, count=DRAWS):
    from robot import passage_audit
    from spider import forage2d, world2d

    seeds = range(room.seed, room.seed + count)
    half = np.repeat(room.half, count)
    field = forage2d.CameraErrors(seeds, half)
    noise = np.stack([frame_noise(seed, len(poses[PRIMARY])) for seed in seeds])
    objects = len(sizes(room)) + 1
    coins = np.array([np.random.default_rng([seed, 1, 303, 1]).random(objects) for seed in seeds]) < .5
    for model in MODELS:
        body = SimpleNamespace(pos=np.empty((count, 2)), heading=np.empty(count), half=half,
                               centres=np.repeat(room.centres, count, axis=0), radii=visible(room, model, coins))
        if world2d.fast2d is not None:
            body.grid = world2d.grid_of(body)
        for setting, q in poses.items():
            predictions = np.full((count, len(q), 7), np.nan)
            for j, (x, y, yaw) in enumerate(q):
                if not np.isfinite(x):
                    continue
                body.pos[:] = x, y
                body.heading[:] = np.radians(yaw)
                predictions[:, j] = forage2d.wall_ranges(body, passage_audit.Sectors(noise[:, j]), True, field,
                                                        sector=9)
            if setting == PRIMARY:
                reference(room, q, model, body.radii[0], predictions[0])
            yield model, setting, predictions


def events(values):
    """Joint events come from one draw, not products of its time or sector marginals."""
    from spider import forage2d

    near = values <= NEAR
    repeat = np.zeros_like(near)
    repeat[:, 1:] = near[:, 1:] & near[:, :-1]
    missing = values >= forage2d.WALL_REACH
    return dict(near=near, repeat=repeat, broad=near.sum(axis=-1, keepdims=True) >= 4,
                blank=missing.all(axis=-1, keepdims=True), bound=values <= forage2d.WALL_NEAR + .0005,
                missing=missing)


def opportunities(valid, inside, event):
    use, covered = valid.copy(), inside.copy()
    use[0] = False
    if event == "repeat":
        use[1:] &= valid[:-1]
        covered[1:] &= inside[:-1]
    if event in ("broad", "blank"):
        covered = covered.all(axis=1, keepdims=True)
    return use, covered


def forecasts(walk, real, q, inside, models):
    valid = np.isfinite(q[:, 0])
    held = events(np.broadcast_to(real[0], (1, *real.shape)))
    for event, observed in events(real[None]).items():
        use, covered = opportunities(valid, inside, event)
        for j in np.flatnonzero(use):
            for k, actual in enumerate(observed[0, j]):
                sector = k if observed.shape[-1] > 1 else -1
                yield dict(walk=walk, decision=j + 1, event=event, sector=sector, inside=int(covered[j, k]),
                           actual=int(actual), still=int(held[event][0, j, k]),
                           **{m: pred[event][j, k] for m, pred in models.items()})


def replay(root):
    rows, frames = [], []
    for walk, room, real, poses in observed(root):
        models = {k: {} for k in poses}
        for model, setting, draws in generate(room, poses):
            models[setting][model] = {k: v.mean(axis=0) for k, v in events(draws).items()}
        for setting, q in poses.items():
            inside = coverage(q, room.bounds)
            for j, (x, y, yaw) in enumerate(q):
                frames.append(dict(walk=walk, setting=setting, decision=j + 1, x=x, y=y, heading=yaw,
                                   timed=int(np.isfinite(x)), inside="".join(map(str, inside[j].astype(int))),
                                   **{f"real{k}": v for k, v in enumerate(real[j])}))
            rows.extend(dict(setting=setting, **r) for r in forecasts(walk, real, q, inside, models[setting]))
    return frames, rows


def rates(rows):
    counts = defaultdict(lambda: np.zeros(2, dtype=int))
    for r in rows:
        key = r["setting"], r["event"], r["sector"]
        for pair in ("all", r["walk"][1:]):
            counts[key, pair][r["actual"]] += 1
    for r in rows:
        key = r["setting"], r["event"], r["sector"]
        n = counts[key, "all"] - counts[key, r["walk"][1:]]
        if not n.sum():
            raise ValueError("no comparison outside the test pair")
        r["rate"] = n[1] / n.sum()


def score(rows, models=MODELS):
    groups = defaultdict(list)
    for r in rows:
        for scope in ("all", "inside") if r["inside"] else ("all",):
            groups[r["setting"], r["event"], scope, r["walk"]].append(r)
    scores = defaultdict(list)
    walks = []
    for (setting, event, scope, walk), batch in groups.items():
        y = np.array([r["actual"] for r in batch])
        for model in (*models, "rate", "still"):
            p = np.array([r[model] for r in batch])
            loss = (p - y) ** 2
            row = dict(setting=setting, event=event, scope=scope, walk=walk, model=model,
                       n=len(y), actual=y.sum(), expected=p.sum(), brier=loss.mean(),
                       positive=loss[y == 1].mean() if y.any() else None,
                       negative=loss[y == 0].mean() if not y.all() else None)
            walks.append(row)
            scores[setting, event, scope, model].append(row)
    summary = []
    for (setting, event, scope, model), batch in scores.items():
        base = scores[setting, event, scope, "rate"]
        by_pair = defaultdict(list)
        for a, b in zip(batch, base, strict=True):
            if a["walk"] != b["walk"]:
                raise ValueError("unpaired walks")
            by_pair[a["walk"][1:]].append(b["brier"] - a["brier"])
        totals = {k: sum(r[k] for r in batch) for k in ("n", "actual", "expected")}
        errors = {}
        for k in ("brier", "positive", "negative"):
            values = [r[k] for r in batch if r[k] is not None]
            errors[k] = np.mean(values) if values else None
        summary.append(dict(setting=setting, event=event, scope=scope, model=model, walks=len(batch),
                            pairs=len(by_pair), better=sum(sum(d) > 0 for d in by_pair.values()),
                            **totals, **errors))
    return walks, summary


def main(root, out):
    leg_trial.controller(root / "exp297")
    from robot.mat_replay import write

    frames, rows = replay(root)
    rates(rows)
    walks, summary = score(rows)
    out.mkdir(exist_ok=True, parents=True)
    for name, batch in (("frames", frames), ("forecasts", rows), ("walks", walks), ("summary", summary)):
        write(out / f"{name}.tsv", batch)
    for r in summary:
        if r["setting"] == PRIMARY and r["scope"] == "all":
            print(r["event"], r["model"], r["actual"], "of", r["n"], "expected", round(r["expected"], 2),
                  "Brier", round(r["brier"], 5), "pairs better", r["better"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="runs, with exp297 and exp317")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    main(args.root, args.out)
