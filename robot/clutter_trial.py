"""Exp390. Change the physical bypass and the reported sectors independently on Scatter."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from robot import early_audit, early_report, early_trial, leg_trial, rank_trial, sector_blocks

FITS = ("rank", "side", "noise", "cross")
VARIANTS = ("scatter", "side", "noise", "cross")
CHUNK = 64


def variant(seed, method):
    if seed not in rank_trial.SPLITS["train"]:
        raise ValueError("only Scatter training seeds are eligible")
    block = (seed - rank_trial.TRAIN) // 32 % 4
    return VARIANTS[block & FITS.index(method)]


def keys(method=None):
    for condition, layout, seed in rank_trial.keys("train"):
        facing = layout.split("-")[0]
        # One intervention can supply multiple fits. The unchanged motion already exists.
        changes = dict.fromkeys(variant(seed, m) for m in FITS) if method is None else [variant(seed, method)]
        for change in changes:
            if method is not None or change != "scatter":
                yield condition, f"{facing}-{change}", seed


@lru_cache(maxsize=64)
def draw(seed, layout):
    facing, change = layout.split("-")
    if change not in {variant(seed, m) for m in FITS}:
        raise ValueError("unassigned training change")
    start, posts, mask, ghost = rank_trial.draw(seed, f"{facing}-scatter")
    if change in ("side", "cross"):
        rng = np.random.default_rng([seed, 390, 0])
        sign = rng.choice([-1., 1.])
        count = rng.integers(1, 4)
        for _ in range(1000):
            x = rng.uniform(.10, .95, count) * start["dx"]
            y = sign * rng.uniform(.55, 1.15, count)
            sites = np.vstack((posts, np.column_stack((x, y))))
            i, j = np.triu_indices(len(sites), 1)
            if np.all(np.linalg.norm(sites[i] - sites[j], axis=1) >= .14):
                break
        else:
            raise ValueError(f"could not place side posts for {seed}")
        posts = tuple(map(tuple, sites))
        mask = np.r_[mask, rng.random(count) < .5]
        mask.flags.writeable = False
    return start, posts, mask, ghost


@lru_cache(maxsize=64)
def interference(seed):
    """A group of nearby sectors keeps reporting a similar range across decisions."""
    from spider import forage2d

    rng = np.random.default_rng([seed, 390, 1])
    frames = np.full((early_trial.SECONDS, forage2d.WALL_RAYS), forage2d.WALL_REACH)
    t = 0
    while t < len(frames):
        length = rng.integers(2, 9)
        width = rng.integers(1, frames.shape[1] + 1)
        first = rng.integers(frames.shape[1] - width + 1)
        part = frames[t:t + length, first:first + width]
        part[:] = rng.uniform(.22, 1.60) + rng.uniform(-.04, .04, part.shape)
        t += length
    frames.flags.writeable = False
    return frames


def noisy(layout):
    return layout.rsplit("-", 1)[1] in ("noise", "cross")


def scene(key, *, sample=draw):
    room = rank_trial.scene(key, sample=sample)
    if noisy(key[1]):
        sector_blocks.inject(room, "block", {"block": interference(key[2])})
    return room


def check(job, *, sample=draw):
    directory, _, key, _ = job
    leg_trial.controller(directory)
    _, layout, seed = key
    _, posts, _, _ = sample(seed, layout)
    model = scene(key, sample=sample).physics()
    np.testing.assert_array_equal(model.geom_pos[model.geom_group == 2, :2], posts)

    def delivered(native):
        if not noisy(layout):
            return native
        extra = interference(seed)[:len(native)]
        return np.where(native <= extra, native, extra)

    return early_audit.check(job, draw=sample, reference=None, crossing_test=None, record_change=True, sectors=delivered)


def run(job, *, sample=draw):
    directory, key = job
    leg_trial.controller(directory)
    from robot.mat_replay import write

    # Audit the 500 Hz traces before releasing them. Only the ledgers and sensor prefixes are needed for fits.
    with TemporaryDirectory() as tmp:
        out = Path(tmp)
        rows = early_trial.run((directory, out, key), make_scene=partial(scene, sample=sample), reference=None)
        write(out / "returns.tsv", rows)
        group = early_report.index(out, schedule=lambda: [key], draw=sample)[key]
        _, audit, history = check((directory, out, key, group), sample=sample)
    return rows, audit, history


def save(out, results):
    from robot import post_pair_report
    from robot.mat_replay import write

    write(out / "returns.tsv", [r for rows, _, _ in results.values() for r in rows])
    write(out / "audit.tsv", [r for _, records, _ in results.values() for r in records])
    post_pair_report.save(out / "histories.npz", {k: h for k, (_, _, h) in results.items() if h is not None})


def batches(directory, out, workers, schedule, *, execute=run, sample=draw, routes=None):
    leg_trial.controller(directory)
    from robot import guard_report, post_pair_report
    from robot.mat_replay import write

    out.mkdir(parents=True, exist_ok=True)
    rows, audit, histories = [], [], {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(schedule), CHUNK):
            batch = schedule[start:start + CHUNK]
            path = out / f"part-{start:04d}"
            if not path.exists():
                motions = pool.map(execute, ((directory, k) for k in batch))
                with TemporaryDirectory(dir=out) as tmp:
                    part = Path(tmp) / "checked"
                    part.mkdir()
                    save(part, dict(zip(batch, motions, strict=True)))
                    part.rename(path)
            groups = early_report.index(path, schedule=lambda: batch, draw=sample, routes=routes)
            scans = post_pair_report.load(path / "histories.npz")
            if scans.keys() != {k for k, g in groups.items() if g["spinhold"]["bend"]}:
                raise ValueError("missing or extra departure history")
            rows.extend(guard_report.read(path / "returns.tsv"))
            audit.extend(guard_report.read(path / "audit.tsv"))
            histories.update(scans)
            print(start + len(batch), "starts checked,", len(rows), "motions", flush=True)
    write(out / "returns.tsv", rows)
    write(out / "audit.tsv", audit)
    post_pair_report.save(out / "histories.npz", histories)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297, alongside exp347")
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    batches(args.directory, args.out, args.workers, list(keys()))
