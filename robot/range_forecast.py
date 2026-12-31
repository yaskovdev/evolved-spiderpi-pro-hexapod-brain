"""Exp398. Forecast pairs of sector reports at the measured poses, not obstacle locations."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist

from robot import leg_trial, sector_blocks, sector_replay as replay

MODELS = ("native", "noise", "bounded", "tape", "block")
LOSSES = ("energy", "temporal", "spatial", "cross_time", "repeat", "cross_repeat")


def donor_tape(bank, walk, seeds, frames):
    from robot import flank_trial

    other = {name: x for name, x in bank.items() if name[1:] != walk[1:]}
    if set(bank) - other.keys() != {"a" + walk[1:], "b" + walk[1:]}:
        raise ValueError("missing partner")
    tapes, sources = [], []
    for seed in seeds:
        blocks = []
        for name, first, _ in sector_blocks.blocks(seed, other, flank_trial.SECONDS):
            if name[1:] == walk[1:]:
                raise ValueError("held pair in tape")
            blocks.append(other[name][first:first + sector_blocks.WIDTH])
            sources.append(dict(walk=walk, seed=seed, block=len(blocks), donor=name, first=first + 1))
        tape = np.vstack(blocks)
        if not frames <= len(tape) == flank_trial.SECONDS:
            raise ValueError("incomplete donor sequence")
        tapes.append(tape[:frames])
    return np.stack(tapes), sources


def forecasts(native, bursts, tape):
    from spider import forage2d

    noise = np.minimum(native, bursts)
    bounded = np.maximum(noise, forage2d.WALL_NEAR)
    np.testing.assert_array_equal(noise <= replay.NEAR, bounded <= replay.NEAR)
    return dict(native=native, noise=noise, bounded=bounded, tape=tape, block=np.minimum(native, tape))


def independent(x, y):
    """E sqrt(|X-Y|) for independent empirical marginals, pooling equal reports."""
    a, m = np.unique(x, return_counts=True)
    b, n = np.unique(y, return_counts=True)
    return m @ np.sqrt(np.abs(a[:, None] - b)) @ n / (len(x) * len(y))


def joint(x, y):
    """x: simulations x two exposures x seven sectors. y: the corresponding real reports."""
    n = len(x)
    vectors = x.reshape(n, -1)
    # pdist contains one of each unordered pair. Diagonal terms in the empirical score are zero.
    energy = np.linalg.norm(vectors - y.ravel(), axis=1).mean() - pdist(vectors).sum() / n ** 2
    temporal = np.sqrt(np.abs(x[:, 1] - x[:, 0])).mean(axis=0)
    dt = np.sqrt(np.abs(y[1] - y[0]))
    crossed = [independent(a, b) for a, b in zip(x[:, 0].T, x[:, 1].T, strict=True)]
    spatial = np.sqrt(np.abs(np.diff(x, axis=-1))).mean(axis=0)
    dx = np.sqrt(np.abs(np.diff(y, axis=-1)))
    near = x <= replay.NEAR
    actual = (y <= replay.NEAR).all(axis=0)
    return dict(energy=energy, temporal=np.mean((temporal - dt) ** 2), spatial=np.mean((spatial - dx) ** 2),
                cross_time=np.mean((crossed - dt) ** 2), repeat=np.mean((near.all(axis=1).mean(axis=0) - actual) ** 2),
                cross_repeat=np.mean((near.mean(axis=0).prod(axis=0) - actual) ** 2))


def transitions(walk, setting, q, real, draws):
    valid = np.isfinite(q[:, 0])
    for j in np.flatnonzero(valid[1:] & valid[:-1]) + 1:
        for name, x in draws.items():
            yield dict(setting=setting, walk=walk, decision=j + 1, model=name,
                       **joint(x[:, j - 1:j + 1], real[j - 1:j + 1]))


def by_walk(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["setting"], r["model"], r["walk"]].append(r)
    for (setting, model, walk), group in groups.items():
        yield dict(setting=setting, model=model, walk=walk, n=len(group),
                   **{k: np.mean([r[k] for r in group]) for k in LOSSES})


def summary(walks):
    groups = defaultdict(dict)
    for r in walks:
        groups[r["setting"], r["model"]][r["walk"]] = r
    for (setting, model), group in groups.items():
        if set(group) != {f"{kind}{i}" for kind in "ab" for i in range(1, 7)}:
            raise ValueError("incomplete set of paired walks")

        def pairs(method, metric):
            scores = groups[setting, method]
            return np.array([np.mean([scores[f"{a}{i}"][metric] for a in "ab"]) for i in range(1, 7)])

        for k in LOSSES:
            scores = pairs(model, k)
            other = {"temporal": "cross_time", "repeat": "cross_repeat"}.get(k)
            yield dict(setting=setting, model=model, metric=k, n=sum(r["n"] for r in group.values()),
                       mean=scores.mean(), vs_native=(scores < pairs("native", k)).sum(),
                       vs_tape=(scores < pairs("tape", k)).sum(),
                       vs_cross=(scores < pairs(model, other)).sum() if other else None)


def measure(root):
    from robot import clutter_trial
    from spider import forage2d

    bank = sector_blocks.library(root / "exp297")
    events, pairs, donors, limits = [], [], [], []
    for walk, room, real, poses in replay.observed(root):
        np.testing.assert_array_equal(real, bank[walk])
        if (real < forage2d.WALL_NEAR).any():
            raise ValueError("real driver below its range limit")
        seeds = range(room.seed, room.seed + replay.DRAWS)
        tape, manifest = donor_tape(bank, walk, seeds, len(real))
        donors.extend(manifest)
        bursts = np.stack([clutter_trial.interference(i)[:len(real)] for i in seeds])
        for model, setting, native in replay.generate(room, poses):
            if model != "each":
                continue
            q = poses[setting]
            draws = forecasts(native, bursts, tape)
            inside = replay.coverage(q, room.bounds)
            use, _ = replay.opportunities(np.isfinite(q[:, 0]), inside, "near")
            rates = {}
            for method, x in draws.items():
                valid = x[:, use]
                below = (valid < forage2d.WALL_NEAR).sum()
                if not np.isfinite(valid).all() or method != "noise" and below:
                    raise ValueError("invalid simulated report")
                limits.append(dict(setting=setting, walk=walk, model=method, n=valid.size, below=below))
                rates[method] = {k: v.mean(axis=0) for k, v in replay.events(x).items()}
            events.extend(dict(setting=setting, **r) for r in replay.forecasts(walk, real, q, inside, rates))
            pairs.extend(transitions(walk, setting, q, real, draws))
        print(walk, len(real), "real frames checked", flush=True)
    replay.rates(events)
    return events, pairs, donors, limits


def verify(root, rows, walks, joint_walks):
    from robot import guard_report

    old = guard_report.read(root / "exp361/forecasts.tsv")
    for r, ref in zip(rows, old, strict=True):
        if any(str(v) != ref[k] for k, v in r.items() if k not in MODELS) or r["native"] != float(ref["each"]):
            raise ValueError("different exp361 forecast")
        if r["event"] in ("near", "repeat") and r["noise"] != r["bounded"]:
            raise ValueError("bounding changed a warning")
    counts = [sum(r["setting"] == replay.PRIMARY and r["event"] == e for r in rows) for e in ("blank", "repeat")]
    if counts != [93, 86 * 7]:
        raise ValueError("different nominal sample")
    repeats = {(r["setting"], r["walk"], r["model"]): r for r in walks
               if r["event"] == "repeat" and r["scope"] == "all" and r["model"] in MODELS}
    for r in joint_walks:
        ref = repeats.pop((r["setting"], r["walk"], r["model"]))
        if ref["n"] != 7 * r["n"] or abs(ref["brier"] - r["repeat"]) > 1e-12:
            raise ValueError("unmatched transition forecast")
    if repeats:
        raise ValueError("missing transition scores")


def main(root, out):
    leg_trial.controller(root / "exp297")
    from robot.mat_replay import write

    rows, pairs, donors, limits = measure(root)
    walks, scores = replay.score(rows, MODELS)
    joint_walks = list(by_walk(pairs))
    verify(root, rows, walks, joint_walks)
    means = list(summary(joint_walks))
    out.mkdir(parents=True, exist_ok=True)
    for name, data in (("forecasts", rows), ("walks", walks), ("summary", scores), ("transitions", pairs),
                       ("joint-walks", joint_walks), ("joint", means), ("donors", donors), ("limits", limits)):
        write(out / f"{name}.tsv", data)
    for r in means:
        if r["setting"] == replay.PRIMARY:
            print(r["model"], r["metric"], round(r["mean"], 6), "wins vs Native, Tape, crossed",
                  r["vs_native"], r["vs_tape"], r["vs_cross"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="runs, with exp297, exp317 and exp361")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    main(args.root, args.out)
