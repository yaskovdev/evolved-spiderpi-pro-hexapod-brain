"""Exp362. Four streams on the same two enclosures and six-leg starts."""
import argparse
from functools import partial
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from robot import enclosure_trial, frozen_sweep_trial as prior, leg_trial, mirror_trial, omit_trial, sector_blocks

FIRST, COUNT = 3620000, 192
ROOMS = ("near", "large")
PILOT = ((3580033, "both", "near"), (3580074, "mixed", "near"), (3580143, "both", "large"))


def layout(seed, size, stream):
    if size not in ROOMS or stream not in sector_blocks.STREAMS:
        raise ValueError((size, stream))
    if FIRST <= seed < FIRST + COUNT:
        shape = prior.layout(prior.FIRST + seed - FIRST, False)
    elif seed in {p[0] for p in PILOT}:
        shape = prior.layout(prior.FIRST + seed - enclosure_trial.FIRST, False)
    else:
        raise ValueError(seed)
    return f"{shape}-{size}-{stream}"


def keys():
    for seed, mode, room, stream in product(range(FIRST, FIRST + COUNT), omit_trial.MODES, ROOMS,
                                            sector_blocks.STREAMS):
        yield f"view-mid-{mode}", layout(seed, room, stream), seed


def draw(seed, name):
    if name != layout(seed, *name.split("-")[2:]):
        raise ValueError((seed, name))
    return enclosure_trial.placement(seed, name)


def scene(key, *, directory):
    _, name, seed = key
    room = enclosure_trial.scene(key, sample=draw)
    sector_blocks.inject(room, name.split("-")[-1], sector_blocks.sequences(directory, seed))
    return room


def run(job):
    return prior.run(job, make_scene=partial(scene, directory=job[0]), body_type=enclosure_trial.sounder)


def manifest(directory):
    bank = sector_blocks.library(directory)
    for seed in range(FIRST, FIRST + COUNT):
        for j, (walk, first, order) in enumerate(sector_blocks.blocks(seed, bank)):
            yield dict(seed=seed, block=j + 1, walk=walk, first=first + 1, order="".join(map(str, order + 1)))


def pilot(directory, out):
    from robot import frozen_sweep, guard_report, region_report
    from robot.mat_replay import write

    old = directory.parent / "exp358"
    expected = {(*region_report.key(r), r["arm"]): r for r in guard_report.read(old / "returns.tsv")}
    train = frozen_sweep.training(directory.parent / "exp354", directory.parent / "exp355")
    with np.load(old / "training.npz") as z:
        for k, data in train.items():
            np.testing.assert_array_equal(data, z[k])
    path = out / "training.npz"
    np.savez_compressed(path, **train)
    results = []
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for seed, mode, room in PILOT:
            k = f"view-mid-{mode}", layout(seed, room, "native"), seed
            ref = k[0], enclosure_trial.layout(seed, room + "-echo"), seed
            write(folder / "returns.tsv", run((directory, folder, path, k)))
            for r in guard_report.read(folder / "returns.tsv"):
                if dict(r, layout=ref[1]) != expected[*ref, r["arm"]]:
                    raise ValueError(f"changed native result: {k}")
                results.append(r)
            with np.load(old / mirror_trial.filename(ref)) as a, np.load(folder / mirror_trial.filename(k)) as b:
                if set(a.files) != set(b.files):
                    raise ValueError(f"different native traces: {k}")
                for field in a.files:
                    np.testing.assert_array_equal(a[field], b[field], err_msg=f"{k} {field}")
    if not any(r["new_goal"] for r in results):
        raise ValueError("no second route in pilot")
    write(out / "blocks.tsv", list(manifest(directory)))
    write(out / "pilot.tsv", results)
    print(len(results), "native motions reproduced")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297, alongside exp354, exp355 and exp358")
    parser.add_argument("out", type=Path)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    leg_trial.controller(args.directory)
    if args.pilot:
        args.out.mkdir(parents=True, exist_ok=False)
        pilot(args.directory, args.out)
    else:
        from robot import guard_report

        if (args.out / "returns.tsv").exists() or any(args.out.glob("view-*.npz")):
            raise ValueError("existing trial motions")
        if guard_report.read(args.out / "blocks.tsv") != [{k: str(v) for k, v in r.items()}
                                                           for r in manifest(args.directory)]:
            raise ValueError("different sector schedule")
        prior.main(args.directory, args.out, args.workers, False, schedule=keys, execute=run)
