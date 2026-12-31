"""Exp420. Move one training post, keeping both occupied flanks and all sensor draws."""
import argparse
from functools import lru_cache, partial
import json
from pathlib import Path

import numpy as np

from robot import clutter_trial, lane_trial, leg_trial


@lru_cache(maxsize=64)
def placements(seed):
    start, rooms, mask, ghost, _, include = lane_trial.quartet(seed)
    if not include:
        raise ValueError("not a Loose training pair")
    loose = {k: v for k, v in rooms.items() if "-lane-" not in k}
    y = np.random.default_rng([seed, 420]).uniform(-.05, .05)
    changes = dict(shade=y, near=np.copysign(abs(y) + .06, y))
    layouts, gaps = {}, {}
    for name, offset in changes.items():
        for layout, posts in loose.items():
            sites = ((posts[0][0], offset), *posts[1:])
            layouts[name, layout] = sites
            gaps[name, layout] = lane_trial.clearances(start["dx"], sites)
    valid = all(a >= .38 and b >= .28 and c >= .14 for a, b, c in gaps.values())
    return start, layouts, mask, ghost, gaps, valid


def draw(seed, layout, *, name="shade"):
    start, layouts, mask, ghost, _, valid = placements(seed)
    if not valid or (name, layout) not in layouts:
        raise ValueError("ineligible training placement")
    return start, layouts[name, layout], mask, ghost


def pairs(keys):
    it = iter(keys)
    for a, b in zip(it, it, strict=True):
        condition, layout, seed = a
        if b != (condition, layout.replace("-", "-other-", 1), seed):
            raise ValueError("expected the two flanks of the same draw")
        yield a, b


def manifest(root):
    from robot import guard_report, region_report

    rows = guard_report.read(root / "exp404/loose/departures.tsv")
    departures = {region_report.key(r) for r in rows}
    if len(departures) != len(rows) or len(rows) != 1134:
        raise ValueError("changed Loose departures")
    for pair in pairs(lane_trial.keys(False)):
        both = departures.issuperset(pair)
        for condition, layout, seed in pair:
            start, layouts, mask, ghost, gaps, valid = placements(seed)
            row = dict(condition=condition, layout=layout, seed=seed, old=int((condition, layout, seed) in departures),
                       distance=start["dx"], mask="".join(map(str, mask.astype(int))), ghost=int(ghost),
                       valid=int(valid), include=int(valid and both))
            for name in ("shade", "near"):
                row[name] = json.dumps(layouts[name, layout], separators=(",", ":"))
                for key, value in zip(("start", "goal", "post"), gaps[name, layout], strict=True):
                    row[name + "_" + key] = value
            yield row


def schedule(root, out, *, create=False):
    from robot import guard_report, region_report
    from robot.mat_replay import write

    records = list(manifest(root))
    path = out / "placements.tsv"
    if create and not path.exists():
        out.mkdir(exist_ok=True, parents=True)
        write(path, records)
    for expected, row in zip(records, guard_report.read(path), strict=True):
        if {k: str(v) for k, v in expected.items()} != row:
            raise ValueError("changed training geometry or selection")
    keys = [region_report.key(r) for r in records if r["include"]]
    if len(records) != 1252 or len(set(keys)) != len(keys) or len(keys) != 930:
        raise ValueError("unexpected training draw count")
    return keys


def complete(keys, histories):
    return [key for pair in pairs(keys) if all(k in histories for k in pair) for key in pair]


def main(directory, out, workers, name):
    leg_trial.controller(directory)
    from robot import post_pair_report

    keys = schedule(directory.parent, out, create=name == "shade")
    if name == "near":
        keys = complete(keys, post_pair_report.load(out / "step/histories.npz"))
    sample = partial(draw, name=name)
    print(name, len(keys) // 2, "pairs", flush=True)
    clutter_trial.batches(directory, out / name, workers, keys, execute=partial(clutter_trial.run, sample=sample),
                          sample=sample)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297 alongside exp404")
    parser.add_argument("out", type=Path, help="exp420")
    parser.add_argument("name", choices=("shade", "near"))
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    main(args.directory, args.out, args.workers, args.name)
