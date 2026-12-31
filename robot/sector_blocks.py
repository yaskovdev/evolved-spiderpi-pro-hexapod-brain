"""Exp362. Sample whole seven-sector reports on the decision clock, independently of the room."""
from functools import lru_cache

import numpy as np

from robot import leg_trial, region_trial

WIDTH = 4
STREAMS = ("native", "block", "shuffle", "max")


@lru_cache(maxsize=1)
def library(directory):
    from robot import guard_report, paired_report
    from spider import forage2d

    rows = iter(guard_report.read(directory / "sectors.tsv"))
    bank = {}
    for start in leg_trial.starts(directory):
        name = start["walk"]
        folder = directory / name
        _, log = paired_report.decisions(folder)
        raw = paired_report.events(folder / "ranges.jsonl")
        if len(log) < WIDTH or len(log) != int(start["decisions"]):
            raise ValueError(f"short or incomplete walk: {name}")
        for i, (decision, frame) in enumerate(zip(log, raw, strict=True), 1):
            if (not decision["frame_fresh"] or decision["frame"] != frame["frame"]
                    or abs(decision["time"] - i) >= .5):
                raise ValueError(f"stale or missing decision: {name} {i}")
            delivered = [next(rows) for _ in range(forage2d.WALL_RAYS)]
            for j, row in enumerate(delivered):
                if row["walk"] != name or float(row["time"]) != decision["time"] or int(row["sector"]) != j:
                    raise ValueError("misaligned sectors")
            np.testing.assert_array_equal([float(r["logged"]) for r in delivered], decision["walls"])
            np.testing.assert_array_equal(np.round(frame["walls"], 3), decision["walls"])
        x = np.array([r["walls"] for r in raw])
        if not np.all((0. <= x) & (x <= forage2d.WALL_REACH)):
            raise ValueError("invalid range")
        x.flags.writeable = False
        bank[name] = x
    if next(rows, None) is not None or sum(x.size for x in bank.values()) != 847:
        raise ValueError("incomplete donor library")
    return bank


def blocks(seed, bank, seconds=region_trial.SECONDS):
    if seconds <= 0 or seconds % WIDTH:
        raise ValueError("expected whole blocks")
    rng = np.random.default_rng([seed, 362])
    names = tuple(bank)
    for _ in range(seconds // WIDTH):
        walk = names[rng.integers(len(names))]
        first = int(rng.integers(len(bank[walk]) - WIDTH + 1))
        yield walk, first, rng.permutation(WIDTH)


@lru_cache(maxsize=64)
def sequences(directory, seed, seconds=region_trial.SECONDS):
    bank = library(directory)
    ordered, shuffled = [], []
    for name, first, order in blocks(seed, bank, seconds):
        part = bank[name][first:first + WIDTH]
        ordered.append(part)
        shuffled.append(part[order])
    result = dict(block=np.vstack(ordered), shuffle=np.vstack(shuffled))
    for rows in result.values():
        rows.flags.writeable = False
    return result


def inject(room, stream, reports):
    from spider import forage2d

    if stream not in STREAMS:
        raise ValueError(stream)
    capture = room.capture

    def deliver(t, frames):
        walls, seen, bearing, distance = capture(t, frames)
        if stream == "max":
            walls = np.full_like(walls, forage2d.WALL_REACH)
        elif stream != "native":
            walls = np.minimum(walls, reports[stream][t])
        return walls, seen, bearing, distance

    room.capture = deliver
