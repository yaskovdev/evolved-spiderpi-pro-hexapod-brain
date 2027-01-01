"""Exp453. Compare the two complete six-leg records before choosing a path on either."""
import argparse
from pathlib import Path
from zipfile import Path as ZipPath

import numpy as np

from robot import approach_deadline as study, approach_deadline_report as clocks, leg_trial
from robot import post_ambiguity_report as original, query_deadline_report as archive, view_route_fixed
from robot import view_route_trial as trial

LABELS = ("touch", "hit", "clean", "any_load")
EVENTS = (*LABELS, "contact_s", "first_s", "part", "obstacle", "stop", "seconds", "walking_ms", "lowering_ms",
          "loaded", "mat_cm", "overlap_cm")
CHANNELS = ("odometry", "yaw", "echo", "camera", "target", "command")


def compare(name, old, new, fields, *, arrays=False):
    common = old.keys() & new.keys()
    counts = dict(table=name, before=len(old), after=len(new), missing=len(old) - len(common),
                  added=len(new) - len(common), paired=len(common))
    for field in fields:
        pairs = ((old[k][field], new[k][field]) for k in common)
        if arrays:
            changed = sum(not np.array_equal(x, y, equal_nan=True) for x, y in pairs)
        else:
            changed = sum(x != y for x, y in pairs)
        yield dict(**counts, field=field, changed=changed)


def delivered(starts, histories):
    records = {}
    for (room, layout, seed), case in starts.items():
        for schedule, menu in case["menus"].items():
            row = menu["spinhold"]
            if not row["departure"]:
                continue
            history = histories[room].pop((schedule, layout, seed))
            signals, views, commands = history
            if len(commands) != int(row["departure"]) or trial.fingerprint(history) != row["inputs"]:
                raise ValueError("different delivered history")
            records[room, layout, seed, schedule] = dict(odometry=signals[:, :2], yaw=signals[:, 2], echo=signals[:, 3],
                                                         camera=views[:, :11], target=views[:, 11:13], command=commands)
    if any(histories.values()):
        raise ValueError("unmatched delivered history")
    return records


def events(row):
    touch = int(bool(row["obstacle"]))
    hit = int(row["stop"] == "rest" and float(row["loaded"]) >= .5)
    load = int(row["walking_ms"]) + int(row["lowering_ms"]) > 0
    if ((touch, hit, hit * (1 - touch)) != tuple(int(row[m]) for m in LABELS[:3])
            or touch != (float(row["contact_s"]) > 0.) or touch != bool(row["first_s"]) or hit and not load
            or row["arm"] == "still" and (touch or load)):
        raise ValueError("inconsistent contact or landing")
    return dict(row, any_load=int(load))


def physical(table):
    return {key: events(row) for key, row in table.items()}


def raw(data, corrected, continuations):
    with archive.archive(data / "exp429.zip", original.STUDY) as z:
        base = ZipPath(z, "exp429/main/")
        if (base / "blocks.tsv").read_bytes() != (corrected / "blocks.tsv").read_bytes():
            raise ValueError("different donor blocks")
        for table, keys, fields in (
                ("offers", ("delay",), ("prefix", "tick", "yaw", "left", "right", "reveal", "turn")),
                ("controls", ("arm",), ("digest", "confirmed", "mark_tick", *EVENTS)),
                ("returns", ("schedule", "arm"), ("digest", "inputs", "departure", "gain", *EVENTS))):
            old, new = (clocks.read([root / f"{table}.tsv"], *keys) for root in (base, corrected))
            if table != "offers":
                old, new = physical(old), physical(new)
            yield from compare(table, old, new, fields)
            if table == "returns":
                # Count a search once, not once per offset offered after it.
                searches = [{k[:-1]: r for k, r in t.items() if k[-1] == "spinhold"} for t in (old, new)]
                yield from compare("searches", *searches, ("inputs", "tick", "departure", "gain"))
    with archive.archive(data / "exp444.zip", archive.EXTENDED) as z:
        old = clocks.read([ZipPath(z, "exp444/main/extended.tsv")], "request")
    yield from compare("extended", physical(old), physical(continuations), ("prefix", "digest", *EVENTS))


def examples(starts, extended):
    from robot import body_query

    histories, labels = {}, {}
    for key, case in starts.items():
        ref = case["retry"]
        histories[key] = ref
        outcomes = {a: clocks.alternatives(r, extended.pop((*key, a), None))["finish"]
                    for a, r in study.requests(case)}
        if ref["departure"]:
            for path in body_query.ROUTES:
                request = f"{ref['schedule']}:{path}"
                labels[*key, request] = outcomes[request]
    if extended:
        raise ValueError("unmatched continuation")
    return histories, labels


def audit(directory, data, corrected, shards, out):
    from robot import post_pair_report
    from robot.mat_replay import write

    new = view_route_fixed.collect(corrected, directory=directory, replay=True)
    extended = clocks.read(shards, "request")
    records = list(extended.values())
    changes = list(raw(data, corrected, extended))
    before, histories = original.load(data / "exp429.zip", data / "exp429-offers.zip")
    current = {room: post_pair_report.load(corrected / f"{room}.npz") for room in trial.ROOMS}
    changes.extend(compare("delivered", delivered(before, histories), delivered(new, current), CHANNELS, arrays=True))
    with archive.archive(data / "exp444.zip", archive.EXTENDED) as z:
        old = clocks.read([ZipPath(z, "exp444/main/extended.tsv")], "request")
    a, x = examples(before, old)
    b, y = examples(new, extended)
    changes.extend(compare("retry", a, b, ("schedule", "inputs", "departure", "arm")))
    changes.extend(compare("training", x, y, EVENTS))
    out.mkdir(parents=True, exist_ok=False)
    write(out / "extended.tsv", records)
    write(out / "changes.tsv", changes)
    for r in changes:
        if r["added"] or r["missing"] or r["changed"]:
            print(r["table"], r["field"], "missing", r["missing"], "added", r["added"], "changed", r["changed"])
    print(len(b), "starts,", len(y), "training paths,", len(records), "continuations")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("data", type=Path, help="archived exp429, exp429-offers and exp444")
    parser.add_argument("corrected", type=Path, help="merged survey and approaches with the recorded map")
    parser.add_argument("out", type=Path)
    parser.add_argument("shards", nargs="+", type=Path, help="corrected extended.tsv files")
    args = parser.parse_args()
    leg_trial.controller(args.directory)
    audit(args.directory, args.data, args.corrected, args.shards, args.out)
