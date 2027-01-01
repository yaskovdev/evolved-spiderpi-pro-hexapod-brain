"""Exp453. Reuse the exp452 lock only if the calibrated walks reproduce the training problem."""
import argparse
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import Path as ZipPath

import numpy as np

from robot import calibration_audit as audit, calibration_film, command_preview as study
from robot import command_preview_lock, command_preview_report as prior, leg_trial
from robot import post_ambiguity_report, query_deadline_report as archive, swept_count_report as menus
from robot import view_route_fixed, view_route_trial as trial
from robot.approach_deadline import BASES
from robot.approach_deadline_report import METRICS, endings, label, read

LOCK = "b2900fdb31ee7b753cbdaa6173d31f17e1065dc129dcd5ea383b814908b15eb5"
ARMS = (*BASES, *prior.SELECTED)
LABELS = tuple(label(clock, arm) for clock in menus.DEADLINES for arm in ARMS)


def require_same(old, new, fields):
    if old.keys() != new.keys():
        raise ValueError("different training population, refit before scoring")
    for key, row in old.items():
        if any(row[f] != new[key][f] for f in fields):
            raise ValueError(f"training data changed at {key}, refit before scoring")


def verify_lock(data, before, after, histories):
    old, x = audit.examples(before[0], before[1].copy())
    new, y = audit.examples(after[0], after[1].copy())
    require_same(old, new, ("schedule", "departure", "inputs"))
    require_same(x, y, audit.LABELS)
    lock = data / "exp452-fixed.zip"
    fixed, scores = menus.locked(lock, LOCK, 452, study.METHODS, study.choose)
    require_same(fixed, new, ("schedule", "departure", "inputs"))
    with archive.archive(data / "exp452.zip", calibration_film.FILMS) as z:
        choices = read([ZipPath(z, "exp452/main/routes.tsv")])
    require_same(fixed, choices, next(iter(fixed.values())).keys())
    with TemporaryDirectory() as tmp, archive.archive(lock, LOCK) as z:
        z.extractall(tmp)
        bank, _ = command_preview_lock.predictors(Path(tmp) / "exp452/model", scores)
    for key, (expected, lengths) in scores.items():
        room, layout, seed = key
        prefix = histories[room][new[key]["schedule"], layout, seed]
        if trial.fingerprint(prefix) != fixed[key]["inputs"]:
            raise ValueError("changed delivered history")
        inputs, costs = study.features(prefix)
        np.testing.assert_array_equal(costs, lengths)
        for method, forecast in zip(study.METHODS, expected, strict=True):
            np.testing.assert_array_equal(bank[seed][method](study.design(inputs, method)), forecast)
    print(len(scores), "identical menus,", len(y), "training paths, all forecasts reproduced", flush=True)
    return choices


def score(starts, extended, choices):
    groups = defaultdict(list)
    for key, case in starts.items():
        room, layout, _ = key
        stream = layout.split("-")[1]
        r = choices[key]
        batch, _ = endings(case, r, extended, key, prior.SELECTED)
        for name in LABELS:
            audit.events(batch[name])
        if r["inputs"]:
            groups["turn" if r["schedule"] == "turn" else "step", "all"].append(batch)
        for scope in ((stream, room), (stream, "all"), ("all", "all")):
            groups[scope].append(batch)
    if extended or starts.keys() != choices.keys():
        raise ValueError("unmatched continuation or choice")
    menus.by_room(groups)
    return groups


def paired(old, new, keys):
    changes, cases = [], []
    for name in LABELS:
        def index(groups):
            rows = (g[name] for g in groups["all", "all"])
            return {(r["room"], r["layout"], int(r["seed"])): r for r in rows}

        a, b = index(old), index(new)
        if a.keys() != keys or b.keys() != keys:
            raise ValueError("unpaired starts")
        changes.extend(audit.compare(name, a, b, ("arm", "digest", *audit.EVENTS)))
        for key, row in a.items():
            for field in ("arm", *audit.EVENTS):
                if row[field] != b[key][field]:
                    cases.append(dict(policy=name, room=key[0], layout=key[1], seed=key[2], field=field,
                                      old=row[field], new=b[key][field]))
    return changes, cases


def report(directory, data, corrected, continuations, out):
    from robot import blank_turn_trial, flank_report, guard_report, midpost_report, post_pair_report
    from robot.mat_replay import write

    starts, _ = post_ambiguity_report.load(data / "exp429.zip", data / "exp429-offers.zip")
    with archive.archive(data / "exp444.zip", archive.EXTENDED) as z:
        before = starts, read([ZipPath(z, "exp444/main/extended.tsv")], "request")
    after = view_route_fixed.collect(corrected, directory=directory, replay=True), read([continuations], "request")
    histories = {room: post_pair_report.load(corrected / f"{room}.npz") for room in trial.ROOMS}
    choices = verify_lock(data, before, after, histories)
    old, new = (score(*records, choices) for records in (before, after))
    with archive.archive(data / "exp452.zip", calibration_film.FILMS) as z:
        root = ZipPath(z, "exp452/main/")
        ignore = {r["arm"] for r in guard_report.read(root / "summary.tsv")} - set(LABELS)
        midpost_report.check_prior(root / "summary.tsv", old, METRICS, LABELS, ignore=ignore)
        original = guard_report.read(root / "walks.tsv")
        if [blank_turn_trial.strings(r) for r in menus.walks(old["all", "all"], prior.SELECTED)] != original:
            raise ValueError("did not reproduce the archived selections")
    changes, cases = paired(old, new, choices.keys())
    out.mkdir(parents=True, exist_ok=False)
    write(out / "effects.tsv", changes)
    if cases:
        write(out / "differences.tsv", cases)
    write(out / "summary.tsv", list(flank_report.totals(new, METRICS, arms=LABELS)))
    write(out / "walks.tsv", list(menus.walks(new["all", "all"], ARMS)))
    for r in changes:
        if r["field"] in audit.LABELS and r["changed"]:
            print(r["table"], r["field"], r["changed"])
    print(len(choices), "starts,", len(LABELS), "selector and clock combinations")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("corrected", type=Path)
    parser.add_argument("continuations", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    leg_trial.controller(args.directory)
    report(args.directory, args.data, args.corrected, args.continuations, args.out)
