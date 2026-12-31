"""Exp428. Freeze one schedule per held-out set of whole draws, before comparing policies."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from robot import blank_turn_report, early_branch_report, flank_trial, leg_trial, post_visibility
from robot import recheck_search_report, search_menu_prefix


def controls(offers):
    first = next((r for r in offers if r["reveal"]), None)
    if first is None:
        return dict(turn="turn", reveal="turn", hold="turn", retry="turn")
    delay = first["delay"]
    step = ("left" if first["reveal"] == 1 else "right") + str(delay)
    return dict(turn="turn", reveal="turn" if delay else step, hold=f"pause{delay}" if delay else step, retry=step)


def match(reference, actual):
    fields = (reference.keys() & actual.keys()) - {"arm", "audit", "route_tick", "change_tick"}
    path = reference.get("path")
    if path is None:
        route = "spinhold" if reference["arm"] == "reveal" else reference["arm"]
        path = route if reference["bend"] else ""
    audit = reference["audit"]
    if (any(reference[k] != actual[k] for k in fields) or actual["path"] != path
            or any(audit[k] != actual[k] for k in ("walking_ms", "lowering_ms"))
            or audit.get("digest", actual["digest"]) != actual["digest"]):
        raise ValueError(f"changed {reference['arm']} control: {actual['room']} {actual['layout']} {actual['seed']}")


def collect(directory, out):
    histories, menus = search_menu_prefix.locked(directory, out)
    from robot import region_report, search_menu

    sets = recheck_search_report.collect(directory, directory.parent / "exp427")
    saved = blank_turn_report.indexed(out / "returns.tsv")
    for (_, room), batch in sets.items():
        for g in batch:
            key = region_report.key(g["choice"])
            tag = early_branch_report.identity(g["choice"])
            offers = menus.pop(tag, [])
            if bool(offers) != bool(g["check"]["first_tick"]):
                raise ValueError("missing or spurious search")
            g["offers"] = offers
            g["history"] = histories[room].pop(key) if offers else None
            g["search"] = controls(offers)
            motions = g["motions"] = {}
            if not offers:
                motions["turn"] = g["gain"]
            else:
                for arm, tick in search_menu.available(offers).items():
                    row = saved.pop((room, *key, arm))
                    if (row["change_tick"] != str(tick or "") or bool(int(row["override"])) != bool(tick)
                            or any(row[k] != g["spinhold"][k] for k in ("heading", "distance", "masked", "ghost"))):
                        raise ValueError(f"wrong start, scheduled time or override: {tag} {arm}")
                    motions[arm] = blank_turn_report.score(row, row)
                for name, arm in g["search"].items():
                    match(g["gain" if name == "turn" else name + "-gain"], motions[arm])
            g["turn"] = motions["turn"]
    if menus or any(histories.values()) or saved:
        raise ValueError("unused prefix or unexpected motion")
    return sets


def pairs(sets):
    for (mode, room), batch in sets.items():
        stream = mode.removeprefix("both-")
        by_start = {(int(g["choice"]["seed"]), g["choice"]["layout"]): g for g in batch}
        if len(by_start) != len(batch) or len(batch) != 2 * len(flank_trial.SEEDS):
            raise ValueError("incomplete or duplicated flanks")
        for seed in flank_trial.SEEDS:
            yield mode, room, seed, tuple(by_start[seed, f"{side}-{stream}"] for side in ("left", "right"))


def execute(case, schedule):
    return case["motions"].get(schedule, case["motions"]["turn"])


def score(pair, schedule):
    rows = [execute(g, schedule) for g in pair]
    clean = sum(int(r["clean"]) for r in rows)
    return int(clean == 2), -sum(int(r["touch"]) for r in rows), clean, -sum(
        round(1000 * float(r["contact_s"])) for r in rows)


def fit(draws, training, schedules):
    if len(set(training)) != len(training):
        raise ValueError("a draw counted twice")
    scores = np.zeros((len(schedules), 4), dtype=np.int64)
    for seed in training:
        for pair in draws[seed]:
            scores += [score(pair, s) for s in schedules]
    return schedules[max(range(len(scores)), key=lambda i: tuple(scores[i]))]


def rows(sets):
    from robot import search_menu

    draws = defaultdict(list)
    for _, _, seed, pair in pairs(sets):
        draws[seed].append(pair)
    cells = {(f"both-{s}", room) for s in flank_trial.STREAMS for room in post_visibility.ROOMS}
    if sets.keys() != cells or set(draws) != set(flank_trial.SEEDS):
        raise ValueError("incomplete experiment")
    shuffled = np.random.default_rng(428).permutation(sorted(draws))
    for fold, held in enumerate(np.split(shuffled, 8)):
        training = sorted(set(draws) - set(held))
        if len(training) != 112 or len(held) != 16:
            raise ValueError("wrong split")
        chosen = fit(draws, training, search_menu.FIXED)
        yield dict(fold=fold, held=",".join(map(str, held)), schedule=chosen)


def frozen(sets, out, *, verify=True):
    from robot import guard_report
    from robot.mat_replay import write

    table = out / "fixed.tsv"
    choices = list(rows(sets))
    if verify:
        for r, saved in zip(choices, guard_report.read(table), strict=True):
            if {k: str(v) for k, v in r.items()} != saved:
                raise ValueError("changed fold or schedule")
    else:
        if table.exists():
            raise FileExistsError(table)
        write(table, choices)
    return {int(s): (r["fold"], r["schedule"]) for r in choices for s in r["held"].split(",")}


def audit(out, result):
    """Independent rank from the raw paired walks. Non-blank pairs add the same constant to every option."""
    from robot import guard_report

    names = ["turn", *(f"{side}{d}" for d in range(6) for side in ("left", "right"))]
    raw = defaultdict(dict)
    for r in guard_report.read(out / "returns.tsv"):
        side, stream = r["layout"].split("-")
        key = int(r["seed"]), r["room"], stream
        raw[key][side, r["arm"]] = int(r["clean"]), int(r["touch"]), round(float(r["contact_s"]) * 1000)
    draws = np.array(sorted(flank_trial.SEEDS))
    np.random.default_rng(428).shuffle(draws)
    for i, held in enumerate(draws.reshape(8, 16)):
        ranking = []
        for name in names:
            both = touches = clean = ms = 0
            for (seed, _, _), paths in raw.items():
                if seed in held:
                    continue
                left, right = (paths.get((s, name), paths[s, "turn"]) for s in ("left", "right"))
                both += left[0] * right[0]
                touches += left[1] + right[1]
                clean += left[0] + right[0]
                ms += left[2] + right[2]
            ranking.append((-both, touches, -clean, ms))
        best = names[ranking.index(min(ranking))]
        if any(result[s] != (i, best) for s in held):
            raise ValueError("independent ranking disagrees with frozen schedule")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    study = collect(args.directory, args.out)
    result = frozen(study, args.out, verify=args.verify)
    if args.verify:
        audit(args.out, result)
    print(len(result), "draws assigned before scoring")
