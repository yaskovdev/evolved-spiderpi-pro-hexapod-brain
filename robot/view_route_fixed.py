"""Exp429. Lock a constant search and approach outside each held-out group of draws."""
import argparse
from collections import defaultdict
import csv
from itertools import product
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from robot import blank_turn_report as prior, blank_turn_trial, leg_trial, search_menu_fixed as previous
from robot import view_route_trial as trial, view_route_walk as walk


def check_survey(out, survey):
    from robot import guard_report

    with ZipFile(survey) as archive:
        for name in ("blocks.tsv", "offers.tsv"):
            if (out / name).read_bytes() != archive.read(f"exp429/{name}"):
                raise ValueError(f"changed survey: {name}")
        controls = guard_report.read(out / "controls.tsv")
        locked = csv.DictReader(archive.read("exp429/digests.tsv").decode().splitlines(), delimiter="\t")
        fields = ("room", "condition", "layout", "seed", "arm", "digest")
        for row, expected in zip(controls, locked, strict=True):
            if {k: row[k] for k in fields} != expected:
                raise ValueError("control differs from the locked survey")


def merge(directory, out, shards):
    from robot import flank_audit, guard_report, post_pair_report
    from robot.mat_replay import write

    tables = {name: [] for name in ("blocks", "controls", "offers", "returns")}
    inputs = {room: {} for room in trial.ROOMS}
    claimed = set()
    for shard in shards:
        rows = guard_report.read(shard / "controls.tsv")
        seeds = sorted({int(r["seed"]) for r in rows})
        if not seeds or claimed.intersection(seeds) or not set(seeds).issubset(trial.SEEDS):
            raise ValueError("duplicate, split or unregistered draw")
        claimed.update(seeds)
        flank_audit.donors(directory, shard, False, seeds=seeds)
        list(walk.survey(shard, seeds))
        for name, table in tables.items():
            path = shard / f"{name}.tsv"
            if name == "offers" and not path.exists():
                continue
            part = rows if name == "controls" else guard_report.read(path)
            if any(int(r["seed"]) not in seeds for r in part):
                raise ValueError("motion outside its shard")
            table.extend(part)
        for room, records in inputs.items():
            path = shard / f"{room}.npz"
            if path.exists():
                batch = post_pair_report.load(path)
                if any(k[2] not in seeds for k in batch):
                    raise ValueError("departure outside its shard")
                records.update(batch)
    if claimed != set(trial.SEEDS):
        raise ValueError("missing draws")
    out.mkdir(parents=True, exist_ok=False)
    for name, table in tables.items():
        write(out / f"{name}.tsv", sorted(table, key=lambda r: int(r["seed"])))
    for room, records in inputs.items():
        post_pair_report.save(out / f"{room}.npz", records)


def group(rows, checks, base, schedules):
    from robot import rank_routes, search_menu, view_route

    menus = {}
    ref = base["spinhold"]
    for schedule, tick in schedules.items():
        menu = menus[schedule] = rows.pop(schedule)
        original = menu["spinhold"]
        if schedule == "turn" and original["digest"] != ref["digest"]:
            raise ValueError("changed Turn control")
        gain = original["gain"]
        if not original["bend"]:
            expected = {"spinhold"}
        elif search_menu.SCHEDULES[schedule][1] == 0:
            expected = {"spinhold", gain}
        else:
            expected = set(rank_routes.MENU)
        if (menu.keys() != expected or bool(original["bend"]) != bool(gain)
                or gain and gain not in rank_routes.MENU):
            raise ValueError("missing approach or extra walk")
        for r in menu.values():
            if (r["tick"] != str(tick or "") or bool(int(r["override"])) != bool(tick)
                    or bool(r["bend"]) != bool(r["inputs"]) or bool(r["inputs"]) != bool(r["departure"])
                    or any(r[k] != ref[k] for k in ("walk", "heading", "distance", "masked", "ghost", "offset"))
                    or any(r[k] != original[k] for k in ("mark_tick", "goal", "inputs", "gain", "departure",
                                                         "override", "during"))):
                raise ValueError("changed start, search or departure")
    if rows:
        raise ValueError("unoffered search")
    case = {arm: prior.score(row, row) for arm, row in base.items()}
    for name, schedule in previous.controls(checks).items():
        case[name] = view_route.execution(menus, bool(checks), schedule, "gain")
    return dict(case, menus=menus, offers=checks)


def collect(out, seeds=trial.SEEDS, *, replay=False, directory=None):
    from robot import gain_choices, guard_report, post_pair_report, rank_routes, recheck_trial, region_report

    saved = defaultdict(lambda: defaultdict(dict))
    for row in guard_report.read(out / "returns.tsv"):
        menu = saved[row["room"], region_report.key(row)][row["schedule"]]
        if row["arm"] in menu:
            raise ValueError("duplicate motion")
        menu[row["arm"]] = prior.score(row, row)
    if replay:
        predict = recheck_trial.models(directory.parent)
        histories = {room: post_pair_report.load(out / f"{room}.npz") for room in trial.ROOMS}
    starts = {}
    for room, key, base, checks, schedules in walk.survey(out, seeds):
        g = group(saved.pop((room, key)), checks, base, schedules)
        starts[room, key[1], key[2]] = g
        if replay:
            for name, menu in g["menus"].items():
                ref = menu["spinhold"]
                if ref["inputs"]:
                    h = histories[room].pop((name, key[1], key[2]))
                    scan = rank_routes.replay(h)
                    if (trial.fingerprint(h) != ref["inputs"] or len(h[2]) != int(ref["departure"])
                            or scan.goal != int(ref["goal"]) or scan.original != float(ref["bend"])
                            or gain_choices.compare(*predict(scan.inputs))["gain"] != ref["gain"]):
                        raise ValueError("could not reproduce the Gain choice")
    if saved or replay and any(histories.values()):
        raise ValueError("unmatched start or departure")
    return starts


def pairs(starts):
    for seed, room, stream in product(trial.SEEDS, trial.ROOMS, trial.gate.STREAMS):
        yield seed, room, stream, tuple(starts[room, f"{side}-{stream}", seed] for side in trial.FLANKS)


def folds():
    shuffled = np.random.default_rng(429).permutation(list(trial.SEEDS))
    for fold, held in enumerate(np.split(shuffled, 8)):
        yield fold, list(map(int, held)), sorted(set(trial.SEEDS) - set(held))


def candidates():
    from robot import search_menu, view_route

    return tuple(product(search_menu.FIXED, view_route.ROUTES))


def alternatives(g, actions):
    from robot import view_route

    motions = {"turn": g["turn"]}
    for action in actions:
        motions[action] = view_route.execution(g["menus"], bool(g["offers"]), *action)
    return dict(motions=motions)


def choices(starts):
    actions = candidates()
    draws = defaultdict(list)
    for seed, _, _, pair in pairs(starts):
        draws[seed].append([alternatives(g, actions) for g in pair])
    for fold, held, training in folds():
        schedule, route = previous.fit(draws, training, actions)
        yield dict(fold=fold, held=",".join(map(str, held)), schedule=schedule, route=route)


def audit(out, frozen):
    """Re-rank from raw rolls, without the policy's fallback code, paired table or split."""
    from robot import early_routes, guard_report

    def key(r):
        return int(r["seed"]), r["room"], r["layout"]

    blank = {key(r) for r in guard_report.read(out / "offers.tsv")}
    raw = defaultdict(lambda: defaultdict(dict))
    for r in guard_report.read(out / "returns.tsv"):
        raw[key(r)][r["schedule"]][r["arm"]] = r
    schedules = ["turn", *(f"{side}{d}" for d in range(6) for side in ("left", "right"))]
    actions = list(product(schedules, ("gain", *early_routes.PATHS)))
    scores = np.zeros((len(trial.SEEDS), len(actions), 4), dtype=np.int64)
    for i, seed in enumerate(trial.SEEDS):
        for room, stream in product(trial.ROOMS, trial.gate.STREAMS):
            clean = []
            for side in trial.FLANKS:
                tag = seed, room, f"{side}-{stream}"
                searches = raw[tag]
                results = []
                for schedule, route in actions:
                    if tag not in blank:
                        schedule, route = "turn", "gain"
                    menu = searches.get(schedule, searches["turn"])
                    gain = menu["spinhold"]["gain"]
                    chosen = gain if route == "gain" else route
                    r = menu[chosen if gain else "spinhold"]
                    results.append((int(r["touch"]), -int(r["clean"]), round(1000 * float(r["contact_s"]))))
                scores[i, :, 1:] += results
                clean.append(np.asarray(results)[:, 1])
            scores[i, :, 0] -= clean[0] * clean[1]
    indices = np.arange(len(trial.SEEDS))
    np.random.default_rng(429).shuffle(indices)
    for fold, held in enumerate(indices.reshape(8, -1)):
        ranking = np.delete(scores, held, axis=0).sum(axis=0)
        best = actions[np.lexsort(ranking.T[::-1])[0]]
        if any(frozen[trial.SEEDS[j]] != (fold, *best) for j in held):
            raise ValueError("independent ranking disagrees with held-out choice")


def freeze(starts, out, *, verify):
    from robot import guard_report
    from robot.mat_replay import write

    path = out / "fixed.tsv"
    records = list(choices(starts))
    frozen = {int(s): (r["fold"], r["schedule"], r["route"]) for r in records for s in r["held"].split(",")}
    audit(out, frozen)
    if verify:
        if [blank_turn_trial.strings(r) for r in records] != guard_report.read(path):
            raise ValueError("changed Constant choice")
    else:
        if path.exists():
            raise FileExistsError(path)
        write(path, records)
    return frozen


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--survey", type=Path, required=True, help="exp429-offers.zip published before the walks")
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--verify", action="store_true")
    options.add_argument("--shards", nargs="+", type=Path)
    args = parser.parse_args()
    leg_trial.controller(args.directory)
    if args.shards:
        merge(args.directory, args.out, args.shards)
    check_survey(args.out, args.survey)
    cases = collect(args.out, replay=True, directory=args.directory)
    frozen = freeze(cases, args.out, verify=args.verify)
    print(len(frozen), "draws,", len(cases), "starts, held-out choices checked")
