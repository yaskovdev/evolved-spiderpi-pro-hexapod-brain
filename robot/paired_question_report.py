"""Exp430. Keep complete draws, including both flanks and both sensor streams, together."""
import argparse
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

from robot import blank_turn_report, flank_report, leg_trial, paired_question_trial as trial


def check_decision(row, rule, checks, answers, *, features=None):
    from robot import paired_question as policy, rank_routes, search_menu, search_menu_fixed

    available = search_menu.available(checks)
    schedule = search_menu_fixed.controls(checks).get(rule.search, rule.search)
    if schedule not in available:
        schedule = "turn"
    tick = available[schedule]
    side = search_menu.SCHEDULES[schedule][1]
    if (row["schedule"] != schedule or row["tick"] != str(tick or "")
            or row["side"] != (str(side) if side else "") or bool(int(row["override"])) != bool(tick)):
        raise ValueError("different search or veto")
    departed = bool(row["bend"])
    if any(bool(row[k]) != departed for k in ("path", "request", "inputs", "leave")):
        raise ValueError("missing or spurious departure")
    if row["answer"] not in (("0", "1") if departed and rule.question else ("",)):
        raise ValueError("missing or spurious answer")
    if departed:
        if features is None:
            request = rule.no if row["answer"] == "0" else rule.yes
        else:
            answer, request = rule.decide(features)
            if row["answer"] != ("" if answer is None else str(int(answer))):
                raise ValueError("wrong answer for the delivered features")
        if (row["request"] != request or row["path"] not in rank_routes.MENU
                or request != "gain" and row["path"] != request):
            raise ValueError("wrong branch or route")
        key = rule, row["inputs"]
        value = row["answer"], row["request"], row["path"]
        if answers.setdefault(key, value) != value:
            raise ValueError("different decisions on identical histories")


def collect(directory, out, seeds, *, filename="rules.tsv", load=trial.policies, check=check_decision,
            rooms=trial.prior.ROOMS):
    trial.flank_audit.donors(directory, out, False, seeds=seeds)
    policies = load(out / filename)
    saved = blank_turn_report.indexed(out / "returns.tsv")
    cases, answers = {}, {}
    for room, key, base, checks, _ in trial.view_route_walk.survey(out, seeds, rooms=rooms):
        group = cases[room, key[1], key[2]] = dict(offers=checks)
        reference = base["spinhold"]
        motions = {("turn", "spinhold" if reference["bend"] else ""): reference["digest"]}
        histories = {}
        for name, rule in policies.items():
            row = saved.pop((room, *key, name))
            check(row, rule, checks, answers)
            action = row["schedule"], row["path"]
            if (motions.setdefault(action, row["digest"]) != row["digest"]
                    or histories.setdefault(action[0], row["inputs"]) != row["inputs"]):
                raise ValueError("different histories or motions for the same actions")
            base[name] = row
        for name, row in base.items():
            if any(row[k] != reference[k] for k in ("walk", "heading", "distance", "masked", "offset", "ghost")):
                raise ValueError("unpaired start")
            group[name] = blank_turn_report.score(row, row)
    if saved:
        raise ValueError("extra trial motion")
    return cases


def merge(directory, out, shards, seeds, *, filename="rules.tsv", audit=collect):
    from robot import guard_report
    from robot.mat_replay import write

    lock = (out / filename).read_bytes()
    tables = {k: [] for k in ("blocks", "offers", "controls", "returns")}
    claimed = set()
    for shard in shards:
        if (shard / filename).read_bytes() != lock:
            raise ValueError("changed rule on shard")
        draws = sorted({int(r["seed"]) for r in guard_report.read(shard / "controls.tsv")})
        if not draws or claimed.intersection(draws) or not set(draws).issubset(seeds):
            raise ValueError("duplicate, split or unexpected draw")
        claimed.update(draws)
        audit(directory, shard, draws)
        for name, rows in tables.items():
            path = shard / f"{name}.tsv"
            if name != "offers" or path.exists():
                rows.extend(guard_report.read(path))
    if claimed != set(seeds):
        raise ValueError("missing draw")
    for name, rows in tables.items():
        if rows:
            write(out / f"{name}.tsv", sorted(rows, key=lambda r: int(r["seed"])))


def together(left, right):
    pair = flank_report.together(left, right)
    pair.update(departures=None, same=None, split=None)
    if "answer" in left:
        both = bool(left["inputs"] and right["inputs"])
        same = both and left["inputs"] == right["inputs"]
        split = both and left["answer"] != right["answer"]
        if same and (split or left["path"] != right["path"]):
            raise ValueError("different decisions on identical flanks")
        pair.update(departures=int(both), same=int(same), split=int(split))
    return pair


def groups(cases, seeds, arms, *, rooms=trial.prior.ROOMS):
    groups, pairs, details = defaultdict(list), defaultdict(list), []
    for room in rooms:
        for stream in trial.prior.gate.STREAMS:
            for seed in seeds:
                left, right = (cases[room, f"{side}-{stream}", seed] for side in trial.prior.FLANKS)
                pair = {a: together(left[a], right[a]) for a in arms}
                for cell in ((stream, room), ("all", "all")):
                    groups[cell].extend((left, right))
                    pairs[cell].append(pair)
                for a in arms:
                    details.append(dict(room=room, stream=stream, arm=a, **pair[a]))
    return groups, pairs, details


def changes(batch, pairs, base, arm="pair"):
    counts = blank_turn_report.transitions(batch, arm, base)
    for g in batch:
        a, b = g[base], g[arm]
        counts["motion"] += a["digest"] != b["digest"]
        if "path" in a:
            counts["search"] += a["schedule"] != b["schedule"]
            counts["route"] += bool(a["path"] and b["path"] and a["path"] != b["path"])
    for g in pairs:
        delta = g[arm]["two_clean"] - g[base]["two_clean"]
        counts["gained_pairs"] += delta > 0
        counts["lost_pairs"] += delta < 0
    return dict(counts, search=counts.get("search"), route=counts.get("route"))


def report(directory, out, lock, *, pilot=False, shards=None):
    leg_trial.controller(directory)
    with ZipFile(lock) as archive:
        if (out / "rules.tsv").read_bytes() != archive.read("exp430/rules.tsv"):
            raise ValueError("different from published rules")
    seeds = trial.PILOT if pilot else trial.SEEDS
    if shards:
        merge(directory, out, shards, seeds)
    cases = collect(directory, out, seeds)
    tested = trial.policies(out / "rules.tsv")
    summarize(out, cases, seeds, tested, "pair", 430, pilot)


def summarize(out, cases, seeds, tested, primary, seed, pilot, *, rooms=trial.prior.ROOMS):
    from robot import width_pair_report
    from robot.mat_replay import write

    arms = (*blank_turn_report.BASES, *tested)
    sets, pairs, details = groups(cases, seeds, arms, rooms=rooms)
    contrasts = [(primary, a) for a in arms if a != primary]
    write(out / "summary.tsv", list(flank_report.totals(sets, blank_turn_report.METRICS, arms=arms)))
    write(out / "pairs.tsv", details)
    write(out / "paired.tsv", list(flank_report.totals(pairs, flank_report.PAIRED, arms=arms)))
    write(out / "changes.tsv", [dict(stream=s, room=r, base=b, **changes(batch, pairs[s, r], b, primary))
                                for (s, r), batch in sets.items() for _, b in contrasts])
    if not pilot:
        for name, data, metrics in (("intervals", sets, blank_turn_report.METRICS),
                                    ("pair-intervals", pairs, flank_report.PAIRED)):
            write(out / f"{name}.tsv", list(width_pair_report.intervals(data, seed=seed, contrasts=contrasts,
                                                                       metrics=metrics)))
    print(len(cases), "starts per policy,", len(arms), "policies,", len(seeds), "whole draws")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--shards", nargs="+", type=Path)
    args = parser.parse_args()
    report(args.directory, args.out, args.lock, pilot=args.pilot, shards=args.shards)
