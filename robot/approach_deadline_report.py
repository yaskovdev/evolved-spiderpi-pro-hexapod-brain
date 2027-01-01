"""Exp444. Apply the grant only to a complete, matched walk after the old deadline."""
import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from zipfile import Path as ZipPath, ZipFile

from robot import approach_deadline as study, blank_turn_report, first_path_report as prior
from robot import flank_report, leg_trial, path_maps_report, post_ambiguity_report

REFERENCE = "8b6d9c1ddd1d680fbc56623e083ba5b6a470049a479d787fac4fce08d149bd99"
CLOCKS = ("short", "finish", "late")
SURVEYS = tuple(prior.study.label(rule, error) for error in (0, -10, 10) for rule in prior.study.RULES)
SELECTIONS = ("retry", "many", "points", "straight", *SURVEYS)
ARMS = (*study.BASES, *SELECTIONS)
METRICS = (*prior.METRICS, "seconds")


def label(clock, arm):
    return arm if clock == "short" else f"{clock}_{arm}"


def read(paths, *fields):
    from robot import guard_report

    rows = {}
    for path in paths:
        for r in guard_report.read(path):
            key = r["room"], r["layout"], int(r["seed"]), *(r[k] for k in fields)
            if key in rows:
                raise ValueError(f"overlapping shards: {key}")
            rows[key] = r
    return rows


def alternatives(old, extra):
    if study.needed(old) != (extra is not None):
        raise ValueError("missing or unsolicited continuation")
    if extra is None:
        return dict.fromkeys(CLOCKS, old)
    if (extra["original"] != old["digest"] or not extra["prefix"]
            or any(old[k] != extra[k] for k in ("room", "layout", "seed", "arm", "mark_tick", "confirmed"))
            or not study.SHORT <= float(extra["seconds"]) <= study.LONG
            or (extra["stop"] in ("timeout", "still") and float(extra["seconds"]) != study.LONG)):
        raise ValueError("changed original walk or incorrect stop time")
    finish = blank_turn_report.score(extra, extra)
    late = old["stop"] == "still" or study.allowed("late", old["mark_tick"])
    return dict(short=old, finish=finish, late=finish if late else old)


def endings(case, choices, extended, key, selections):
    from robot import early_routes

    ref = case["retry"]
    schedule = ref["schedule"]
    if (choices["schedule"] != schedule or choices["inputs"] != ref["inputs"] or
            choices["retry"] != (ref["arm"] if ref["departure"] else "")):
        raise ValueError("changed search or Retry choice")
    walks = {a: alternatives(row, extended.pop((*key, a), None)) for a, row in study.requests(case)}
    clean = {clock: set() for clock in CLOCKS}
    if ref["departure"]:
        for path in early_routes.PATHS:
            for clock, r in walks[f"{schedule}:{path}"].items():
                if int(r["clean"]):
                    clean[clock].add(path)
    chosen = {a: walks[a] for a in study.BASES}
    for arm in selections:
        if bool(choices[arm]) != bool(ref["departure"]):
            raise ValueError("changed departure")
        chosen[arm] = (walks[f"{schedule}:{choices[arm]}"] if ref["departure"]
                       else alternatives(ref, None))
    return {label(c, a): r for a, by_clock in chosen.items() for c, r in by_clock.items()}, clean


def match(case, choices, extended, key):
    chosen, clean = endings(case, choices, extended, key, SELECTIONS)
    return chosen, {clock: len(paths) for clock, paths in clean.items()}


def comparisons():
    for arm in ARMS:
        for later, earlier in (("finish", "short"), ("late", "short"), ("late", "finish")):
            yield label(later, arm), label(earlier, arm)
    for clock in CLOCKS:
        for base in (*study.BASES, "many", "points", "straight"):
            yield label(clock, "retry"), label(clock, base)
        for suffix in ("", "-10", "+10"):
            yield label(clock, "gap" + suffix), label(clock, "pass" + suffix)


def costs(groups, *, arms=ARMS):
    for (stream, room), batch in groups.items():
        for arm in arms:
            for clock in CLOCKS[1:]:
                pairs = [(g[arm], g[label(clock, arm)]) for g in batch]
                changed = [(a, b) for a, b in pairs if a["digest"] != b["digest"]]
                for touched in (0, 1):
                    rows = [(a, b) for a, b in changed if int(a["touch"]) == touched]
                    yield dict(stream=stream, room=room, arm=arm, clock=clock, old_touch=touched, extended=len(rows),
                               old_seconds=sum(float(a["contact_s"]) for a, _ in rows),
                               seconds=sum(float(b["contact_s"]) for _, b in rows),
                               **{k: sum(int(b[k]) for _, b in rows)
                                  for k in ("touch", "hit", "clean", "any_load", "any_clean", "near", "timeout")})


def collect(starts, choices, extended):
    groups, menus = defaultdict(list), []
    for key, case in starts.items():
        room, layout, seed = key
        stream = layout.split("-")[1]
        g, counts = match(case, choices.pop(key), extended, key)
        old = g["gap"]
        loss = int(g["pass"]["clean"]) and old["stop"] == "timeout" and not int(old["touch"])
        menus.append(dict(room=room, layout=layout, seed=seed, departed=g["retry"]["departed"], **counts,
                          lost=int(loss), recovered=int(loss and int(g["finish_gap"]["clean"])),
                          strike=int(loss and int(g["finish_gap"]["touch"]))))
        for scope in ((stream, room), (stream, "all"), ("all", "all")):
            groups[scope].append(g)
    if extended or choices or sum(r["lost"] for r in menus) != 78:
        raise ValueError("unmatched choice, continuation or old timeout")
    return groups, menus


def report(data, out, shards):
    from robot import midpost_report, width_pair_report
    from robot.mat_replay import write

    starts, _ = post_ambiguity_report.load(data / "exp429.zip", data / "exp429-offers.zip")
    extended = read(shards, "request")
    records = list(extended.values())
    archive = data / "exp443.zip"
    if sha256(archive.read_bytes()).hexdigest() != REFERENCE:
        raise ValueError("expected published exp443 choices")
    with ZipFile(archive) as z:
        groups, menus = collect(starts, read([ZipPath(z, "exp443/main/routes.tsv")]), extended)
        ignore = set((*prior.BASES, *prior.METHODS)) - set(ARMS)
        midpost_report.check_prior(ZipPath(z, "exp443/main/summary.tsv"), groups, prior.METRICS, ARMS,
                                   ignore=ignore)
    out.mkdir(parents=True, exist_ok=True)
    arms = [label(c, a) for c in CLOCKS for a in ARMS]
    contrasts = list(comparisons())
    write(out / "extended.tsv", records)
    write(out / "menus.tsv", menus)
    write(out / "summary.tsv", list(flank_report.totals(groups, METRICS, arms=arms)))
    write(out / "costs.tsv", list(costs(groups)))
    write(out / "changes.tsv", list(path_maps_report.changes(groups, contrasts)))
    intervals = width_pair_report.intervals(groups, seed=444, contrasts=contrasts, metrics=METRICS)
    write(out / "intervals.tsv", list(intervals))
    print(len(records), "matched extensions,", len(menus), "starts,", len(arms), "clock and policy pairs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("data", type=Path, help="published exp429, exp429-offers and exp443 zip files")
    parser.add_argument("out", type=Path)
    parser.add_argument("shards", nargs="+", type=Path)
    args = parser.parse_args()
    leg_trial.controller(args.directory)
    report(args.data, args.out, args.shards)
