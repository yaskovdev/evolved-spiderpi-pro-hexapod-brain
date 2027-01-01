"""Exp432. Compare evidence about the main post and the flanks on exp429's locked walks."""
import argparse
from collections import defaultdict
from hashlib import sha256
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from robot import blank_turn_report as prior, post_ambiguity as ambiguity, view_route_trial as trial

STUDY = "31abbd4088db2e1383db5cff26fea89430c8a970dd3803f2a3e448116daa176f"
SURVEY = "b8a9d479d8a7ba51d65d8c0b72c81777520383c3bd289ea5afc79e874621b1ef"
ARMS = (*prior.BASES, "reveal", "retry")
FAILURES = ("no_departure", "miss", "contact")
CONTRASTS = (("one", "retry"), ("post", "one"), ("flank", "one"), ("post", "flank"),
             ("free", "post"), ("clock", "one"), ("echo", "clock"), ("camera", "clock"),
             ("both", "clock"), ("both", "camera"), ("both", "echo"), ("history", "both"), ("free", "history"))


def approach(case, histories):
    from robot import early_routes, echo_clock, search_menu, search_menu_fixed

    schedule = search_menu_fixed.controls(case["offers"])["retry"]
    menu = case["menus"][schedule]
    row = menu["spinhold"]
    if row["schedule"] != case["retry"]["schedule"] or schedule not in search_menu.FIXED:
        raise ValueError("changed Retry search")
    key = schedule, row["layout"], int(row["seed"])
    prefix = histories.get(key)
    if bool(row["departure"]) != (prefix is not None):
        raise ValueError("missing or unexpected departure")
    clock = search_menu.SCHEDULES[schedule][1], row["tick"], row["departure"]
    flank = row["layout"].split("-")[0]
    if prefix is None:
        return ambiguity.Approach(row["room"], flank, clock, None, "no_departure", set())
    reports, views, actions = prefix
    n = int(row["departure"])
    hz = echo_clock.HZ
    if (n <= 0 or n % hz or actions.shape != (n, 3) or views.shape != (n // hz, 13)
            or not np.array_equal(views[:, 0], np.arange(hz, n + 1, hz))
            or reports.shape != (n // echo_clock.EVERY + 1, 4) or trial.fingerprint(prefix) != row["inputs"]):
        raise ValueError("wrong input prefix")
    clean = {a for a in early_routes.PATHS if int(menu[a]["clean"])}
    hit = any(int(menu[a]["hit"]) for a in early_routes.PATHS)
    status = "clean" if clean else "contact" if hit else "miss"
    return ambiguity.Approach(row["room"], flank, clock, prefix, status, clean)


def compare(starts, histories, controls, menus):
    for seed, stream in product(trial.SEEDS, trial.gate.STREAMS):
        cases, walks = [], []
        for room, flank in product(trial.ROOMS, trial.FLANKS):
            g = starts[room, f"{flank}-{stream}", seed]
            controls[stream, room].append(g)
            cases.append(g)
            w = approach(g, histories[room])
            walks.append(w)
            r = g["retry"]
            if w.room != room or w.flank != flank or int(r["seed"]) != seed:
                raise ValueError("unmatched starts")
            menus.append(dict(seed=seed, stream=stream, room=room, flank=flank, schedule=r["schedule"],
                              tick=r["tick"], departure=r["departure"], inputs=r["inputs"], status=w.status,
                              options=",".join(sorted(w.clean)), retry=r["arm"] if r["departure"] else "",
                              touch=r["touch"], clean=r["clean"]))
        bounds = ambiguity.compare(walks)
        references = {a: int(all(int(g[a]["clean"]) for g in cases)) for a in ARMS}
        struck = any(int(g["retry"]["touch"]) for g in cases)
        failed = {name: sum(w.status == name for w in walks) for name in FAILURES}
        yield dict(seed=seed, stream=stream, **references, **bounds, **failed, retry_touch=int(struck),
                   gained=int(bounds["one"] > references["retry"]), lost=int(bounds["one"] < references["retry"]),
                   rescued=int(bounds["one"] and struck))


def load(archive, survey):
    from robot import guard_report, midpost_report, post_pair_report, view_route_fixed
    from robot import view_route_replay, view_route_report

    if sha256(archive.read_bytes()).hexdigest() != STUDY or sha256(survey.read_bytes()).hexdigest() != SURVEY:
        raise ValueError("expected the published exp429 results and survey")
    with TemporaryDirectory() as tmp:
        with ZipFile(archive) as z:
            z.extractall(tmp)
        source = Path(tmp) / "exp429/main"
        view_route_fixed.check_survey(source, survey)
        starts, _ = view_route_report.locked(source)
        view_route_replay.verify(starts, guard_report.read(source / "online.tsv"))
        histories = {k: post_pair_report.load(source / f"{k}.npz") for k in trial.ROOMS}
        controls = defaultdict(list)
        for _, room, stream, pair in view_route_fixed.pairs(starts):
            controls[stream, room].extend(pair)
        midpost_report.check_prior(source / "summary.tsv", controls, prior.METRICS, ARMS,
                                   ignore=("turn", "hold", "constant"))
    return starts, histories


def report(archive, survey, out):
    from robot import flank_report, width_pair_report
    from robot.mat_replay import write

    controls, menus = defaultdict(list), []
    rows = list(compare(*load(archive, survey), controls, menus))
    groups, totals = defaultdict(list), []
    for r in rows:
        batch = {k: dict(seed=r["seed"], solved=r[k]) for k in (*ARMS, *ambiguity.BOUNDS)}
        for s in (r["stream"], "all"):
            groups[s, "four"].append(batch)
    for stream in trial.gate.STREAMS:
        batch = [r for r in rows if r["stream"] == stream]
        fields = [k for k in rows[0] if k not in ("seed", "stream", "shared")]
        totals.append(dict(stream=stream, draws=len(batch), **{k: sum(r[k] for r in batch) for k in fields}))
    intervals = width_pair_report.intervals(groups, seed=432, contrasts=CONTRASTS, metrics=("solved",))
    out.mkdir(parents=True, exist_ok=True)
    write(out / "summary.tsv", list(flank_report.totals(controls, prior.METRICS, arms=ARMS)))
    write(out / "menus.tsv", menus)
    write(out / "fours.tsv", rows)
    write(out / "bounds.tsv", totals)
    write(out / "intervals.tsv", list(intervals))
    print(len(rows), "fours,", len(menus), "starts,", len(ARMS), "verified controls")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("survey", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    report(args.archive, args.survey, args.out)
