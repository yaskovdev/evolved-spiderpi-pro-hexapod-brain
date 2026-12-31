"""Exp425. Compare the opportunity to recover with actually delaying the same frozen choice."""
import argparse
from collections import defaultdict
from pathlib import Path

from robot import blank_turn_report as prior, blank_turn_trial, branch_window, early_branch_trial as trial
from robot import flank_report, frozen_sweep_report, leg_trial

METRICS = frozen_sweep_report.METRICS
BASES = (*prior.BASES, "reveal", "gain")
DELAYED = tuple(f"gain{d}" for d in trial.DELAYS)


def identity(row):
    return row["room"], row["layout"], int(row["seed"])


def index(rows):
    result = {}
    for r in rows:
        key = identity(r)
        if key in result:
            raise ValueError(f"duplicate start: {key}")
        result[key] = r
    return result


def immediate(row, i):
    result = {k: (int(row[k]) >> i) & 1 for k in ("touch", "hit", "clean", "any_load")}
    return dict(result, seed=row["seed"], any_clean=result["any_load"] * (1 - result["touch"]),
                contact_s=int(row["contact_ms"].split(",")[i]) / 1000)


def agree(a, b):
    return all(abs(float(a[k]) - float(b[k])) < 1e-8 for k in METRICS)


def collect(directory, out):
    from robot import guard_report, rank_routes, return_body

    root = directory.parent
    sets = {k: batch for k, batch in prior.collect(directory, root / "exp412").items() if k[0].startswith("both-")}
    visits = index(r for r in guard_report.read(root / "exp424/menus.tsv")
                   if r["condition"].startswith("both-") and r["search"] == "reveal")
    locks = {}
    for name in ("gate", "centre", "gate-step", "centre-step"):
        choices = guard_report.read(root / f"exp422/{name}-choices.tsv")
        locks[name] = {(r["layout"], int(r["seed"])): r["gain"] for r in choices if r["condition"] == "view-mid-both"}
    starts = index(guard_report.read(out / "starts.tsv"))
    events = defaultdict(list)
    for e in guard_report.read(out / "events.tsv"):
        if not 0 <= int(e["exposure"]) <= int(e["tick"]) or abs(float(e["delivered"]) - float(e["omitted"])) < .01:
            raise ValueError("invalid influence record")
        events[identity(e)].append(e)
    rows = prior.indexed(out / "returns.tsv")
    windows, picks = [], []
    for (mode, room), batch in sets.items():
        for g in batch:
            c = g["choice"]
            key = identity(c)
            start, old, signals = starts.pop(key), visits.pop(key), events.pop(key, [])
            label = room, c["condition"], *key[1:]
            ref = rows.pop((*label, g["reveal"]["arm"]))
            step = bool(c["reveal"])
            source = room + "-step" if step else room
            requested = locks[source].get(key[1:])
            if (old["source"] != source or old["condition"] != mode or bool(requested) != bool(start["departure"])
                    or int(start["departure"] or 0) != return_body.HZ * float(old["decision_s"] or 0)
                    or int(old["gain"]) != rank_routes.MENU.index(requested or "spinhold")
                    or not agree(immediate(old, 0), g["reveal"])
                    or ref["digest"] != g[ref["arm"]]["audit"]["digest"]):
                raise ValueError(f"changed original or choice: {label}")
            g["gain"] = immediate(old, int(old["gain"]))
            tag = dict(condition=mode, room=room, layout=key[1], seed=key[2])
            for delay, method in zip(trial.DELAYS, DELAYED, strict=True):
                options = {}
                if int(start[f"at{delay}"]):
                    when = int(start["departure"]) + delay * return_body.HZ
                    for path in rank_routes.MENU[1:]:
                        r = rows.pop((*label, f"{delay}-{path}"))
                        if (int(r["fork_tick"]) != when or r["path"] != path or
                                r["change_tick"] and int(r["change_tick"]) < when):
                            raise ValueError("wrong fork clock or path")
                        options[path] = r
                chosen = options.get(requested, ref)
                g[method] = prior.score(chosen, chosen)
                picks.append(dict(tag, delay=delay, step=int(step), gain=requested, actual=chosen["arm"],
                                  change_tick=chosen["change_tick"], **{k: g[method][k] for k in METRICS}))
                stats = branch_window.opportunity(ref, start, old, signals, list(options.values()), delay)
                windows.append(dict(tag, delay=delay, **stats))
    if starts or events or visits or rows or len(windows) != 1024 * len(trial.DELAYS):
        raise ValueError("unmatched start, motion or range event")
    return sets, windows, picks


def repeats(directory, out, picks):
    from robot import early_branch_audit

    jobs = {identity(j[3]): j for j in trial.jobs(directory)}
    saved = prior.indexed(out / "returns.tsv")
    used = set()
    for room in ("centre", "gate"):
        for layout in ("left-native", "left-block", "right-native", "right-block"):
            choice = min((r for r in picks if r["room"] == room and r["layout"] == layout and r["delay"] == 2
                          and r["change_tick"] and r["seed"] not in used), key=lambda r: r["seed"])
            key = identity(choice)
            used.add(key[2])
            job = jobs[key]
            _, events, rows, tracks = trial.walk(job, only={(2, choice["gain"])})
            ref, changed = rows
            early_branch_audit.check_influence(directory, room, job[2], tracks[ref["arm"]], events)
            for r in (ref, changed):
                if blank_turn_trial.strings(r) != saved[room, *job[2], r["arm"]]:
                    raise ValueError(f"changed replay: {key}")
            yield dict(room=room, layout=layout, seed=key[2], step=choice["step"], arm=changed["arm"],
                       tick=changed["change_tick"], events=len(events), digest=changed["digest"])


def report(directory, out, repeat):
    leg_trial.controller(directory)
    from robot import guard_report, width_pair_report
    from robot.mat_replay import write

    sets, windows, picks = collect(directory, out)
    summary = list(flank_report.totals(sets, METRICS, arms=(*BASES, *DELAYED)))
    old = {(r["condition"], r["layout"], r["arm"]): r
           for r in guard_report.read(directory.parent / "exp424/summary.tsv")}
    for r in summary:
        if r["arm"] in BASES:
            arm = "reveal-gain" if r["arm"] == "gain" else r["arm"]
            if not agree(r, old[r["condition"], r["layout"], arm]):
                raise ValueError(f"changed control: {r}")
    changes = []
    for (mode, room), batch in sets.items():
        for arm in DELAYED:
            for base in ("gain", "reveal"):
                diffs = {}
                for m in METRICS:
                    delta = [float(g[arm][m]) - float(g[base][m]) for g in batch]
                    diffs["added_" + m] = sum(d for d in delta if d > 0.)
                    diffs["lost_" + m] = -sum(d for d in delta if d < 0.)
                changes.append(dict(condition=mode, room=room, arm=arm, base=base, **diffs))
    counts, limits = branch_window.counts(windows)
    contrasts = [(m, b) for m in DELAYED for b in BASES]
    write(out / "intervals.tsv", list(width_pair_report.intervals(sets, seed=425, contrasts=contrasts,
                                                                 metrics=METRICS)))
    for name, rows in (("windows", windows), ("counts", counts), ("limits", limits), ("picks", picks),
                       ("summary", summary), ("changes", changes)):
        write(out / f"{name}.tsv", rows)
    if repeat:
        write(out / "repeats.tsv", list(repeats(directory, out, picks)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--repeat", action="store_true")
    args = parser.parse_args()
    report(args.directory, args.out, args.repeat)
