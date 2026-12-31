"""Exp428. Replay an actual policy or a hindsight action on both flanks at the same clock."""
import argparse
from pathlib import Path

import numpy as np

from robot import blank_turn_report, blank_turn_trial, leg_trial, post_visibility, search_menu_trial


def footer(draw, x, y, row, tick):
    from robot.local_film import BLUE, FONT, INK
    from robot.return_body import HZ

    first, when, label = row["timing"]
    text = "Same search" if tick < first else "Keep turning"
    if when is not None and tick >= when:
        text = f"{when / HZ:.0f} s: {label}"
    draw.text((x + 6, y), text, fill=BLUE, font=FONT)
    leave = row["leave"]
    route = "No departure yet"
    if leave is not None and tick >= leave:
        name = "original" if row["path"] == "spinhold" else row["path"]
        route = f"Route at {leave / HZ:.0f} s: {name}"
    draw.text((x + 6, y + 21), route, fill=INK, font=FONT)
    elapsed = row["elapsed"]
    draw.text((x + 6, y + 42), f"Time in contact: {elapsed[min(tick, len(elapsed) - 1)]:.2f} s",
              fill=INK, font=FONT)


def film(out, work, saved, selected, room, stream, seed, choice, base):
    from robot import leg_film, rank_trial, region_report, search_menu, staged_film

    parts, models = [], {}
    for flank in ("left", "right"):
        layout = f"{flank}-{stream}"
        tag = room, layout, seed
        job = work[tag]
        _, _, key, _, offers = job
        results, tracks = search_menu_trial.walk(job)
        model = models[layout] = rank_trial.scene(key, sample=post_visibility.ROOMS[room]).physics()
        records = {}
        for r in results:
            if blank_turn_trial.strings(r) != saved[room, *key, r["arm"]]:
                raise ValueError("replay differs from the scored motion")
            records[r["arm"]] = r
        for policy in (base, choice):
            arm = selected[tag].get("actual" if policy == "fixed" else policy, policy)
            label = policy.title() if policy in ("retry", "fixed", "turn") else "Hindsight"
            if arm not in tracks:
                raise ValueError(f"action not available on {flank}: {arm}")
            trace = tracks[arm]
            record = records[arm]
            panel = staged_film.panel(model, {f"{arm}_{k}": v for k, v in trace.items()}, record)
            row = panel[0]
            row["label"] = f"{flank.title()} / {label}"
            delay, side = search_menu.SCHEDULES[arm]
            when = record["change_tick"]
            move = {None: "Turn", 0: "Pause", 1: "Step left", -1: "Step right"}[side]
            row["timing"] = offers[0]["tick"], when, move
            if when is not None:
                if when != offers[delay]["tick"]:
                    raise ValueError("wrong step time")
                row["delay"] = when, when + record["override"], move
            row["leave"] = np.flatnonzero(trace["action"][:, 3])[-1] + 1 if record["bend"] else None
            contact = (trace["touch"] != 0).cumsum()
            row["elapsed"] = np.r_[0., contact[region_report.STEPS - 1::region_report.STEPS] / 500]
            np.testing.assert_allclose(row["elapsed"][-1], float(record["contact_s"]), rtol=0., atol=1e-10)
            parts.append(panel)
    title = f"{room.title()} / Both / {stream.title()} / Gain / {base} vs {choice}"
    target = out / f"exp428-{room}-{stream}-{seed}-{base}-{choice}.gif"
    leg_film.render(model, parts, target, "428", title, str(seed), layouts=models, footer=footer, extra_height=66)
    print(target, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--pair", nargs=4, metavar=("ROOM", "STREAM", "SEED", "ACTION"), action="append", required=True)
    parser.add_argument("--base", choices=("turn", "retry", "fixed"), default="retry")
    args = parser.parse_args()
    leg_trial.controller(args.directory)
    from robot import early_branch_report, guard_report

    jobs = {(j[1], *j[2][1:]): j for j in search_menu_trial.jobs(args.directory, args.out)}
    returns = blank_turn_report.indexed(args.out / "returns.tsv")
    choices = early_branch_report.index(guard_report.read(args.out / "executions.tsv"))
    for room, stream, seed, name in args.pair:
        film(args.out, jobs, returns, choices, room, stream, int(seed), name, args.base)
