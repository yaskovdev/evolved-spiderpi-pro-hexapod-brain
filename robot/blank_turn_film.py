"""Exp412. Recreate the four scored walks, checking the complete histories before showing them."""
import argparse
from pathlib import Path

import numpy as np

from robot import blank_turn_report, blank_turn_trial as trial, leg_trial, post_visibility


def footer(draw, left, top, row, tick):
    from robot.local_film import BLUE, FAINT, FONT, GREEN, INK
    from robot.return_body import HZ

    start, end = row["interval"]
    if tick < start:
        text = "Searching for the mat"
    elif row["arm"] == "spinhold":
        text = "At fork: keep turning"
    elif row["arm"] == "pause":
        text = "At fork: pause"
    else:
        text = "At fork: " + row["move"].lower()
        if tick >= end:
            text += f"   |   {row['travel']:.1f} cm"
    draw.text((left + 6, top), text, fill=BLUE, font=FONT)
    for j, name in enumerate(("Clear ray", "Report")):
        y = top + 21 + j * 19
        draw.text((left + 6, y), name, fill=INK, font=FONT)
        for i, state in enumerate(row["slots"][:tick // HZ, j]):
            x = left + 92 + 3 * i
            draw.rectangle((x, y + 2, x + 1, y + 14), fill=GREEN if state else FAINT)
        if tick >= start:
            x = left + 92 + 3 * (start // HZ - 1)
            draw.line((x, y, x, y + 16), fill=BLUE)


def film(out, job, saved):
    from robot import leg_film, rank_trial, staged_film

    _, room, key, _, _ = job
    decision, rows, audit, _, tracks = trial.walk(job)
    if len(tracks) != 4:
        raise ValueError("expected an intervention")
    model = rank_trial.scene(key, sample=post_visibility.ROOMS[room]).physics()
    parts = []
    start = decision["tick"]
    for record in audit:
        arm = record["arm"]
        if trial.strings(dict(room=room, **record)) != saved[room, *key, arm]:
            raise ValueError("motion differs from the scored walk")
        t = tracks[arm]
        panel = staged_film.panel(model, {f"{arm}_{k}": v for k, v in t.items()}, rows[arm])
        row = panel[0]
        end = start + record["override"]
        row["interval"] = start, end
        if end > start:
            side = decision.get(arm, 0)
            row["move"] = {0: "Pause", 1: "Step left", -1: "Step right"}[side]
            row["travel"] = side * record["lateral_cm"]
            row["delay"] = start, end, row["move"]
        slots = np.column_stack((t["detection"][:, 0], t["decision"][:, 1]))
        mark = rows[arm]["mark_tick"]
        row["slots"] = slots[:int(mark) // leg_film.return_body.HZ] if mark else slots
        parts.append(panel)
    mode, layout, seed = key[0].split("-")[-1], key[1], key[2]
    label = f"{room} / {mode} / {layout}".title()
    target = out / f"exp412-{room}-{mode}-{layout}-{seed}.gif"
    leg_film.render(model, parts, target, "412", label, str(seed), footer=footer, extra_height=64)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--walk", nargs=4, metavar=("ROOM", "MODE", "LAYOUT", "SEED"), action="append", required=True)
    args = parser.parse_args()
    leg_trial.controller(args.directory)
    jobs = {(job[1], *job[2]): job for job in post_visibility.references(args.directory)[0]}
    saved = blank_turn_report.indexed(args.out / "audit.tsv")
    for room, mode, layout, seed in args.walk:
        film(args.out, jobs[room, "view-mid-" + mode, layout, int(seed)], saved)
