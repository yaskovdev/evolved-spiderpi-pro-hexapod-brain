"""Exp427. Compare continuing the turn, pausing and stepping on the same clock."""
import argparse
from pathlib import Path

import numpy as np

from robot import blank_turn_report, blank_turn_trial, leg_trial, post_visibility, recheck_trial


def footer(draw, left, top, row, tick):
    from robot.local_film import BLUE, FONT, INK
    from robot.return_body import HZ

    first, fork = row["checks"]
    if tick < first:
        note = "Same search"
    elif tick < fork:
        note = "Both steps blocked at first turn"
    else:
        note = f"{fork / HZ:.0f} s: {row['move']}"
        if row["arm"].startswith("retry") and tick >= fork + int(row["override"]):
            note += f"   |   {row['travel']:.1f} cm"
    draw.text((left + 6, top), note, fill=BLUE, font=FONT)
    route = "No departure yet"
    if row["leave"] is not None and tick >= row["leave"]:
        path = "original" if row["path"] == "spinhold" else row["path"]
        route = f"Route at {row['leave'] / HZ:.0f} s: {path}"
    draw.text((left + 6, top + 21), route, fill=INK, font=FONT)
    elapsed = row["elapsed"]
    draw.text((left + 6, top + 42), f"Time in contact: {elapsed[min(tick, len(elapsed) - 1)]:.2f} s",
              fill=INK, font=FONT)


def film(out, work, saved, gain=True):
    from robot import leg_film, rank_trial, region_report, staged_film

    (_, room, key, *_), trigger = work
    results, tracks = recheck_trial.walk(work)
    model = rank_trial.scene(key, sample=post_visibility.ROOMS[room]).physics()
    parts = []
    for record in results:
        arm = record["arm"]
        if blank_turn_trial.strings(record) != saved[room, *key, arm]:
            raise ValueError("replay differs from scored motion")
        if arm.endswith("-gain") != gain:
            continue
        trace = tracks[arm]
        panel = staged_film.panel(model, {f"{arm}_{k}": v for k, v in trace.items()}, record)
        row = panel[0]
        search = arm.removesuffix("-gain")
        row["label"] = search.title()
        step = "Step left" if trigger["side"] > 0 else "Step right"
        row["move"] = dict(reveal="Keep turning", hold="Pause", retry=step)[search]
        start = trigger["retry_tick"]
        row["checks"] = trigger["first_tick"], start
        if record["override"]:
            row["delay"] = start, start + record["override"], row["move"]
            row["travel"] = trigger["side"] * record["lateral_cm"]
        row["leave"] = np.flatnonzero(trace["action"][:, 3])[-1] + 1 if record["bend"] else None
        contact = (trace["touch"] != 0).cumsum()
        row["elapsed"] = np.r_[0., contact[region_report.STEPS - 1::region_report.STEPS] / 500]
        np.testing.assert_allclose(row["elapsed"][-1], float(record["contact_s"]), atol=1e-10, rtol=0.)
        parts.append(panel)
    _, layout, seed = key
    rule = "Gain" if gain else "Original"
    title = f"{room.title()} / Both / {layout.title()} / {rule}"
    target = out / f"exp427-{room}-{layout}-{seed}-{rule.lower()}.gif"
    leg_film.render(model, parts, target, "427", title, str(seed), footer=footer, extra_height=66)
    print(target, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--walk", nargs=3, metavar=("ROOM", "LAYOUT", "SEED"), action="append", required=True)
    parser.add_argument("--original", action="store_true")
    args = parser.parse_args()
    leg_trial.controller(args.directory)
    jobs = {(j[1], *j[2][1:]): (j, r) for j, r in recheck_trial.jobs(args.directory, args.out)}
    saved = blank_turn_report.indexed(args.out / "returns.tsv")
    for room, layout, seed in args.walk:
        film(args.out, jobs[room, layout, int(seed)], saved, not args.original)
