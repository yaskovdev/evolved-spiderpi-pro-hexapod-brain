"""Exp426 and exp441. Show the paths selected from different parts of the same two-second history."""
import argparse
from pathlib import Path

import numpy as np

from robot import blank_turn_report, blank_turn_trial, branch_learning, early_branch_trial as trial, leg_trial

PANELS = ("original", "scan", "state", "back", "update")


def footer(draw, left, top, row, tick):
    from robot.local_film import BLUE, FONT, INK
    from robot.return_body import HZ

    due, path = row["choice"]
    if tick < due:
        message = "Same search and approach"
        if tick >= due - 2 * HZ:
            message = f"Choose in {(due - tick) / HZ:.1f} s"
    else:
        message = "Keep original" if path == "spinhold" else path
        if row["forecast"] is not None:
            clear, _, clean, _ = row["forecast"]
            draw.text((left + 6, top + 21), f"Forecast: strike {1 - clear:.0%}, clean {clean:.0%}", fill=INK, font=FONT)
    draw.text((left + 6, top), message, fill=BLUE, font=FONT)
    contact = row["elapsed"]
    seconds = contact[min(tick, len(contact) - 1)]
    draw.text((left + 6, top + 42), f"Time in contact: {seconds:.2f} s", fill=INK, font=FONT)


def film(out, job, choices, predictions, saved, methods, *, orders=False):
    from robot import branch_readings as b, leg_film, post_visibility, rank_routes, rank_trial
    from robot import region_report, return_body, staged_film

    _, room, key, c, _, audit = job
    inputs = b.HISTORIES if orders else b.METHODS
    number = "441" if orders else "426"
    paths = dict(choices, original="spinhold")
    request = {(b.DELAY, paths[m]) for m in methods if paths[m] != "spinhold"}
    info, _, rows, traces = trial.walk(job, only=request)
    if not info["at2"]:
        raise ValueError("this walk offered no two-second choice")
    for r in rows:
        if blank_turn_trial.strings(r) != saved[room, *key, r["arm"]]:
            raise ValueError("changed motion")
    due = info["departure"] + b.DELAY * return_body.HZ
    model = rank_trial.scene(key, sample=post_visibility.ROOMS[room]).physics()
    data = {f"{a}_{k}": v for a, t in traces.items() for k, v in t.items()}
    lookup = {r["path"]: r for r in rows[1:]}
    lookup["spinhold"] = rows[0]
    panels = []
    for m in methods:
        path = paths[m]
        r = lookup[path]
        part = staged_film.panel(model, data, r)
        row = part[0]
        row.pop("delay")
        if c["reveal"]:
            tick = int(c["tick"])
            side = "left" if int(c["reveal"]) > 0 else "right"
            row["delay"] = tick, tick + int(audit["override"]), "Step " + side
        row.update(label=m.title(), choice=(due, path), forecast=None)
        if m != "original":
            row["forecast"] = predictions[inputs.index(m), rank_routes.MENU.index(path)]
        samples = (traces[r["arm"]]["touch"] != 0).cumsum()
        row["elapsed"] = np.r_[0., samples[region_report.STEPS - 1::region_report.STEPS] / 500]
        np.testing.assert_allclose(row["elapsed"][-1], float(r["contact_s"]), rtol=0., atol=1e-10)
        panels.append(part)
    _, layout, seed = key
    suffix = "-ranges" if orders and "view" in methods else ""
    output = out / f"exp{number}-{room}-{layout}-{seed}{suffix}.gif"
    title = f"{room.title()} / Both / {layout.title()} / choice at {due / return_body.HZ:.0f} s"
    leg_film.render(model, panels, output, number, title, str(seed), footer=footer, extra_height=66)
    print(output, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--walk", nargs=3, metavar=("ROOM", "LAYOUT", "SEED"), action="append", required=True)
    parser.add_argument("--sensors", action="store_true", help="show sensor comparisons or exp441 with fresh ranges")
    parser.add_argument("--orders", action="store_true", help="exp441: show orders and motion separately")
    args = parser.parse_args()
    leg_trial.controller(args.directory)
    from robot import branch_readings

    root = args.directory.parent
    observations = branch_learning.histories(root)
    inputs = branch_readings.HISTORIES if args.orders else branch_readings.METHODS
    locked, scores = branch_learning.choices(args.out, observations, verify=True, methods=inputs)
    jobs = {(j[1], *j[2][1:]): j for j in trial.jobs(args.directory)}
    saved = blank_turn_report.indexed(root / "exp425/returns.tsv")
    methods = ("original", "state", "echo", "sectors", "update") if args.sensors else PANELS
    if args.orders:
        methods = ("original", *(inputs[4:] if args.sensors else inputs[:4]))
    for room, layout, seed in args.walk:
        key = room, layout, int(seed)
        film(args.out, jobs[key], locked[key], scores[key], saved, methods, orders=args.orders)
