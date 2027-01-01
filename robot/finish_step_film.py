"""Exp458. Render selected Short and Finish histories, including orders still in flight."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from robot import blank_turn_trial, feedback_trial as base, finish_step_trial as trial, placement_trial as grid


def footer(draw, x, y, row, tick):
    from robot import echo_clock
    from robot.local_film import BLUE, FONT, INK

    hz = echo_clock.HZ
    now = min(tick, int(row["ticks"]))
    order = next((r for r in reversed(row["orders_log"]) if r[0] <= now), None)
    if order is not None:
        delivery = "queued" if order[1] > now else "sent"
        action = "rest" if order[5] else "  ".join(f"{v:+.2f}" for v in order[2:5])
        draw.text((x + 6, y), f"Order {order[0] / hz:.0f} s ({delivery}): {action}", fill=INK, font=FONT)
    note = "Search cutoff: 40 s"
    if row["opportunity"] and tick >= int(row["opportunity"]) * hz:
        note = f"Opening at {row['opportunity']} s"
        if row["end_tick"] and tick >= int(row["end_tick"]):
            note += f"   |   Side {float(row['lateral_cm']):+.1f} cm"
    if now >= trial.SHORT * hz:
        note = "Confirmed by 40 s: extra time" if row["original"] else "40 s: no extra time"
    draw.text((x + 6, y + 22), note, fill=BLUE, font=FONT)


def film(directory, out, watch, seed, delay, choices, capture):
    base.calibrated(directory)
    from robot import guard_report

    rows = {(r["budget"], r["arm"]): r for r in guard_report.read(out / "motions.tsv")
            if (r["layout"], int(r["seed"]), r["delays"]) == (watch, seed, delay)}
    target = out / "footage"
    tag = f"{delay}-{watch}-{seed}"
    if capture:
        target.mkdir(exist_ok=True)
    else:
        from robot import leg_film, staged_film, watch_film

        start = base.inputs(directory, seed)
        model = watch_film.overlay(grid.scene(*start[:3], seed, watch, "ordinary"))
        parts = []
    for choice in choices:
        budget, arm = choice.split("-")
        if budget not in ("short", "finish"):
            raise ValueError("use short-ARM or finish-ARM")
        row = rows.get((budget, arm), rows["short", arm])
        path = target / f"{tag}-{choice}.npz"
        if capture:
            seconds = trial.FINISH if row["original"] else trial.SHORT
            setup = base.setup(directory, seed, seconds)
            with TemporaryDirectory() as tmp:
                _, traces, _ = trial.simulate(directory, Path(tmp), seed, delay, setup, arm)
            trace = traces[watch, arm if arm in grid.ARMS else "spinhold"]
        else:
            with np.load(path) as z:
                trace = dict(z)
        if blank_turn_trial.digest(trace) != row["digest"] or base.physical(trace) != row["physical"]:
            raise ValueError(f"unmatched scored history: {path}")
        if capture:
            np.savez_compressed(path, **trace)
        else:
            panel = staged_film.panel(model, {f"{arm}_{k}": v for k, v in trace.items()}, row, budget.title() + " / ")
            info = panel[0]
            info["orders_log"] = trace["queue"]
            if row["end_tick"]:
                side = "left" if int(row["side"]) == 1 else "right"
                info["delay"] = int(row["first_move"]), int(row["end_tick"]), "Step " + side
            parts.append(panel)
    if not capture:
        path = out / f"exp458-{tag}.gif"
        leg_film.render(model, parts, path, "458", tag, start[0]["walk"], footer=footer, extra_height=50)
        print(path, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("watch", choices=base.client.WATCHES)
    parser.add_argument("seed", type=int)
    parser.add_argument("delay", choices=trial.command_feedback.DELAYS)
    parser.add_argument("choices", nargs="+")
    parser.add_argument("--capture", action="store_true")
    args = parser.parse_args()
    film(args.directory, args.out, args.watch, args.seed, args.delay, args.choices, args.capture)
