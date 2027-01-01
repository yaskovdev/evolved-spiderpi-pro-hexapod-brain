"""Exp438. Show the gait switch separately from the one credited to the odometer."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from robot import blank_turn_trial, command_feedback, feedback_trial as trial, leg_trial, placement_trial as grid


def footer(draw, x, y, row, tick):
    from robot.local_film import BLUE, FONT, RED

    queue = row["queue"]
    index = np.searchsorted(queue[:, 0], tick, side="right") - 1
    if index < 0 or tick >= int(row["ticks"]):
        return
    start, gait = queue[index, :2]
    reply, estimate = row["feedback"][index]

    def delay(k):
        return "wait" if k > tick else f"+{(k - start) * 40:.0f}"

    text = f"ms: gait {delay(gait)}   reply {delay(reply)}   pose {delay(estimate)}"
    warning = min(gait, estimate) <= tick < max(gait, estimate)
    draw.text((x + 6, y), text, fill=RED if warning else BLUE, font=FONT)


def film(directory, folder, watch, seed, delays, panels, *, capture=False):
    leg_trial.controller(directory)
    from robot import guard_report

    rows = {(r["estimate"], r["arm"]): r for r in guard_report.read(folder / "motions.tsv")
            if int(r["seed"]) == seed and r["layout"] == watch and r["delays"] == delays}
    footage = folder / "footage"
    if capture:
        footage.mkdir(exist_ok=True)
        setup = trial.setup(directory, seed)
    else:
        from robot import leg_film, staged_film, watch_film

        start, disc, scale, _, _ = trial.inputs(directory, seed)
        model = watch_film.overlay(grid.scene(start, disc, scale, seed, watch, "ordinary"))
        parts = []
    for panel in panels:
        estimate, arm = panel.split("-")
        if estimate not in command_feedback.ESTIMATES or arm not in grid.ARMS:
            raise ValueError("unknown estimate or controller")
        row = rows[estimate, arm]
        path = footage / f"{delays}-{watch}-{seed}-{panel}.npz"
        if capture:
            with TemporaryDirectory() as tmp:
                actual, traces = trial.execute(directory, Path(tmp), seed, delays, estimate, *setup, arms=(arm,))
            trace = traces[watch, arm]
            if any(row[k] != v for k, v in actual[watch, arm].items()):
                raise ValueError(f"different online result: {path}")
        else:
            with np.load(path) as saved:
                trace = dict(saved)
        if blank_turn_trial.digest(trace) != row["digest"] or trial.physical(trace) != row["physical"]:
            raise ValueError(f"changed motion or timing: {path}")
        if capture:
            np.savez_compressed(path, **trace)
            print(path, flush=True)
        else:
            part = staged_film.panel(model, {f"{arm}_{k}": v for k, v in trace.items()}, row, estimate.title() + " / ")
            part[0].update(queue=trace["queue"], feedback=trace["feedback"])
            parts.append(part)
    if not capture:
        target = folder / f"exp438-{delays}-{watch}-{seed}.gif"
        leg_film.render(model, parts, target, "438", f"{delays}  |  {watch}  |  {seed}", start["walk"],
                        footer=footer, extra_height=24)
        print(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("watch", choices=trial.client.WATCHES)
    parser.add_argument("seed", type=int)
    parser.add_argument("delays", choices=command_feedback.DELAYS)
    parser.add_argument("panels", nargs="+", metavar="ESTIMATE-ARM")
    parser.add_argument("--capture", action="store_true")
    args = parser.parse_args()
    film(args.directory, args.folder, args.watch, args.seed, args.delays, args.panels, capture=args.capture)
