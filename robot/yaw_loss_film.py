"""Exp437 and exp440. Show the delivered report, exposure speed and optional search switch."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from robot import blank_turn_trial, leg_trial, placement_trial as grid, yaw_loss_trial as trial


def footer(draw, x, y, row, tick):
    from robot.local_film import BLUE, FONT, GREEN, RED

    t = tick - tick % 25
    if t in row["frames"] and tick < int(row["ticks"]):
        end, rate, _, drop, raw, *_ = row["frames"][t]
        label, colour = ("Lost", RED) if drop and raw else ("Seen", GREEN) if raw else ("Blank", BLUE)
        draw.text((x + 6, y), f"{label}   |   {rate:.0f} deg/s at {end / 25:.2f} s", fill=colour, font=FONT)
    if "switch_tick" in row and row["arm"] not in grid.ARMS:
        status = "Normal"
        for k, title in (("switch_tick", "Switched"), ("vs_request", "New request"), ("vs_spin", "New motion")):
            if row[k] and tick >= int(row[k]):
                status = f"{title} at {int(row[k]) / 25:.2f} s"
        draw.text((x + 6, y + 21), status, fill=BLUE, font=FONT)


def film(directory, folder, watch, seed, panels, *, capture=False):
    leg_trial.controller(directory)
    from robot import guard_report, yaw_loss

    spec = trial.study(seed)
    rows = {(r["mode"], r["arm"]): r for r in guard_report.read(folder / "motions.tsv")
            if int(r["seed"]) == seed and r["layout"] == watch}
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
        mode, arm = panel.split("-")
        if mode not in yaw_loss.MODES or arm not in spec.arms:
            raise ValueError("unknown camera condition or policy")
        row = rows[mode, arm]
        path = footage / f"{watch}-{seed}-{panel}.npz"
        if capture:
            with TemporaryDirectory() as tmp:
                results, traces = trial.walk(directory, Path(tmp), seed, mode, arm, *setup)
            if any(row[k] != str(v) for k, v in results[watch].items()):
                raise ValueError(f"replay differs from the scored walk: {path}")
            np.savez_compressed(path, **traces[watch])
            print(path, flush=True)
            continue
        with np.load(path) as saved:
            trace = dict(saved)
        if blank_turn_trial.digest(trace) != row["digest"]:
            raise ValueError(f"changed film trace: {path}")
        part = staged_film.panel(model, {f"{arm}_{k}": v for k, v in trace.items()}, row, mode.title() + " / ")
        part[0].update(frames={int(t[0]): r for t, r in zip(trace["decision"], trace["exposure"], strict=True)})
        parts.append(part)
    if not capture:
        target = folder / f"exp{spec.number}-{watch}-{seed}.gif"
        leg_film.render(model, parts, target, str(spec.number), f"Old Block  |  {watch}  |  {seed}", start["walk"],
                        footer=footer, extra_height=46 if spec.number == 440 else 24)
        print(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("watch", choices=trial.client.WATCHES)
    parser.add_argument("seed", type=int)
    parser.add_argument("panels", nargs="+", metavar="MODE-ARM")
    parser.add_argument("--capture", action="store_true")
    args = parser.parse_args()
    film(args.directory, args.folder, args.watch, args.seed, args.panels, capture=args.capture)
