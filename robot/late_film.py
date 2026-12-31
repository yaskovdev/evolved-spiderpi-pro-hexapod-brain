"""Exp367. Compare the four dispatch clocks using scored poses, including forced lowering."""
import argparse
from pathlib import Path

import numpy as np

from robot import guard_report, late_command, late_trial as trial, leg_film, mirror_trial, region_report, staged_film


def film(out, seed, mode, room, panels):
    key = f"view-mid-{mode}", trial.layout(seed, room), seed
    model = trial.scene(key).physics()
    parts = []
    for panel in panels:
        clock, arm = panel.split(":")
        folder = out / ("now" if arm == "still" else clock)
        row, = [r for r in guard_report.read(folder / "returns.tsv")
                if region_report.key(r) == key and r["arm"] == arm]
        with np.load(folder / mirror_trial.filename(key)) as z:
            part = staged_film.panel(model, z, row, prefix=clock.title() + "   |   ")
            info = part[0]
            info.pop("mark_tick")
            if row["event"]:
                start = int(row["event"])
                queue = z[arm + "_queue"]
                end, = queue[queue[:, 0] == start, 1]
                waiting = "Zero demand" if clock == "tread" else "Previous demand"
                info["delay"] = start + late_command.NORMAL, end, waiting
        parts.append(part)
    title = f"{room.title()}   |   {mode.title()}"
    leg_film.render(model, parts, out / f"exp367-{room}-{mode}-{seed}.gif", "367", title, str(seed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("mode", choices=trial.omit_trial.MODES)
    parser.add_argument("room", choices=trial.ROOMS)
    options = [f"{clock}:{arm}" for clock in late_command.CLOCKS for arm in trial.ARMS]
    parser.add_argument("panels", nargs="+", choices=options)
    args = parser.parse_args()
    film(args.out, args.seed, args.mode, args.room, args.panels)
