"""Exp393. Compare the scored motions including the complete lowering at each deadline."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from robot import direction_trial as trial, guard_report, leg_film, mirror_trial, region_report, staged_film


def film(out, seed, mode, room, panels):
    key = f"view-mid-{mode}", trial.layout(seed, room), seed
    model = trial.scene(key).physics()
    audit = {r["deadline"]: r["history_sha256"] for r in guard_report.read(out / "audit.tsv")
             if region_report.key(r) == key and r["history_sha256"]}
    parts, checked = [], {}
    for panel in panels:
        deadline, arm = panel.split(":")
        folder = out / deadline
        path = folder / mirror_trial.filename(key)
        if deadline not in checked:
            if sha256(path.read_bytes()).hexdigest() != audit[deadline]:
                raise ValueError("motion does not match audit")
            checked[deadline] = {r["arm"]: r for r in guard_report.read(folder / "returns.tsv")
                                 if region_report.key(r) == key}
        with np.load(path) as z:
            part = staged_film.panel(model, z, checked[deadline][arm], f"{deadline} s   |   ")
        part[0].pop("mark_tick")
        parts.append(part)
    path = out / f"exp393-{room}-{mode}-{seed}.gif"
    leg_film.render(model, parts, path, "393", f"{room.title()}   |   {mode.title()}", str(seed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("mode", choices=trial.MODES)
    parser.add_argument("room", choices=trial.late_trial.ROOMS)
    parser.add_argument("panels", nargs="+", choices=[f"{s}:{a}" for s in trial.DEADLINES for a in trial.ARMS])
    args = parser.parse_args()
    film(args.out, args.seed, args.mode, args.room, args.panels)
